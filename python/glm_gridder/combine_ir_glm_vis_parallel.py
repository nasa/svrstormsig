#+
# Name:
#     combine_ir_glm_vis_parallel.py
# Purpose:
#     This is a script to create the combined ir_vis_glm netCDF file. This file is used
#     to create layered image of the 3 modalities which is input into labelme.
#     THIS IS THE PARALLEL (archived-run) VERSION. Called from
#     run_create_image_from_three_modalities2.py via mp.Pool workers.
# Calling sequence:
#     import combine_ir_glm_vis_parallel
# Keywords:
#     (same as the serial combine_ir_glm_vis; see that header for the full list)
#     proj_cache  : Dict-like geometry cache. If None, uses the module-level per-process
#                   _GEOM_CACHE. Do NOT pass a multiprocessing.Manager().dict() -- pickling
#                   large arrays through a pipe is slower than recomputing. DEFAULT = None
#     profile     : BOOL. Print timing for geometry / suncalc / write steps. DEFAULT = False
# Author and history:
#     Anna Cuddeback
#     John W. Cooney           2020-09-02. (Updated to include documentation)
#                              2020-09-08. (Fixed longitude and latitude arrays. Previously,
#                                           longitude array was written to latitude and visa versa)
#                              2020-09-24. (Added rewrite_nc keyword and am now writing solar zenith
#                                           angle to file as well as normalizing VIS reflectance by
#                                           solar zenith angle)
#                              2026-03-27. (Added projection file caching via proj_cache keyword to avoid     
#                                           re-reading the same static projection file for every GOES scan.   
#                                           Cache key includes mesoscale sector center lat/lon so that        
#                                           sector repositions are handled correctly. Cache stores            
#                                           pre-subsetted lat/lon arrays to avoid repeated expensive          
#                                           array slicing on every retrieval. Uses module-level               
#                                           per-process cache rather than Manager dict to avoid pipe          
#                                           serialization overhead. Also avoided re-reading lon/lat           
#                                           arrays from netCDF on append by pulling from the projection       
#                                           cache instead. Fixed UnboundLocalError by capturing               
#                                           is_append flag before f.close() writes the file.)                 
#                              2026-11-17. (Satpy gridding instead of intermediate proj files)
#                              2026-11-23. (Satpy is used ONLY for lat/lon arrays + area_extent; all
#                                           netCDF attributes come from the raw L1b file.)
#-

### Environment Setup ###
import os
import numpy as np
from netCDF4 import Dataset
import cv2
cv2.setNumThreads(2)
import glob
import netCDF4
import re
import sys
import time
import datetime
import warnings
import hashlib
import gc
import scipy.ndimage as ndimage
from collections import OrderedDict

import dask
dask.config.set(scheduler='synchronous')            # No dask thread pool per worker

from satpy import Scene
from pyresample.geometry import AreaDefinition      # ships with satpy; not a new dependency
from suncalc import get_position
from glm_gridder.glm_data_processing import *
from glm_gridder.dataScaler import DataScaler

# --------------------------------------------------------------------------------
# Bounded LRU, per process. Archived runs process one grid, so a
# single entry gives a 100% hit rate at minimum RAM.
#   Texas subset  5.2e6 px -> 41 MB/entry
#   CONUS VIS     6.0e7 px -> 480 MB/entry
#   Full-disk VIS 4.7e8 px -> 3.8 GB/entry  (NOT cached in RAM; see _LONLAT_CACHE_MAX_PIX)
# --------------------------------------------------------------------------------
_GEOM_CACHE           = OrderedDict()
_GEOM_CACHE_MAX       = 1
_LONLAT_CACHE_MAX_PIX = 100_000_000

# On-disk cache ON by default for the parallel module. Set False to disable.
_USE_DISK_LATLON_CACHE = True
_DISK_LATLON_CACHE_DIR = os.path.join(os.path.expanduser('~'), '.cache', 'combine_ir_glm_vis')

# Expand xy_bounds by this many degrees on every side before computing the window.
_BOUNDS_BUFFER_DEG = 0.3

def _mod_window(lo, hi, limit, mod=128):
    """
    Expand [lo, hi] outward to a multiple of `mod`.

      1. Pad evenly both sides.
      2. Ran off top/left  -> push the ENTIRE deficit onto hi.
      3. Ran off bottom/right -> push the ENTIRE overflow onto lo.
      4. Shrink inward ONLY if the span cannot physically fit inside `limit`.

    Guarantees span % mod == 0 (unless limit < mod) and 0 <= lo < hi <= limit.
    """
    lo, hi = int(lo), int(hi)
    limit  = int(limit)
    if limit < mod:
        return [0, limit]

    span = hi - lo
    rem  = span % mod
    if rem:
        pad = mod - rem
        lo -= pad // 2
        hi += pad - pad // 2

    if lo < 0:
        hi += -lo
        lo  = 0
    if hi > limit:
        lo -= (hi - limit)
        hi  = limit
    lo = max(lo, 0)

    span = hi - lo
    if span % mod:
        span = (span // mod) * mod
        hi   = lo + span
    if hi <= lo:
        return [0, min(mod, limit)]
    return [int(lo), int(hi)]


def _window_from_bounds(area, xy_bounds, n=101, buffer_deg=0.0):
    """
    (rows, cols) bounding the lon/lat box. No +/-1 deg buffer (dropped and added as keyword)

    Lattice is 101 per side, not 10: the geos-grid image of a lat/lon box is
    CURVED, so sparse sampling under-covers the bulging edges by a few pixels.
    ~10k lookups, a few ms, ONCE per unique grid.
    """
    max_y, max_x = area.shape
    lo_lon = xy_bounds[0] - buffer_deg
    hi_lon = xy_bounds[2] + buffer_deg
    lo_lat = max(xy_bounds[1] - buffer_deg, -89.9)      # clamp at the poles
    hi_lat = min(xy_bounds[3] + buffer_deg,  89.9)

    LON, LAT = np.meshgrid(np.linspace(lo_lon, hi_lon, n),
                           np.linspace(lo_lat, hi_lat, n))

    if hasattr(area, 'get_array_indices_from_lonlat'):
        cols, rows = area.get_array_indices_from_lonlat(LON.ravel(), LAT.ravel())
    else:
        cols, rows = area.get_xy_from_lonlat(LON.ravel(), LAT.ravel())

    # Returns INTEGER MASKED arrays. np.isnan() on integer data is ALWAYS False,
    # so the old `~np.isnan(cols)` test passed garbage fill indices through.
    cmask = np.ma.getmaskarray(np.ma.asarray(cols))
    rmask = np.ma.getmaskarray(np.ma.asarray(rows))
    cols  = np.ma.getdata(cols).astype('f8')
    rows  = np.ma.getdata(rows).astype('f8')

    valid = (~cmask & ~rmask
             & np.isfinite(cols) & np.isfinite(rows)
             & (cols >= 0) & (cols < max_x)
             & (rows >= 0) & (rows < max_y))
    if not valid.any():
        raise RuntimeError('xy_bounds ' + str(xy_bounds) +
                           ' does not intersect the satellite grid.')

    c0, c1 = int(np.floor(cols[valid].min())), int(np.ceil(cols[valid].max()))
    r0, r1 = int(np.floor(rows[valid].min())), int(np.ceil(rows[valid].max()))
    return ([max(r0, 0), min(r1, max_y)], [max(c0, 0), min(c1, max_x)])


def _crop_area(area, rows, cols):
    """
    Sub-AreaDefinition for [rows[0]:rows[1], cols[0]:cols[1]].

    area_extent is EDGE-based -- what imshow(extent=) wants and what
    img_from_three_modalities2 reads from imager_projection.bounds. Cropping
    before get_lonlats() means only the kept pixels are ever computed.
    """
    left, bottom, right, top = area.area_extent
    dx = (right - left) / area.width
    dy = (top - bottom) / area.height
    ext = (left + cols[0] * dx,          # left
           top  - rows[1] * dy,          # bottom
           left + cols[1] * dx,          # right
           top  - rows[0] * dy)          # top
    return AreaDefinition(str(area.area_id) + '_sub', area.description, area.proj_id,
                          area.crs, int(cols[1] - cols[0]), int(rows[1] - rows[0]), ext)


def _scrub_offlimb(lon_s, lat_s, verbose=False):
    """
    pyresample returns +/-inf beyond the Earth's limb, and the CONUS NW
    corner IS off-limb (radius ~5848 km vs the ~5434 km view limit). nanmin/nanmax
    do not filter inf, so it leaked into geospatial_*_max as "inf". The old code
    scrubbed this inside get_lat_lon_from_vis2 before the proj files were written.
    Scrub BOTH arrays on the union mask so lon/lat stay consistent.
    """
    bad = ~(np.isfinite(lon_s) & np.isfinite(lat_s))
    if bad.any():
        lon_s[bad] = np.nan
        lat_s[bad] = np.nan
        if verbose:
            print('   Scrubbed %d off-limb lat/lon pixels (%.3f%%).'
                  % (bad.sum(), 100.0 * bad.sum() / bad.size))
    return lon_s, lat_s


def _disk_latlon(sub_area, key_str, verbose=False):
    """
    Memory-mapped on-disk lat/lon cache (auto-generated; NOT the old
    curated sat_projection_files). Atomic write so concurrent pool workers cannot
    corrupt each other. Returned arrays are READ-ONLY -- scrub before saving.
    """
    os.makedirs(_DISK_LATLON_CACHE_DIR, exist_ok=True)
    tag  = hashlib.md5(key_str.encode()).hexdigest()[:16]
    lonf = os.path.join(_DISK_LATLON_CACHE_DIR, 'lon_' + tag + '.npy')
    latf = os.path.join(_DISK_LATLON_CACHE_DIR, 'lat_' + tag + '.npy')

    if os.path.isfile(lonf) and os.path.isfile(latf):
        try:
            lon_m = np.load(lonf, mmap_mode='r')
            lat_m = np.load(latf, mmap_mode='r')
            if lon_m.shape == sub_area.shape and lat_m.shape == sub_area.shape:
                return(lon_m, lat_m)
        except Exception:
            pass                                   # fall through and regenerate

    lon_s, lat_s = sub_area.get_lonlats()
    lon_s = np.ascontiguousarray(lon_s, dtype=np.float32)
    lat_s = np.ascontiguousarray(lat_s, dtype=np.float32)
    lon_s, lat_s = _scrub_offlimb(lon_s, lat_s, verbose=verbose)

    pid = str(os.getpid())
    try:                                           # atomic: tmp+pid -> os.replace
        np.save(lonf + '.' + pid + '.tmp', lon_s)
        np.save(latf + '.' + pid + '.tmp', lat_s)
        os.replace(lonf + '.' + pid + '.tmp.npy', lonf)
        os.replace(latf + '.' + pid + '.tmp.npy', latf)
        if verbose:
            print('   Wrote on-disk lat/lon cache: ' + os.path.basename(lonf))
    except Exception as e:
        if verbose:
            print('   Could not write lat/lon cache (%s); continuing in memory.' % e)
    return(lon_s, lat_s)


def _get_geometry(master_file, band, sat, scan_mode, sub_lon, ctr_lat, ctr_lon,
                  xy_bounds, do_subset, force_inds=None, data_shape=None,
                  cache=None, verbose=True, profile=False):
    """
    Resolve (rows, cols, sub_area, lon_slice, lat_slice).
    Satpy is used for EXACTLY two things: lat/lon arrays and area_extent.
    """
    if cache is None:
        cache = _GEOM_CACHE

    key = (sat, scan_mode, band, round(sub_lon, 4), round(ctr_lat, 4), round(ctr_lon, 4),
           tuple(xy_bounds) if do_subset else (),
           _BOUNDS_BUFFER_DEG if do_subset else 0.0,
           tuple(map(tuple, force_inds)) if force_inds is not None else None)

    if key in cache:
        cache.move_to_end(key)
        rows, cols, sub_area, lon_s, lat_s = cache[key]
        if lon_s is not None:
            return rows, cols, sub_area, lon_s, lat_s
    else:
        if verbose:
            print('New grid detected. Resolving geometry with Satpy...')
        t_geo = time.time()
        scn = Scene(filenames=[master_file], reader='abi_l1b')
        scn.load([band])
        full_area = scn[band].area                 # lazy; no pixel data touched

        if data_shape is not None and tuple(full_area.shape) != tuple(data_shape):
            raise RuntimeError('Satpy area shape ' + str(full_area.shape) +
                               ' != raw data shape ' + str(data_shape))

        if force_inds is not None:
            rows, cols = [list(force_inds[0]), list(force_inds[1])]
        elif do_subset:
            rows, cols = _window_from_bounds(full_area, xy_bounds, n=101, buffer_deg=_BOUNDS_BUFFER_DEG)
            rows = _mod_window(rows[0], rows[1], full_area.height, 128)
            cols = _mod_window(cols[0], cols[1], full_area.width,  128)
        else:
            rows, cols = [0, int(full_area.height)], [0, int(full_area.width)]

        sub_area  = _crop_area(full_area, rows, cols)
        scn       = None
        full_area = None
        gc.collect()
        cache[key] = (rows, cols, sub_area, None, None)
        if profile:
            print('   [profile] area/window resolve = %.2f sec' % (time.time() - t_geo))

    rows, cols, sub_area, _, _ = cache[key]

    t_ll = time.time()
    if _USE_DISK_LATLON_CACHE:
        lon_s, lat_s = _disk_latlon(sub_area, repr(key), verbose=verbose)
    else:
        lon_s, lat_s = sub_area.get_lonlats()
        lon_s = np.ascontiguousarray(lon_s, dtype=np.float32)
        lat_s = np.ascontiguousarray(lat_s, dtype=np.float32)
        lon_s, lat_s = _scrub_offlimb(lon_s, lat_s, verbose=verbose)
    if profile:
        print('   [profile] get_lonlats (%d px) = %.2f sec' % (sub_area.size, time.time() - t_ll))

    if sub_area.size <= _LONLAT_CACHE_MAX_PIX:
        cache[key] = (rows, cols, sub_area, lon_s, lat_s)
    while len(cache) > _GEOM_CACHE_MAX:
        cache.popitem(last=False)
    return rows, cols, sub_area, lon_s, lat_s


def _plan(out_nc, rewrite_nc, append_nc, wanted, verbose=True):
    """
    Decide the work BEFORE doing any of it.
    Returns (mode, todo, ny, nx, force_inds); mode in {'create','append','done'}.
    """
    if (not os.path.isfile(out_nc)) or rewrite_nc:
        return 'create', set(wanted), None, None, None

    if not append_nc:
        try:
            with Dataset(out_nc, 'r') as d:
                return 'done', set(), len(d.dimensions['Y']), len(d.dimensions['X']), None
        except Exception as e:
            print('Existing combined file unreadable (' + str(e) + '); rewriting it.')
            return 'create', set(wanted), None, None, None

    try:
        with Dataset(out_nc, 'r') as d:
            have   = set(d.variables.keys())
            dims   = d.dimensions
            legacy = ('IR_Y' in dims) or ('GLM_Y' in dims)
            ny, nx = len(dims['Y']), len(dims['X'])
            fx = list(np.atleast_1d(d.x_inds)) if 'x_inds' in d.ncattrs() else []
            fy = list(np.atleast_1d(d.y_inds)) if 'y_inds' in d.ncattrs() else []
            fx = [v for v in fx if not isinstance(v, str)]
            fy = [v for v in fy if not isinstance(v, str)]
    except Exception as e:
        print('Existing combined file unreadable (' + str(e) + '); rewriting it.')
        return 'create', set(wanted), None, None, None

    if legacy:
        print('Existing file uses the legacy non-universal layout; rewriting it.')
        return 'create', set(wanted), None, None, None

    todo = set(wanted) - have
    if not todo:
        if verbose:
            print('All requested variables already in ' + os.path.basename(out_nc) +
                  ' -- nothing to do.')
        return 'done', set(), ny, nx, None

    if len(fx) == 2 and len(fy) == 2:
        file_inds = ([int(fx[0]), int(fx[1])], [int(fy[0]), int(fy[1])])
    else:
        file_inds = None
    return 'append', todo, ny, nx, file_inds


def _validate_append_window(out_nc, rows, cols, computed_shape, ny_f, nx_f,
                            file_inds, do_subset):
    """
    On append, the window implied by the CURRENT keywords must
    match the window already in the file. Previously the file's window was FORCED,
    which made the mismatch undetectable -- you could silently append a full-CONUS
    variable to a file while asking for a Texas subset.
    """
    problems = []
    if tuple(computed_shape) != (int(ny_f), int(nx_f)):
        problems.append('  array shape : file is (Y=%d, X=%d) but current keywords '
                        'produce (Y=%d, X=%d)'
                        % (ny_f, nx_f, computed_shape[0], computed_shape[1]))
    if file_inds is not None:
        if ([int(rows[0]), int(rows[1])] != list(file_inds[0]) or
            [int(cols[0]), int(cols[1])] != list(file_inds[1])):
            problems.append('  grid window: file has x_inds=%s y_inds=%s but current '
                            'keywords produce x_inds=%s y_inds=%s'
                            % (list(file_inds[0]), list(file_inds[1]),
                               [int(rows[0]), int(rows[1])],
                               [int(cols[0]), int(cols[1])]))
    elif do_subset:
        problems.append('  grid window: file was written for the FULL scan '
                        '(x_inds = "") but xy_bounds is now set')

    if problems:
        raise RuntimeError(
            'Cannot append to ' + os.path.basename(out_nc) + ' -- the existing file '
            'does not match the requested domain:\n' + '\n'.join(problems) +
            '\nThe existing file was written with different xy_bounds (or a different '
            'sector/geometry). Either re-run with the original xy_bounds, or set '
            'rewrite_nc = True to regenerate the file from scratch.\n'
            'NOTE: rewrite_nc = True will also destroy any tropopause_temperature '
            'already appended by run_write_gfs_trop_temp_to_combined_ncdf.py.')
            
            
def combine_ir_glm_vis_parallel(vis_file             = os.path.join('..', '..', '..', 'goes-data', 'vis', '20200513-14', 'OR_ABI-L1b-RadM2-M6C02_G16_s20201340000494_e20201340000552_c20201340000582.nc'),
                                ir_file              = os.path.join('..', '..', '..', 'goes-data', 'ir', 'goes-data', '20200513-14', 'OR_ABI-L1b-RadM2-M6C13_G16_s20201340000494_e20201340000564_c20201340001007.nc'),
                                glm_file             = os.path.join('..', '..', '..', 'goes-data', 'out_dir', 'gridded_data.nc'),
                                layered_dir          = os.path.join('..', '..', '..', 'goes-data', 'combined_nc_dir'),
                                universal_file       = False,
                                rewrite_nc           = False,
                                append_nc            = True,
                                no_write_vis         = False,
                                no_write_glm         = True,
                                no_write_irdiff      = True,
                                no_write_cirrus      = True,
                                no_write_snowice     = True,
                                no_write_dirtyirdiff = True,
                                in_bucket_name       = 'goes-data',
                                proj                 = None,
                                xy_bounds            = [],
                                glm_thread_info      = [],
                                proj_cache           = None,
                                profile              = False,
                                verbose              = True):

    t0 = time.time()

    vis_file    = os.path.realpath(vis_file)
    ir_file     = os.path.realpath(ir_file)
    glm_file    = os.path.realpath(glm_file)
    layered_dir = os.path.realpath(layered_dir)

    file_attr = re.split('_|-', os.path.basename(ir_file))
    satellite = file_attr[5]                           # 'G19' -> satellite_name
    sat       = satellite[0].lower() + 'oes' + satellite[1:]
    scan_mode = file_attr[3]                           # RadC | RadF | RadM1 | RadM2

    out_nc = os.path.join(layered_dir,
                          file_attr[0] + '_' + file_attr[1] + '_' + file_attr[2] + '_' +
                          str(file_attr[3].split('Rad')[1]) + '_COMBINED_' +
                          '_'.join(file_attr[6:]))

    do_subset = (len(xy_bounds) > 0) and (scan_mode in ('RadC', 'RadF'))

    if not universal_file and verbose:
        print('NOTE: universal_file ignored; the universal (resampled) layout is always written.')

    wanted = set(['ir_brightness_temperature'])
    if not no_write_vis:
        wanted.add('visible_reflectance')
    if (not no_write_vis) or (not no_write_cirrus) or (not no_write_snowice):
        wanted.add('solar_zenith_angle')
    if not no_write_irdiff:
        wanted.add('ir_brightness_temperature_diff')
    if not no_write_dirtyirdiff:
        wanted.add('dirtyir_brightness_temperature_diff')
    if not no_write_cirrus:
        wanted.add('cirrus_reflectance')
    if not no_write_snowice:
        wanted.add('snowice_reflectance')
    if not no_write_glm:
        wanted.add('glm_flash_extent_density')

    mode, todo, ny_f, nx_f, file_inds = _plan(out_nc, rewrite_nc, append_nc, wanted,
                                              verbose=verbose)
    if mode == 'done':
        return (out_nc, ny_f)

    os.makedirs(os.path.dirname(out_nc), exist_ok=True)

    ir = vis = f = None
    try:
        ir_dstr = re.split('_s|_', os.path.basename(ir_file))[3]
        ird_f = dirtyir_f = cirrus_f = snowice_f = []

        need_ir      = ('ir_brightness_temperature'           in todo)
        need_vis     = ('visible_reflectance'                 in todo)
        need_zen     = ('solar_zenith_angle'                  in todo)
        need_irdiff  = ('ir_brightness_temperature_diff'      in todo)
        need_dirtyir = ('dirtyir_brightness_temperature_diff' in todo)
        need_cirrus  = ('cirrus_reflectance'                  in todo)
        need_snowice = ('snowice_reflectance'                 in todo)
        need_glm     = ('glm_flash_extent_density'            in todo)

        if need_irdiff:
            ird_dir = os.path.join(os.path.dirname(os.path.dirname(ir_file)), 'ir_diff')
            ird_f   = sorted(glob.glob(os.path.join(ird_dir, '*s' + ir_dstr + '_*.nc')))
            if len(ird_f) != 1:
                raise RuntimeError('Too many or not enough matching 6.2 micron data '
                                   'files for ' + ir_dstr + ': ' + str(ird_f))
        if need_dirtyir:
            dirtyir_dir = os.path.join(os.path.dirname(os.path.dirname(ir_file)), 'dirtyir')
            dirtyir_f   = sorted(glob.glob(os.path.join(dirtyir_dir, '*s' + ir_dstr + '_*.nc')))
            if len(dirtyir_f) != 1:
                raise RuntimeError('Too many or not enough matching 12.3 micron data '
                                   'files for ' + ir_dstr + ': ' + str(dirtyir_f))

        if need_cirrus:
            cirrus_dir = os.path.join(os.path.dirname(os.path.dirname(ir_file)), 'cirrus')
            cirrus_f   = sorted(glob.glob(os.path.join(cirrus_dir, '*s' + ir_dstr + '_*.nc')))
            if len(cirrus_f) != 1:
                raise RuntimeError('Too many or not enough matching 1.37 micron data '
                                   'files for ' + ir_dstr + ': ' + str(cirrus_f))

        if need_snowice:
            snowice_dir = os.path.join(os.path.dirname(os.path.dirname(ir_file)), 'snowice')
            snowice_f   = sorted(glob.glob(os.path.join(snowice_dir, '*s' + ir_dstr + '_*.nc')))
            if len(snowice_f) != 1:
                raise RuntimeError('Too many or not enough matching 1.6 micron data '
                                   'files for ' + ir_dstr + ': ' + str(snowice_f))

        ir = Dataset(ir_file, 'r')
        bt = get_ir_bt_from_rad(ir)

        proj_img = ir.variables['goes_imager_projection']
        sub_lon  = float(proj_img.longitude_of_projection_origin)

        try:
            ext     = ir.variables['geospatial_lat_lon_extent']
            ctr_lat = float(ext.geospatial_lat_center)
            ctr_lon = float(ext.geospatial_lon_center)
        except (AttributeError, KeyError, IndexError):
            if scan_mode.startswith('RadM'):
                raise RuntimeError('Meso scan missing geospatial_lat_lon_extent; '
                                   'cannot build a safe geometry cache key.')
            ctr_lat, ctr_lon = 0.0, 0.0

        if not no_write_vis:
            vis      = Dataset(vis_file, 'r')
            vis_img  = get_ref_from_rad(vis)
            xyres    = vis.spatial_resolution
            pat      = ' resampled onto VIS data grid'
            master   = vis_file
            band     = 'C02'
            proj_img = vis.variables['goes_imager_projection']
        else:
            vis_img  = bt * 0.0
            xyres    = ir.spatial_resolution
            pat      = ' resampled onto IR data grid'
            master   = ir_file
            band     = 'C13'

        rows, cols, sub_area, lon_s, lat_s = _get_geometry(
            master, band, sat, scan_mode, sub_lon, ctr_lat, ctr_lon,
            xy_bounds, do_subset, force_inds=None,
            data_shape=vis_img.shape, cache=proj_cache,
            verbose=verbose, profile=profile)

        r0, r1 = rows[0], rows[1]       # dim 0 (Y) -- old code's x_inds
        c0, c1 = cols[0], cols[1]       # dim 1 (X) -- old code's y_inds

        if mode == 'append':
            _validate_append_window(out_nc, rows, cols, lon_s.shape,
                                    ny_f, nx_f, file_inds, do_subset)

        bt2 = bt3 = cirrus_img = snowice_img = []
        if need_irdiff:
            with Dataset(ird_f[0], 'r') as ir2:
                bt2 = np.copy(get_ir_bt_from_rad(ir2) - bt)   # native res difference BEFORE upscale
        if need_dirtyir:
            with Dataset(dirtyir_f[0], 'r') as ir3:
                bt3 = np.copy(get_ir_bt_from_rad(ir3) - bt)
        if need_cirrus:
            with Dataset(cirrus_f[0], 'r') as cir:
                cirrus_img = get_ref_from_rad(cir)
        if need_snowice:
            with Dataset(snowice_f[0], 'r') as sno:
                snowice_img = get_ref_from_rad(sno)

        date = netCDF4.num2date(ir.variables['t'][:], ir.variables['t'].units)
        date = datetime.datetime(date.year, date.month, date.day, hour=date.hour,
                                 minute=date.minute, second=date.second,
                                 tzinfo=datetime.timezone.utc)

        glm_raw_img = []
        if need_glm:
            if len(glm_thread_info) > 0:
                glm_thread_info[0].join()
            if verbose:
                print('Waiting for gridded GLM data file')
            while not os.path.isfile(glm_file):
                time.sleep(0.50)
            with Dataset(glm_file, "r", "NETCDF4") as glm_data:
                glm_raw_img, rect = fetch_glm_to_match_ir(ir, glm_data,
                                                          _rect_color='r', _label='M1')

        bt, glm_raw_img, bt2, cirrus_img, snowice_img, bt3 = extract_universal_vars(
            vis_img, bt, glm_raw_img, bt2, cirrus_img, snowice_img, bt3, verbose=verbose)

        if need_zen or not no_write_vis or not no_write_cirrus or not no_write_snowice:
            t_sun = time.time()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                zen    = (np.radians(90.0) - get_position(date, lon_s, lat_s)['altitude']).astype(np.float32)
                coszen = np.cos(zen).astype(np.float32)
            if profile:
                print('   [profile] suncalc = %.2f sec' % (time.time() - t_sun))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            if do_subset:
                bt      = bt[r0:r1, c0:c1]
                vis_img = vis_img[r0:r1, c0:c1]
                if len(glm_raw_img) > 0: glm_raw_img = glm_raw_img[r0:r1, c0:c1]
                if len(bt2)         > 0: bt2         = bt2[r0:r1, c0:c1]
                if len(bt3)         > 0: bt3         = bt3[r0:r1, c0:c1]
                if len(cirrus_img)  > 0: cirrus_img  = cirrus_img[r0:r1, c0:c1] / coszen
                if len(snowice_img) > 0: snowice_img = snowice_img[r0:r1, c0:c1] / coszen
            else:
                if len(cirrus_img)  > 0: cirrus_img  = cirrus_img  / coszen
                if len(snowice_img) > 0: snowice_img = snowice_img / coszen

            if not no_write_vis:
                vis_img = vis_img / coszen
                vis_img = np.clip(vis_img, 0, 2)     # == old 2-line mask; NaNs preserved

        assert bt.shape == lon_s.shape, (bt.shape, lon_s.shape)
        if do_subset:
            assert (bt.shape[0] % 128 == 0) and (bt.shape[1] % 128 == 0), bt.shape

        bt      = np.asarray(bt, dtype=np.float32)
        rm_inds = ((bt < 163.0) | (~np.isfinite(bt)) | (bt > 500.0))
        bt[rm_inds] = np.nan
        if len(bt2) > 0:
            bt2 = np.asarray(bt2, dtype=np.float32)
            bt2[rm_inds] = -500.0
        if len(bt3) > 0:
            bt3 = np.asarray(bt3, dtype=np.float32)
            bt3[rm_inds] = 500.0
        rm_inds = None

        # mmap-backed arrays are read-only, so copy before writing to the file.
        lon_clean = np.ascontiguousarray(lon_s, dtype=np.float32)
        lat_clean = np.ascontiguousarray(lat_s, dtype=np.float32)

        t_write = time.time()
        Scaler  = DataScaler(nbytes=4, signed=True)

        if verbose:
            print('Writing combined VIS/IR/GLM output netCDF ' + out_nc)

        if mode == 'append':
            f = netCDF4.Dataset(out_nc, 'a', format='NETCDF4')
        else:
            f = netCDF4.Dataset(out_nc, 'w', format='NETCDF4')
        keys1 = list(f.variables.keys())

        if mode == 'create':
            f.createDimension('Y',    lon_clean.shape[0])
            f.createDimension('X',    lat_clean.shape[1])
            f.createDimension('time', 1)

            var_lon = f.createVariable('longitude', 'f4', ('Y', 'X',), zlib=True,
                                       complevel=1, least_significant_digit=3)
            var_lon.long_name     = 'longitude -180 to 180 degrees east'
            var_lon.standard_name = 'longitude'
            var_lon.units         = 'degrees_east'
            var_lon[:, :]         = lon_clean

            var_lat = f.createVariable('latitude', 'f4', ('Y', 'X',), zlib=True,
                                       complevel=1, least_significant_digit=3)
            var_lat.long_name     = 'latitude -90 to 90 degrees north'
            var_lat.standard_name = 'latitude'
            var_lat.units         = 'degrees_north'
            var_lat[:, :]         = lat_clean

            var_t = f.createVariable('time', np.float64, ('time',))
            var_t.long_name     = ir.variables['t'].long_name
            var_t.standard_name = ir.variables['t'].standard_name
            var_t.units         = ir.variables['t'].units
            var_t[:]            = np.copy(np.asarray(ir.variables['t'][:]))

            image_projection = f.createVariable('imager_projection', np.int32, zlib=True)
            image_projection.long_name                      = proj_img.long_name
            image_projection.satellite_name                 = satellite      # 'G19'
            image_projection.grid_mapping_name              = proj_img.grid_mapping_name
            image_projection.perspective_point_height       = proj_img.perspective_point_height
            image_projection.semi_major_axis                = proj_img.semi_major_axis
            image_projection.semi_minor_axis                = proj_img.semi_minor_axis
            image_projection.inverse_flattening             = proj_img.inverse_flattening
            image_projection.latitude_of_projection_origin  = proj_img.latitude_of_projection_origin
            image_projection.longitude_of_projection_origin = proj_img.longitude_of_projection_origin
            image_projection.sweep_angle_axis               = proj_img.sweep_angle_axis

            ex_l, ex_b, ex_r, ex_t  = sub_area.area_extent
            image_projection.bounds = (str(ex_l) + ',' + str(ex_r) + ',' +
                                       str(ex_b) + ',' + str(ex_t))
            image_projection.bounds_units = 'm'

            f.proj4_string = (
                '+proj=geos +lon_0=' + str(proj_img.longitude_of_projection_origin) +
                ' +h=' + str(proj_img.perspective_point_height) +
                ' +sweep=' + str(proj_img.sweep_angle_axis) +
                ' +a=' + str(proj_img.semi_major_axis) +
                ' +b=' + str(proj_img.semi_minor_axis) +
                ' +rf=' + str(proj_img.inverse_flattening) +
                ' +ellps=GRS80')

            f.Conventions = 'CF-1.8'

            if os.path.isfile(glm_file) and not no_write_glm:
                f.description = ("This file combines unscaled IR data, Visible data, and GLM data "
                                 "into one NetCDF file. The VIS data is on its original grid but is "
                                 "normalized by the solar zenith angle. The GLM data is resampled "
                                 "onto the IR grid using glmtools for files \u00b12.5 min from VIS/IR "
                                 "analysis time. The IR and GLM data are then upscaled onto the VIS "
                                 "grid using cv2.resize with interpolation set as cv2.INTER_NEAREST. "
                                 "Lastly, the GLM data is smoothed by ndimage.median_filter(glm_data, 3). "
                                 "x_inds show 0th dimension min and max indices of subsetting region. "
                                 "y_inds show 1st dimension.")
            else:
                f.description = ("This file combines unscaled IR data and Visible data but no GLM data "
                                 "into one NetCDF file. The VIS data is normalized by the solar zenith "
                                 "angle. x_inds show 0th dimension min and max indices of subsetting "
                                 "region. y_inds show 1st dimension.")

            f.geospatial_lat_min = str(np.nanmin(lat_clean))
            f.geospatial_lat_max = str(np.nanmax(lat_clean))
            f.geospatial_lon_min = str(np.nanmin(lon_clean))
            f.geospatial_lon_max = str(np.nanmax(lon_clean))

            f.x_inds = rows if do_subset else []
            f.y_inds = cols if do_subset else []
            f.spatial_resolution = xyres

        # ---------------- data variables ----------------
        if need_ir and 'ir_brightness_temperature' not in keys1:
            var_ir = f.createVariable('ir_brightness_temperature', np.int32,
                                      ('time', 'Y', 'X',), zlib=True, complevel=1,
                                      fill_value=Scaler._FillValue)
            var_ir.set_auto_maskandscale(False)
            var_ir.long_name     = 'Infrared Brightness Temperature Image' + pat
            var_ir.standard_name = 'IR_brightness_temperature'
            var_ir.units         = 'kelvin'
            var_ir.coordinates   = 'longitude latitude time'
            data, scale_ir, offset_ir = Scaler.scaleData(bt)
            var_ir[0, :, :]      = data
            var_ir.add_offset    = offset_ir
            var_ir.scale_factor  = scale_ir
            bt = data = None

        if need_vis and 'visible_reflectance' not in keys1:
            var_vis = f.createVariable('visible_reflectance', np.int32,
                                       ('time', 'Y', 'X',), zlib=True, complevel=1,
                                       fill_value=Scaler._FillValue)
            var_vis.set_auto_maskandscale(False)
            var_vis.long_name     = 'Visible Reflectance Normalized by Solar Zenith Angle'
            var_vis.standard_name = 'Visible_Reflectance'
            var_vis.units         = 'reflectance_normalized_by_solar_zenith_angle'
            var_vis.coordinates   = 'longitude latitude time'
            data, scale_vis, offset_vis = Scaler.scaleData(np.asarray(vis_img))
            var_vis[0, :, :]      = data
            var_vis.add_offset    = offset_vis
            var_vis.scale_factor  = scale_vis
            vis_img = data = None

        if need_zen and 'solar_zenith_angle' not in keys1:
            var_zen = f.createVariable('solar_zenith_angle', np.int32,
                                       ('time', 'Y', 'X',), zlib=True, complevel=1,
                                       fill_value=Scaler._FillValue, least_significant_digit=2)
            var_zen.set_auto_maskandscale(False)
            var_zen.long_name     = 'Solar Zenith Angle'
            var_zen.standard_name = 'solar_zenith_angle'
            var_zen.units         = 'degrees'
            data, scale_zen, offset_zen = Scaler.scaleData(np.degrees(zen).astype(np.float32))
            var_zen[0, :, :]      = data
            var_zen.add_offset    = offset_zen
            var_zen.scale_factor  = scale_zen
            data = None
        zen = None; coszen = None

        if need_irdiff and len(bt2) > 0 and 'ir_brightness_temperature_diff' not in keys1:
            var_ir2 = f.createVariable('ir_brightness_temperature_diff', np.int32,
                                       ('time', 'Y', 'X',), zlib=True, complevel=1,
                                       fill_value=Scaler._FillValue, least_significant_digit=4)
            var_ir2.set_auto_maskandscale(False)
            var_ir2.long_name     = '6.2 - 10.3 micron Infrared Brightness Temperature Image' + pat
            var_ir2.standard_name = 'IR_brightness_temperature_difference'
            var_ir2.units         = 'kelvin'
            var_ir2.coordinates   = 'longitude latitude time'
            data, scale_ir2, offset_ir2 = Scaler.scaleData(bt2)
            var_ir2[0, :, :]      = data
            var_ir2.add_offset    = offset_ir2
            var_ir2.scale_factor  = scale_ir2
            bt2 = data = None

        if need_dirtyir and len(bt3) > 0 and 'dirtyir_brightness_temperature_diff' not in keys1:
            var_ir3 = f.createVariable('dirtyir_brightness_temperature_diff', np.int32,
                                       ('time', 'Y', 'X',), zlib=True, complevel=1,
                                       fill_value=Scaler._FillValue, least_significant_digit=4)
            var_ir3.set_auto_maskandscale(False)
            var_ir3.long_name     = ('12.3 - 10.3 micron Dirty Infrared Brightness Temperature '
                                     'Difference Image' + pat)
            var_ir3.standard_name = 'Dirty_IR_brightness_temperature_difference'
            var_ir3.units         = 'kelvin'
            var_ir3.coordinates   = 'longitude latitude time'
            data, scale_ir3, offset_ir3 = Scaler.scaleData(bt3)
            var_ir3[0, :, :]      = data
            var_ir3.add_offset    = offset_ir3
            var_ir3.scale_factor  = scale_ir3
            bt3 = data = None

        if need_cirrus and len(cirrus_img) > 0 and 'cirrus_reflectance' not in keys1:
            var_cirrus = f.createVariable('cirrus_reflectance', np.int32,
                                          ('time', 'Y', 'X',), zlib=True, complevel=1,
                                          fill_value=Scaler._FillValue, least_significant_digit=4)
            var_cirrus.set_auto_maskandscale(False)
            var_cirrus.long_name     = '1.37 micron Near-Infrared Reflectance Image' + pat
            var_cirrus.standard_name = 'Cirrus_Band_Reflectance'
            var_cirrus.units         = 'reflectance_normalized_by_solar_zenith_angle'
            var_cirrus.coordinates   = 'longitude latitude time'
            data, scale_cirrus, offset_cirrus = Scaler.scaleData(np.asarray(cirrus_img))
            var_cirrus[0, :, :]      = data
            var_cirrus.add_offset    = offset_cirrus
            var_cirrus.scale_factor  = scale_cirrus
            cirrus_img = data = None

        if need_snowice and len(snowice_img) > 0 and 'snowice_reflectance' not in keys1:
            var_snowice = f.createVariable('snowice_reflectance', np.int32,
                                           ('time', 'Y', 'X',), zlib=True, complevel=1,
                                           fill_value=Scaler._FillValue, least_significant_digit=4)
            var_snowice.set_auto_maskandscale(False)
            var_snowice.long_name     = '1.6 micron Near-Infrared Reflectance Image' + pat
            var_snowice.standard_name = 'Snow_Ice_Band_Reflectance'
            var_snowice.units         = 'reflectance_normalized_by_solar_zenith_angle'
            var_snowice.coordinates   = 'longitude latitude time'
            data, scale_snowice, offset_snowice = Scaler.scaleData(np.asarray(snowice_img))
            var_snowice[0, :, :]      = data
            var_snowice.add_offset    = offset_snowice
            var_snowice.scale_factor  = scale_snowice
            snowice_img = data = None

        if need_glm and len(glm_raw_img) > 0 and 'glm_flash_extent_density' not in keys1:
            var_glm = f.createVariable('glm_flash_extent_density', np.int32,
                                       ('time', 'Y', 'X',), zlib=True, complevel=1,
                                       fill_value=Scaler._FillValue, least_significant_digit=4)
            var_glm.set_auto_maskandscale(False)
            var_glm.long_name     = ('Flash extent density within +/- 2.5 min of time variable' +
                                     pat + ' and then smoothed using Gaussian filter')
            var_glm.standard_name = 'Flash_extent_density'
            var_glm.units         = 'Count per nominal 3136 microradian^2 pixel per 1.0 min'
            var_glm.coordinates   = 'longitude latitude time'
            data, scale_glm, offset_glm = Scaler.scaleData(glm_raw_img)
            var_glm[0, :, :]      = data
            var_glm.add_offset    = offset_glm
            var_glm.scale_factor  = scale_glm
            glm_raw_img = data = None

        shape_arr = lon_clean.shape[0]
        if profile:
            print('   [profile] variable scale + zlib write = %.2f sec' % (time.time() - t_write))

    finally:
        for _h in (ir, vis, f):
            try:
                if _h is not None:
                    _h.close()
            except Exception:
                pass

    if verbose:
        print('Time to write data combined netCDF file = ' + str(time.time() - t0) + 'sec')
    
    return(out_nc, shape_arr)


def extract_universal_vars(vis, ir, glm, irdiff, cirrus, snowice, irdirty, verbose=True):
    '''Resamples the IR and GLM data onto the VIS data grid. (Algorithm unchanged.)'''
    if len(glm) > 0:
        glm_data = upscale_img_to_fit(glm, vis)
        glm_data = ndimage.median_filter(glm_data, 3)
    else:
        glm_data = []
    ir_data      = upscale_img_to_fit(ir, vis)
    irdiff_data  = upscale_img_to_fit(irdiff,  vis) if len(irdiff)  > 0 else []
    cirrus_data  = upscale_img_to_fit(cirrus,  vis) if len(cirrus)  > 0 else []
    snowice_data = upscale_img_to_fit(snowice, vis) if len(snowice) > 0 else []
    irdirty_data = upscale_img_to_fit(irdirty, vis) if len(irdirty) > 0 else []
    
    return(ir_data, glm_data, irdiff_data, cirrus_data, snowice_data, irdirty_data)


if __name__ == '__main__':
    sys.exit()