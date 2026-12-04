#+
# Name:
#     mtg_combine_ir_glm_vis_parallel.py
# Purpose:
#     This is a script to create the combined netCDF file for MTG data files
# Calling sequence:
#     import mtg_combine_ir_glm_vis_parallel
# Input:
#     None.
# Functions:
#     _mod_window             : Expand/align a window to a multiple of `mod` (and `align`)
#     _window_from_bounds     : (rows, cols) full-disk window from a lon/lat box
#     _crop_area              : Sub-AreaDefinition for a full-disk window (signed-dy safe)
#     _bounds_from_area       : imager_projection.bounds as left,right,bottom,top
#     _scrub_offlimb          : Replace +/-inf beyond the Earth limb with NaN
#     _disk_latlon            : Memory-mapped on-disk lat/lon cache (atomic write)
#     _check_full_disk        : Assert satpy padded to the full disk
#     _get_geometry           : Resolve (rows, cols, sub_area, lon, lat) with caching
#     _solar_zenith           : Solar zenith angle, exact or correctly downsampled
#     _slice_and_match        : Slice a channel to the window and match the master grid
#     _safe_scale             : DataScaler.scaleData with an all-NaN guard
#     _plan                   : Decide create/append/done BEFORE doing any work
#     _validate_append_window : Refuse to append a mismatched domain
#     mtg_get_ir_bt_from_rad  : Radiance -> brightness temperature (UNCHANGED, verification)
#     mtg_get_ref_from_rad    : Radiance -> reflectance (UNCHANGED, verification)
#     get_lat_lon_from_mtg    : Legacy, UNCHANGED (kept for external importers)
#     get_lat_lon_from_mtg2   : Legacy, UNCHANGED (kept for external importers)
#     upscale_img_to_fit      : cv2.resize INTER_NEAREST (UNCHANGED)
#     mtg_combine_ir_glm_vis_parallel : Creates and writes the combined netCDF file
# Output:
#     Combined ir_vis_glm netCDF file. Returns (out_nc, Y dimension size).
# Keywords:
#     infile               : String keyword specifying MTG data filename and path
#                            DEFAULT = '../../../mtg-data/20241029/data/W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+FCI-1C-RRAD-HRFI-FD--CHK-BODY---NC4E_C_EUMT_20241029140421_IDPFI_OPE_20241029140007_20241029140017_N__C_0085_0001.nc'
#     layered_dir          : String keyword specifying directory to send the combined layer netCDF file
#                            DEFAULT = '../../../goes-data/combined_nc_dir/'
#     universal_file       : IF keyword set (True), write combined netCDF file that can be read universally. GLM and IR data resampled onto VIS data grid. 
#                            DEFAULT = False
#     rewrite_nc           : IF keyword set (True), rewrite the combined ir/vis/glm netCDF file.
#                            DEFAULT = False (do not rewrite combined netCDF file if one exists. Write if it does not exist though)
#     append_nc            : IF keyword set (True), append the combined ir/vis/glm netCDF file.
#                            DEFAULT = True-> Append existing netCDF file
#     no_write_vis         : IF keyword set, do not write the VIS data to the combined modality netCDF file. Setting this 
#                            keyword = True makes you write only the IR data. 
#                            DEFAULT = False -> write the IR and VIS data.
#     no_write_glm         : IF keyword set, do not write the GLM data to the combined modality netCDF file. Setting this 
#                            keyword = True makes you plot only the VIS and IR data. 
#                            DEFAULT = True -> only write the VIS and IR data.
#     no_write_irdiff      : IF keyword set, do not write the 6.3 micron IR data to the combined modality netCDF file. Setting this 
#                            keyword = True makes you plot only the VIS and IR data. 
#                            DEFAULT = True -> only write the VIS and IR data.
#     no_write_cirrus      : IF keyword set, write the difference between 1.37 micron to file.  
#                            DEFAULT = True -> only write the VIS and IR and glm data.
#     no_write_snowice     : IF keyword set, write the difference between 1.6 micron to file.  
#                            DEFAULT = True -> only write the VIS and IR and glm data.
#     no_write_dirtyirdiff : IF keyword set, write the difference between 12-10 micron to file.  
#                            DEFAULT = True -> only write the VIS and IR and glm data.
#     in_bucket_name       : Google cloud storage bucket to read raw IR/GLM/VIS files.
#                            DEFAULT = 'goes-data'
#     proj                 : metpy and xarray list containing object giving projection of plot, xmin, xmax, ymin, ymax. ex. [<cartopy.crs.Geostationary object at 0x7fa37f4fa130>, x.min(), x.max(), y.min(), y.max()]
#                            DEFAULT = None -> no projection to save to netCDF file.
#     xy_bounds            : ARRAY of floating point values giving the domain boundaries the user wants to restrict the combined netCDF and output image to
#                            [x0, y0, x1, y1]
#                            DEFAULT = [] -> write combined netCDF data for full scan region.
#     glm_thread_info      : GLM data thread info within list. If list is empty, then just read GLM data. If not empty, wait for thread to finish.
#     proj_cache           : Dict-like geometry cache. If None, uses the module-level per-process
#                            _GEOM_CACHE. Do NOT pass a multiprocessing.Manager().dict() -- pickling
#                            large arrays through a pipe is slower than recomputing. DEFAULT = None
#     reader_kwargs        : Passed to satpy Scene. NOTE clip_negative_radiances was
#                            verified to be a no-op for these files. DEFAULT = None
#     mod_window           : Output dims forced to a multiple of this when subsetting.
#                            128 for the UNet. Set 1 to disable. DEFAULT = 128
#     mod_full_disk        : Also force the FULL-disk/sector case to a multiple of
#                            mod_window. DEFAULT = False.
#     bounds_from          : 'centers' (matches the old proj_extent exactly) or 'edges'
#                            (what imshow technically wants). DEFAULT = 'centers'
#     sza_downsample       : 1 = exact full-resolution solar zenith angle (matches old).
#                            >1 = coarse grid + interpolation. DEFAULT = 1
#     strict_append        : Raise if an existing file's domain does not match the
#                            current keywords. DEFAULT = True
#     profile              : BOOL. Print timing for geometry / suncalc / write steps. DEFAULT = False
#     verbose              : BOOL keyword to specify whether or not to print verbose informational messages.
#                            DEFAULT = True which implies to print verbose informational messages
# Author and history:
#     John W. Cooney           2024-12-19. (Taken from combine_ir_glm.py but applied to MTG)
#                              2026-03-27. (Added projection file caching via proj_cache keyword)
#                              2026-11-30. (Satpy/pyresample gridding instead of intermediate
#                                           projection files. Orientation left SOUTH-UP as
#                                           satpy delivers it, matching the old output and
#                                           img_from_three_modalities2's origin='lower'.
#                                           Window forced to a multiple of 128 AND aligned to
#                                           the coarsest/master resolution ratio so every
#                                           per-resolution slice divides exactly. Index-based
#                                           slicing instead of Scene.crop to avoid sub-pixel
#                                           drift between the 500 m / 1 km / 2 km grids.
#                                           Ported _plan/_validate_append_window, bounded LRU,
#                                           atomic on-disk lat/lon cache, sub-area cropping
#                                           before get_lonlats, RuntimeError instead of
#                                           exit() inside pool workers.)
#-

### Environment Setup ###
# Package imports
import os
import sys
import re
import glob
import time
import datetime
import warnings
import hashlib
import gc
from collections import OrderedDict

import numpy as np
import cv2
cv2.setNumThreads(2)                                   # Keep pool workers from oversubscribing
import netCDF4
from netCDF4 import Dataset
import xarray as xr

import dask
dask.config.set(scheduler='synchronous')               # No dask thread pool per worker

from satpy import Scene, DataQuery
from pyresample.geometry import AreaDefinition         # ships with satpy; not a new dependency
from suncalc import get_position

from glm_gridder.dataScaler import DataScaler
from glm_gridder.glm_data_processing import *


# --------------------------------------------------------------------------------
# FCI full-disk grid sizes, used ONLY to verify that satpy padded to the full disk.
# Pixel size and extent are always DERIVED from the area, never hardcoded.
# --------------------------------------------------------------------------------
_FCI_FULL_DISK_N = {500: 22272, 1000: 11136, 2000: 5568}

# key -> (satpy name, native resolution m, raw netCDF group, product, kind, label)
_CH = {
    'ir_105_hr' : ('ir_105',  1000, 'data/ir_105_hr/measured', 'HRFI',  'bt',  '10.5 um HRFI IR'),
    'ir_105'    : ('ir_105',  2000, 'data/ir_105/measured',    'FDHSI', 'bt',  '10.5 um FDHSI IR'),
    'wv_63'     : ('wv_63',   2000, 'data/wv_63/measured',     'FDHSI', 'bt',  '6.3 um WV'),
    'ir_123'    : ('ir_123',  2000, 'data/ir_123/measured',    'FDHSI', 'bt',  '12.3 um dirty IR'),
    'nir_13'    : ('nir_13',  1000, 'data/nir_13/measured',    'FDHSI', 'ref', '1.3 um cirrus'),
    'nir_16'    : ('nir_16',  1000, 'data/nir_16/measured',    'FDHSI', 'ref', '1.6 um snow/ice'),
    'vis_06_hr' : ('vis_06',   500, 'data/vis_06_hr/measured', 'HRFI',  'ref', '0.6 um HRFI VIS'),
}

# Satpy returns reflectance in PERCENT and ALREADY includes the sun-earth distance
# correction. Verified: satpy/100 == mtg_get_ref_from_rad to float32 epsilon.
_REF_SCALE = 1.0 / 100.0

# Bounded LRU, per process. Archived runs process one grid, so a single entry gives
# a 100% hit rate at minimum RAM. Sub-areas are cropped BEFORE get_lonlats() so the
# full-disk 500 m lat/lon pair (~4 GB) is never materialised for a subset.
_GEOM_CACHE           = OrderedDict()
_GEOM_CACHE_MAX       = 1
_LONLAT_CACHE_MAX_PIX = 100_000_000

# On-disk lat/lon cache. Opt out with MTG_COMBINE_NO_DISK_CACHE=1 (this is open
# source; not everyone wants us writing into their home directory).
_USE_DISK_LATLON_CACHE = (os.environ.get('MTG_COMBINE_NO_DISK_CACHE', '0') != '1')
_DISK_LATLON_CACHE_DIR = os.environ.get(
    'MTG_COMBINE_CACHE_DIR',
    os.path.join(os.path.expanduser('~'), '.cache', 'combine_ir_glm_vis'))

_BOUNDS_BUFFER_DEG = 0.3                               # Pad xy_bounds before windowing
_AU_KM             = 149597870.7

_SECTOR_CHUNKS = {                                     # Same ranges as the old module
    'q4': range(29, 41), 'q3': range(20, 31), 'q2': range(10, 22), 'q1': range(1, 14),
    't3': range(26, 41), 't2': range(13, 28), 't1': range(1, 17),
    'h2': range(20, 41), 'h1': range(1, 22),
    'f' : range(1, 41),  'fd': range(1, 41),  'full': range(1, 41),
}


def _mod_window(lo, hi, limit, mod=128, align=1):
    """
    Expand [lo, hi] outward so the span is a multiple of `mod` AND `lo` is a
    multiple of `align`.

      1. Pad evenly on both sides.
      2. Ran off the low edge  -> push the ENTIRE deficit onto hi.
      3. Ran off the high edge -> push the ENTIRE overflow onto lo.
      4. Shrink inward ONLY if the span cannot physically fit inside `limit`.
      5. Slide (not shrink) so lo lands on a multiple of `align`.

    `align` makes the window divide exactly at every COARSER resolution. With a
    500 m master and 2 km channels align = 4, so rows//4 and cols//4 are exact and
    slice-then-resize is mathematically identical to the old resize-then-slice.
    Because mod (128) is a multiple of align (1, 2 or 4), sliding by a multiple of
    `align` preserves span % mod == 0.
    """
    lo, hi, limit = int(lo), int(hi), int(limit)
    align = max(int(align), 1)

    if mod is None or mod <= 1:                        # Alignment only
        lo, hi = max(lo, 0), min(hi, limit)
        if align > 1:
            lo -= lo % align
            hi -= hi % align
        return [int(lo), int(hi)]

    if limit < mod:
        hi = limit - (limit % align) if align > 1 else limit
        return [0, int(hi)]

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
    if span % mod:                                     # Cannot fit; shrink to largest multiple
        span = (span // mod) * mod
        hi   = lo + span

    if align > 1 and (lo % align):                     # Slide onto an align boundary
        shift = lo % align
        if lo - shift >= 0:
            lo -= shift
            hi -= shift
        else:
            add = align - shift
            lo += add
            hi += add
        if hi > limit:
            over = ((hi - limit) + align - 1) // align * align
            lo  -= over
            hi  -= over

    if hi <= lo or lo < 0 or hi > limit or ((hi - lo) % mod) or (lo % align):
        raise RuntimeError(
            '_mod_window could not produce a valid window: lo=%s hi=%s limit=%s '
            'mod=%s align=%s. The requested domain is probably smaller than %s '
            'pixels, or sits hard against the edge of the disk.'
            % (lo, hi, limit, mod, align, mod))
    return [int(lo), int(hi)]


def _window_from_bounds(area, xy_bounds, n=101, buffer_deg=0.0):
    """
    (rows, cols) in the area's own index space bounding the lon/lat box.

    Lattice is 101 per side, not 10: the geostationary-grid image of a lat/lon box
    is CURVED, so sparse sampling under-covers the bulging edges by several pixels.
    ~10k lookups, a few ms, ONCE per unique grid.
    """
    max_y, max_x = area.shape
    lo_lon = xy_bounds[0] - buffer_deg
    hi_lon = xy_bounds[2] + buffer_deg
    lo_lat = max(xy_bounds[1] - buffer_deg, -89.9)     # clamp at the poles
    hi_lat = min(xy_bounds[3] + buffer_deg,  89.9)

    LON, LAT = np.meshgrid(np.linspace(lo_lon, hi_lon, n),
                           np.linspace(lo_lat, hi_lat, n))

    # NOTE: renamed get_array_indices_from_lonlat in newer pyresample.
    if hasattr(area, 'get_array_indices_from_lonlat'):
        cols, rows = area.get_array_indices_from_lonlat(LON.ravel(), LAT.ravel())
    else:
        cols, rows = area.get_xy_from_lonlat(LON.ravel(), LAT.ravel())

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

    SIGNED-dy SAFE. FCI areas are SOUTH-UP: area_extent is (x_ll, y_ll, x_ur, y_ur)
    with y_ur < y_ll, so dy < 0 and pyresample's y(row) = y_ur - (row+0.5)*dy
    INCREASES with row. The arithmetic below preserves that inversion, which is why
    no flip is ever needed. Verified against the files:
      rows [4066, 4195] of the 2 km disk -> sub extent (.., 2822000.0, .., 2564000.0)
      lat[0, mid] = 24.3116  ->  lat[-1, mid] = 27.0343

    Cropping BEFORE get_lonlats() is the difference between ~40 MB and ~4 GB for a
    Spain-sized subset of the 500 m disk (and was the cause of the earlier segfault).
    """
    left, bottom, right, top = area.area_extent        # bottom = y_ll, top = y_ur
    dx = (right - left) / area.width                   # > 0
    dy = (top - bottom) / area.height                  # < 0 for FCI
    ext = (left + cols[0] * dx,                        # x_ll
           top  - rows[1] * dy,                        # y_ll
           left + cols[1] * dx,                        # x_ur
           top  - rows[0] * dy)                        # y_ur
    return AreaDefinition(str(area.area_id) + '_sub', area.description, area.proj_id,
                          area.crs, int(cols[1] - cols[0]), int(rows[1] - rows[0]), ext)


def _bounds_from_area(area, mode='centers'):
    """
    Return (left, right, bottom, top) in metres for imager_projection.bounds.

    'centers' reproduces the OLD proj_extent, which was nanmin/nanmax of the
    PIXEL-CENTRE x1/y1 arrays. img_from_three_modalities2 parses bounds as
    [left, right, bottom, top] and feeds it to imshow(extent=...), so that order
    is what we write. Sign-safe against the inverted FCI y extent.
    """
    x_ll, y_ll, x_ur, y_ur = area.area_extent
    dx = abs((x_ur - x_ll) / area.width)
    dy = abs((y_ur - y_ll) / area.height)
    xmin, xmax = min(x_ll, x_ur), max(x_ll, x_ur)
    ymin, ymax = min(y_ll, y_ur), max(y_ll, y_ur)
    if mode == 'edges':
        return (xmin, xmax, ymin, ymax)
    return (xmin + dx / 2.0, xmax - dx / 2.0,
            ymin + dy / 2.0, ymax - dy / 2.0)


def _scrub_offlimb(lon_s, lat_s, verbose=False):
    """
    pyresample returns +/-inf beyond the Earth's limb. nanmin/nanmax do NOT filter
    inf, so it leaks into geospatial_*_max as "inf". Scrub BOTH arrays on the UNION
    mask so lon/lat stay mutually consistent. (The old get_lat_lon_from_mtg2
    replaced inf with nanmin, which silently relocated off-limb pixels to a real
    position on the globe.)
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
    Memory-mapped on-disk lat/lon cache (auto-generated; NOT the old curated
    sat_projection_files). Atomic write so concurrent pool workers cannot corrupt
    each other. Returned arrays may be READ-ONLY mmaps -- copy before mutating.
    """
    try:
        os.makedirs(_DISK_LATLON_CACHE_DIR, exist_ok=True)
    except Exception:
        lon_s, lat_s = sub_area.get_lonlats()
        return _scrub_offlimb(np.ascontiguousarray(lon_s, dtype=np.float32),
                              np.ascontiguousarray(lat_s, dtype=np.float32),
                              verbose=verbose)

    tag  = hashlib.md5(key_str.encode()).hexdigest()[:16]
    lonf = os.path.join(_DISK_LATLON_CACHE_DIR, 'lon_' + tag + '.npy')
    latf = os.path.join(_DISK_LATLON_CACHE_DIR, 'lat_' + tag + '.npy')

    if os.path.isfile(lonf) and os.path.isfile(latf):
        try:
            lon_m = np.load(lonf, mmap_mode='r')
            lat_m = np.load(latf, mmap_mode='r')
            if lon_m.shape == sub_area.shape and lat_m.shape == sub_area.shape:
                return (lon_m, lat_m)
        except Exception:
            pass                                       # fall through and regenerate

    lon_s, lat_s = sub_area.get_lonlats()
    lon_s = np.ascontiguousarray(lon_s, dtype=np.float32)
    lat_s = np.ascontiguousarray(lat_s, dtype=np.float32)
    lon_s, lat_s = _scrub_offlimb(lon_s, lat_s, verbose=verbose)

    pid = str(os.getpid())
    try:                                               # atomic: tmp+pid -> os.replace
        np.save(lonf + '.' + pid + '.tmp', lon_s)
        np.save(latf + '.' + pid + '.tmp', lat_s)
        os.replace(lonf + '.' + pid + '.tmp.npy', lonf)
        os.replace(latf + '.' + pid + '.tmp.npy', latf)
        if verbose:
            print('   Wrote on-disk lat/lon cache: ' + os.path.basename(lonf))
    except Exception as e:
        if verbose:
            print('   Could not write lat/lon cache (%s); continuing in memory.' % e)
    return (lon_s, lat_s)


def _check_full_disk(area, res_m):
    """
    Satpy's fci_l1c_nc reader pads missing chunks out to the full disk. VERIFIED:
    12 of 41 chunks still yield (5568, 5568) at 2 km and (11136, 11136) at 1 km,
    and pad_data=False is accepted but NOT honoured in satpy 0.59.0.

    Full-disk padding is what makes the window indices (and therefore the cache key
    and the x_inds/y_inds attributes) independent of which chunks were supplied.
    If a future satpy stops padding, fail loudly rather than silently shifting the
    grid under the ML model.
    """
    N = _FCI_FULL_DISK_N.get(int(res_m))
    if N is None:
        raise RuntimeError('No known FCI full-disk size for resolution %s m' % res_m)
    if tuple(area.shape) != (N, N):
        raise RuntimeError(
            'Satpy returned a %s grid for %d m but the FCI full disk is (%d, %d). '
            'This module assumes the reader pads missing chunks to the full disk so '
            'that window indices are chunk-independent. Your satpy version appears '
            'to behave differently -- please report this before using the output.'
            % (tuple(area.shape), res_m, N, N))
    return area


# ================================================================================
# Geometry resolution + caching
# ================================================================================
def _get_geometry(files, master_key, sat, domain_sector, xy_bounds, do_subset,
                  mod_window, align, reader_kwargs, cache=None,
                  verbose=True, profile=False):
    """
    Resolve (rows, cols, sub_area, lon, lat, fd_shape) for the MASTER grid.
    rows/cols are full-disk indices; row 0 is SOUTH (see _crop_area).
    """
    if cache is None:
        cache = _GEOM_CACHE

    name, res_m, _grp, _prod, _kind, _lbl = _CH[master_key]
    key = (sat, domain_sector, master_key, res_m,
           tuple(xy_bounds) if do_subset else (),
           _BOUNDS_BUFFER_DEG if do_subset else 0.0,
           int(mod_window), int(align))

    if key in cache:
        cache.move_to_end(key)
        rows, cols, sub_area, lon_s, lat_s, fd_shape = cache[key]
        if lon_s is not None:
            return rows, cols, sub_area, lon_s, lat_s, fd_shape
    else:
        if verbose:
            print('New MTG grid detected. Resolving geometry with Satpy/pyresample...')
        t_geo = time.time()
        q   = DataQuery(name=name, resolution=res_m)
        scn = Scene(filenames=files, reader='fci_l1c_nc',
                    reader_kwargs=(reader_kwargs or None))
        scn.load([q])
        fd_area = _check_full_disk(scn[q].area, res_m)  # lazy; no pixel data touched

        if do_subset:
            rows, cols = _window_from_bounds(fd_area, xy_bounds, n=101,
                                             buffer_deg=_BOUNDS_BUFFER_DEG)
            r_in, c_in = list(rows), list(cols)
            rows = _mod_window(rows[0], rows[1], fd_area.height, mod_window, align)
            cols = _mod_window(cols[0], cols[1], fd_area.width,  mod_window, align)
            if verbose and (rows[1] - rows[0] < r_in[1] - r_in[0] or
                            cols[1] - cols[0] < c_in[1] - c_in[0]):
                print('   WARNING: the requested domain was CROPPED to satisfy '
                      'mod_window=%d.' % mod_window)
                print('            rows %s -> %s   cols %s -> %s'
                      % (r_in, rows, c_in, cols))
                print('            Set mod_window=1 to keep the full domain (the UNet '
                      'then needs its own padding).')
        else:
            rows = _mod_window(0, int(fd_area.height), fd_area.height, mod_window, align)
            cols = _mod_window(0, int(fd_area.width),  fd_area.width,  mod_window, align)

        sub_area = _crop_area(fd_area, rows, cols)
        fd_shape = (int(fd_area.height), int(fd_area.width))
        scn = fd_area = None
        gc.collect()
        cache[key] = (rows, cols, sub_area, None, None, fd_shape)
        if profile:
            print('   [profile] area/window resolve = %.2f sec' % (time.time() - t_geo))

    rows, cols, sub_area, _, _, fd_shape = cache[key]

    t_ll = time.time()
    if _USE_DISK_LATLON_CACHE:
        lon_s, lat_s = _disk_latlon(sub_area, repr(key), verbose=verbose)
    else:
        lon_s, lat_s = sub_area.get_lonlats()
        lon_s = np.ascontiguousarray(lon_s, dtype=np.float32)
        lat_s = np.ascontiguousarray(lat_s, dtype=np.float32)
        lon_s, lat_s = _scrub_offlimb(lon_s, lat_s, verbose=verbose)
    if profile:
        print('   [profile] get_lonlats (%d px) = %.2f sec'
              % (sub_area.size, time.time() - t_ll))

    if sub_area.size <= _LONLAT_CACHE_MAX_PIX:
        cache[key] = (rows, cols, sub_area, lon_s, lat_s, fd_shape)
    while len(cache) > _GEOM_CACHE_MAX:
        cache.popitem(last=False)
    return rows, cols, sub_area, lon_s, lat_s, fd_shape


# ================================================================================
# Solar zenith angle
# ================================================================================
def _solar_zenith(date_obj, lon_arr, lat_arr, downsample=1, profile=False):
    """
    Solar zenith angle in RADIANS, same shape as lon_arr.

    downsample == 1 reproduces the old behaviour exactly (default).

    downsample > 1 samples a CORNER-CONSISTENT np.linspace lattice -- not lon[::s],
    which spans only indices 0..s*floor(n/s) and therefore mis-registers the
    interpolation by up to s pixels at the far edge -- computes the angle on
    NaN-free coordinates so bilinear interpolation cannot smear NaN holes inward
    from the limb, then restores the off-limb mask at full resolution.
    """
    t0 = time.time()
    h, w = lon_arr.shape
    bad  = ~(np.isfinite(lon_arr) & np.isfinite(lat_arr))

    if downsample is None or downsample <= 1:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            zen = (np.radians(90.0)
                   - get_position(date_obj, lon_arr, lat_arr)['altitude'])
        zen = np.asarray(zen, dtype=np.float32)
    else:
        from scipy.interpolate import RegularGridInterpolator
        kh = max(int(np.ceil(h / float(downsample))) + 1, 2)
        kw = max(int(np.ceil(w / float(downsample))) + 1, 2)
        ii = np.unique(np.linspace(0, h - 1, kh).round().astype(int))
        jj = np.unique(np.linspace(0, w - 1, kw).round().astype(int))

        lon_c = np.nan_to_num(np.asarray(lon_arr[np.ix_(ii, jj)], dtype='f8'))
        lat_c = np.nan_to_num(np.asarray(lat_arr[np.ix_(ii, jj)], dtype='f8'))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            zen_c = (np.radians(90.0)
                     - get_position(date_obj, lon_c, lat_c)['altitude'])

        fn = RegularGridInterpolator((ii.astype('f8'), jj.astype('f8')),
                                     np.asarray(zen_c, dtype='f8'),
                                     method='linear', bounds_error=False,
                                     fill_value=None)
        gy, gx = np.meshgrid(np.arange(h, dtype='f8'),
                             np.arange(w, dtype='f8'), indexing='ij')
        zen = fn(np.stack((gy.ravel(), gx.ravel()), axis=-1)
                 ).reshape(h, w).astype(np.float32)
        gy = gx = None

    zen[bad] = np.nan                                  # Off-limb stays off-limb
    if profile:
        print('   [profile] solar zenith (downsample=%s) = %.2f sec'
              % (downsample, time.time() - t0))
    return zen


# ================================================================================
# Data slicing
# ================================================================================
def _slice_and_match(arr, res_m, master_res_m, rows, cols, master_shape, label=''):
    """
    Slice a native-resolution channel to the master window, then resize to the
    master shape with INTER_NEAREST (upscale OR downscale).

    Deliberately does NOT use Scene.crop(). crop() rounds its window independently
    per AreaDefinition, so a one-pixel disagreement between the 500 m, 1 km and
    2 km crops stretches or shifts the BT field relative to the coordinates --
    exactly the sub-pixel drift that would change every BT value feeding the UNet.
    Deriving each window arithmetically from the master window guarantees the
    slices are co-registered, and because the master window is a multiple of
    `align` the division is exact.
    """
    scale = float(res_m) / float(master_res_m)         # >1 coarser, <1 finer

    def _conv(v):
        x = v / scale
        if abs(x - round(x)) > 1e-9:
            raise RuntimeError(
                'Window index %d does not divide exactly at %d m for %s (scale=%s). '
                'The _mod_window align argument was computed wrong.'
                % (v, res_m, label, scale))
        return int(round(x))

    r0, r1 = _conv(rows[0]), _conv(rows[1])
    c0, c1 = _conv(cols[0]), _conv(cols[1])

    ny, nx = arr.shape
    if r0 < 0 or c0 < 0 or r1 > ny or c1 > nx:
        raise RuntimeError(
            'Requested window [%d:%d, %d:%d] falls outside the loaded %s array %s.'
            % (r0, r1, c0, c1, label, (ny, nx)))

    sub = np.asarray(arr[r0:r1, c0:c1])
    if sub.shape == tuple(master_shape):
        return sub
    return cv2.resize(sub, (int(master_shape[1]), int(master_shape[0])),
                      interpolation=cv2.INTER_NEAREST)


def _safe_scale(Scaler, data, label, verbose=True):
    """
    DataScaler.scaleData with an all-NaN guard.

    scaleData() uses np.nanmin/np.nanmax, which return NaN for an all-NaN array.
    That makes scale and offset NaN and silently writes a variable that unpacks to
    garbage. Night-time sectors, and sectors entirely off-limb for a given channel,
    can hit this.
    """
    arr = np.asarray(data)
    if arr.size == 0 or not np.isfinite(arr).any():
        if verbose:
            print('   WARNING: %s is entirely NaN/empty; writing all fill values.' % label)
        packed = np.full(arr.shape, Scaler._FillValue, dtype=Scaler.dtype)
        return packed, np.float32(1.0), np.float32(0.0)
    return Scaler.scaleData(arr)


# ================================================================================
# Plan / append validation
# ================================================================================
def _plan(out_nc, rewrite_nc, append_nc, wanted, verbose=True):
    """
    Decide the work BEFORE doing any of it. Without this, append_nc=True (the
    default) re-ran the entire satpy load, resize and SZA computation on every call
    even when every requested variable was already present.

    Returns (mode, todo, ny, nx, file_inds); mode in {'create','append','done'}.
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

    file_inds = None
    if len(fx) == 2 and len(fy) == 2:
        file_inds = ([int(fx[0]), int(fx[1])], [int(fy[0]), int(fy[1])])
    return 'append', todo, ny, nx, file_inds


def _validate_append_window(out_nc, rows, cols, computed_shape, ny_f, nx_f,
                            file_inds, do_subset, strict=True):
    """
    On append, the window implied by the CURRENT keywords must match the window
    already in the file. The old code FORCED the file's window, which made a
    mismatch undetectable -- you could silently append a full-sector variable to a
    Spain-subset file, or append to a file whose tropopause_temperature was
    computed on a different grid.

    rows -> x_inds (dim 0, Y), cols -> y_inds (dim 1, X). That is the OLD
    convention, confirmed by your existing header: x_inds = 16553, 19625 spans
    3072 = Y, and y_inds = 7364, 12228 spans 4864 = X.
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

    if not problems:
        return

    msg = ('Cannot append to ' + os.path.basename(out_nc) + ' -- the existing file '
           'does not match the requested domain:\n' + '\n'.join(problems) +
           '\nThe existing file was written with different xy_bounds (or a different '
           'sector/geometry). Either re-run with the original xy_bounds, or set '
           'rewrite_nc = True to regenerate from scratch.\n'
           'NOTE: rewrite_nc = True also destroys any tropopause_temperature or '
           'model-result variables already appended to this file.')
    if strict:
        raise RuntimeError(msg)
    print('WARNING: ' + msg)


def mtg_combine_ir_glm_vis_parallel(
        infile               = os.path.join('..', '..', '..', 'mtg-data', '20241029',
                                            'W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+FCI-1C-RRAD-HRFI-FD--CHK-TRAIL---NC4E_C_EUMT_20241029140421_IDPFI_OPE_20241029140007_20241029140017_N__C_0085_0001.nc'),
        layered_dir          = os.path.join('..', '..', '..', 'mtg-data', 'combined_nc_dir', '20241029'),
        satellite            = 'MTG1',
        domain_sector        = 'F',
        universal_file       = False,
        rewrite_nc           = False,
        append_nc            = True,
        no_write_vis         = False,
        no_write_glm         = True,
        no_write_irdiff      = True,
        no_write_cirrus      = True,
        no_write_snowice     = True,
        no_write_dirtyirdiff = True,
        in_bucket_name       = 'mtg-data',
        proj                 = None,
        xy_bounds            = [],
        glm_thread_info      = [],
        proj_cache           = None,
        reader_kwargs        = None,
        mod_window           = 128,
        mod_full_disk        = False,
        bounds_from          = 'centers',
        sza_downsample       = 1,
        strict_append        = True,
        profile              = False,
        verbose              = True):

    t00 = time.time()
    infile      = os.path.realpath(infile)
    layered_dir = os.path.realpath(layered_dir)
    glm_file    = 'dfs'                                # Placeholder

    # ---------------- filename metadata (identical parsing to the old module) -----
    file_attr = re.split(r'_|-|,|\+', os.path.basename(infile))
    sat0      = file_attr[6]                           # 'MTI1' -> satellite_name
    sat       = satellite.lower()
    sector    = file_attr[11]                          # 'FD' -- used for the BODY glob
    fnum      = file_attr[-2]                          # repeat cycle in day, e.g. '0043'
    fres      = file_attr[10]                          # 'HRFI' or 'FDHSI'
    fdir      = os.path.dirname(infile)
    proc_lvl  = 'L' + file_attr[8].lower()             # '1C' -> 'L1c'
    ins       = file_attr[7]                           # 'FCI'
    ds        = file_attr[23]
    de        = file_attr[24]

    ds0 = datetime.datetime.strptime(ds, "%Y%m%d%H%M%S")
    de0 = datetime.datetime.strptime(de, "%Y%m%d%H%M%S")
    dc0 = ds0 + (de0 - ds0) / 2.0

    dsec = domain_sector.lower()
    if dsec not in _SECTOR_CHUNKS:
        raise RuntimeError("Sector '%s' is not supported. Valid: %s"
                           % (domain_sector, sorted(_SECTOR_CHUNKS)))
    chunk_set = set(_SECTOR_CHUNKS[dsec])

    out_nc = os.path.join(
        layered_dir,
        'OR_%s_%s_%s_COMBINED_s%s_e%s_c%s.nc'
        % (ins, proc_lvl, domain_sector,
           ds0.strftime("%Y%j%H%M%S0"), de0.strftime("%Y%j%H%M%S0"),
           dc0.strftime("%Y%j%H%M%S0")))

    do_subset = (len(xy_bounds) > 0)
    if not universal_file and verbose:
        print('NOTE: universal_file ignored; the universal (resampled) layout is '
              'always written.')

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

    mode, todo, ny_f, nx_f, file_inds = _plan(out_nc, rewrite_nc, append_nc,
                                              wanted, verbose=verbose)
    if mode == 'done':
        return (out_nc, ny_f)

    need = {'ir'     : 'ir_brightness_temperature'           in todo,
            'vis'    : 'visible_reflectance'                 in todo,
            'zen'    : 'solar_zenith_angle'                  in todo,
            'irdiff' : 'ir_brightness_temperature_diff'      in todo,
            'dirtyir': 'dirtyir_brightness_temperature_diff' in todo,
            'cirrus' : 'cirrus_reflectance'                  in todo,
            'snowice': 'snowice_reflectance'                 in todo,
            'glm'    : 'glm_flash_extent_density'            in todo}

    if need['glm']:
        raise RuntimeError(
            'GLM/lightning is not implemented for MTG. fetch_glm_to_match_ir() '
            'indexes _ir_dataset.variables["x"]/["y"], which do not exist in the '
            'FCI data/<chan>/measured groups. Leave no_write_glm = True.')

    os.makedirs(os.path.dirname(out_nc), exist_ok=True)

    # ---------------- locate BODY chunk files -------------------------------------
    files = sorted(glob.glob(os.path.join(
        fdir, '*MTI%s*%s-%s-*-BODY-*_%s_*.nc' % (satellite[-1], fres, sector, fnum))))
    if len(files) == 0:
        raise RuntimeError('No %s BODY chunk files found in %s for repeat cycle %s'
                           % (fres, fdir, fnum))

    def _chunk_of(f):
        return int(re.split(r'_|-|,|\+|\.nc', os.path.basename(f))[-2])

    hr_files  = [f for f in files if _chunk_of(f) in chunk_set]
    if len(hr_files) == 0:
        raise RuntimeError('No %s chunks in range %s-%s found for sector %s in %s'
                           % (fres, min(chunk_set), max(chunk_set), domain_sector, fdir))

    # Which channels do we actually need, and from which product?
    need_keys = []
    if not no_write_vis:
        master_key = 'vis_06_hr'
        if need['vis']:
            need_keys.append('vis_06_hr')
        if need['ir'] or need['irdiff'] or need['dirtyir']:
            need_keys.append('ir_105_hr')
        if need['irdiff']:
            need_keys += ['wv_63', 'ir_105']
        if need['dirtyir']:
            need_keys += ['ir_123', 'ir_105']
        if need['cirrus']:
            need_keys.append('nir_13')
        if need['snowice']:
            need_keys.append('nir_16')
    else:
        master_key = 'ir_105'
        if need['ir'] or need['irdiff'] or need['dirtyir']:
            need_keys.append('ir_105')
        if need['irdiff']:
            need_keys.append('wv_63')
        if need['dirtyir']:
            need_keys.append('ir_123')
        if need['cirrus']:
            need_keys.append('nir_13')
        if need['snowice']:
            need_keys.append('nir_16')
    need_keys = sorted(set(need_keys + [master_key]))

    # The master product always needs loading; add the FDHSI chunks when any
    # FDHSI-only channel is requested from an HRFI run.
    want_products = set(_CH[k][3] for k in need_keys)
    scene_files   = list(hr_files)
    if 'FDHSI' in want_products and fres != 'FDHSI':
        nat_all = sorted(glob.glob(os.path.join(
            fdir, '*MTI%s*FDHSI-%s-*-BODY-*_%s_*.nc' % (satellite[-1], sector, fnum))))
        nat = [f for f in nat_all if _chunk_of(f) in chunk_set]
        if len(nat) == 0:
            raise RuntimeError(
                'FDHSI native-resolution chunks are required for the requested '
                'channels but none were found in %s for repeat cycle %s.' % (fdir, fnum))
        if len(nat) != len(hr_files) and verbose:
            print('   WARNING: %d HRFI chunks but %d FDHSI chunks in sector %s. '
                  'Satpy pads missing segments, so the affected rows will be NaN.'
                  % (len(hr_files), len(nat), domain_sector))
        scene_files += nat
    if 'HRFI' in want_products and fres != 'HRFI':
        raise RuntimeError('HRFI channels requested but infile is a %s TRAIL file.' % fres)

    master_name, master_res, _g, _p, _k, _l = _CH[master_key]

    # align: the window must divide exactly at every COARSER resolution we slice.
    # 500 m master + 2 km channels -> 4. 2 km master -> 1 (finer channels always divide).
    align = 1
    for k in need_keys:
        r = _CH[k][1]
        if r > master_res:
            align = max(align, int(round(r / float(master_res))))

    mw = int(mod_window) if (do_subset or mod_full_disk) else 1

    # ---------------- geometry ----------------------------------------------------
    rows, cols, sub_area, lon_s, lat_s, fd_shape = _get_geometry(
        scene_files, master_key, sat, domain_sector, xy_bounds, do_subset,
        mw, align, reader_kwargs, cache=proj_cache, verbose=verbose, profile=profile)

    master_shape = (rows[1] - rows[0], cols[1] - cols[0])
    if lon_s.shape != master_shape:
        raise RuntimeError('lat/lon shape %s != window shape %s'
                           % (lon_s.shape, master_shape))

    if mode == 'append':
        _validate_append_window(out_nc, rows, cols, master_shape, ny_f, nx_f,
                                file_inds, do_subset, strict=strict_append)

    # ---------------- load + slice channel data -----------------------------------
    t_load = time.time()
    scn = Scene(filenames=scene_files, reader='fci_l1c_nc',
                reader_kwargs=(reader_kwargs or None))
    scn.load([DataQuery(name=_CH[k][0], resolution=_CH[k][1]) for k in need_keys])

    def _grab(key):
        """Full-disk calibrated array for one channel key, sliced to the master grid.

        Satpy gives BT in kelvin (verified bit-identical to mtg_get_ir_bt_from_rad)
        and reflectance in percent WITH the sun-earth distance correction already
        applied (verified: satpy/100 == mtg_get_ref_from_rad to float32 epsilon)."""
        name, res_m, _grp, _prod, kind, label = _CH[key]
        q   = DataQuery(name=name, resolution=res_m)
        _check_full_disk(scn[q].area, res_m)
        arr = np.asarray(scn[q].values, dtype=np.float32)
        if kind == 'ref':
            arr = arr * np.float32(_REF_SCALE)
        return _slice_and_match(arr, res_m, master_res, rows, cols,
                                master_shape, label=label)

    # BTDs are differenced at NATIVE 2 km and only then resampled
    bt_native_2km = None
    if need['irdiff'] or need['dirtyir']:
        name, res_m, _g2, _p2, _k2, _l2 = _CH['ir_105']
        q = DataQuery(name=name, resolution=res_m)
        _check_full_disk(scn[q].area, res_m)
        bt_native_2km = np.asarray(scn[q].values, dtype=np.float32)
    
    need_bt_for_mask = need['irdiff'] or need['dirtyir']
    bt      = (_grab('ir_105_hr' if not no_write_vis else 'ir_105') if (need['ir'] or need_bt_for_mask) else [])
    vis_img = _grab('vis_06_hr') if need['vis'] else []

    bt2 = bt3 = cirrus_img = snowice_img = []
    if need['irdiff']:
        q = DataQuery(name='wv_63', resolution=2000)
        d = np.asarray(scn[q].values, dtype=np.float32) - bt_native_2km
        bt2 = _slice_and_match(d, 2000, master_res, rows, cols, master_shape,
                               label='6.3-10.5 BTD')
        d = None
    if need['dirtyir']:
        q = DataQuery(name='ir_123', resolution=2000)
        d = np.asarray(scn[q].values, dtype=np.float32) - bt_native_2km
        bt3 = _slice_and_match(d, 2000, master_res, rows, cols, master_shape,
                               label='12.3-10.5 BTD')
        d = None
    bt_native_2km = None
    if need['cirrus']:
        cirrus_img = _grab('nir_13')
    if need['snowice']:
        snowice_img = _grab('nir_16')

    scn = None
    gc.collect()
    if profile:
        print('   [profile] satpy load + slice = %.2f sec' % (time.time() - t_load))

    if verbose and len(bt) > 0:
        frac = float((~np.isfinite(bt)).sum()) / bt.size
        if frac > 0.98:
            print('   WARNING: %.1f%% of the IR window is NaN. The chunk range for '
                  'sector %s probably does not cover xy_bounds %s.'
                  % (100 * frac, domain_sector, xy_bounds))

    # ---------------- time --------------------------------------------------------
    with xr.open_dataset(files[0], decode_times=False) as dd:
        date = datetime.datetime.strptime(dd.attrs['time_coverage_start'], "%Y%m%d%H%M%S")
        t_units = dd['time'].attrs.get('units', 'seconds since 2000-01-01 00:00:00.0')
        t_long  = dd['time'].attrs.get('long_name',
                                       'UTC time at which the geometric metadata are calculated.')
        t_std   = dd['time'].attrs.get('standard_name', 'time')
    date = date.replace(tzinfo=datetime.timezone.utc)

    # ---------------- projection attributes ---------------------------------------
    with xr.open_dataset(files[0], group='data') as dgrp:
        pa = dict(dgrp['mtg_geos_projection'].attrs)

    # ---------------- solar zenith + reflectance normalisation --------------------
    zen = coszen = None
    if need['zen'] or need['vis'] or need['cirrus'] or need['snowice']:
        zen    = _solar_zenith(date, lon_s, lat_s, downsample=sza_downsample,
                               profile=profile)
        coszen = np.cos(zen).astype(np.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        if need['vis']:
            vis_img = vis_img / coszen
            vis_img = np.clip(vis_img, 0, 2)
        if need['cirrus'] and len(cirrus_img) > 0:
            cirrus_img = cirrus_img / coszen
        if need['snowice'] and len(snowice_img) > 0:
            snowice_img = snowice_img / coszen
    coszen = None

    # ---------------- bad-BT masking ----------------------------------------------
    if len(bt) > 0:
        bt = np.asarray(bt, dtype=np.float32)
        rm = ((bt < 163.0) | (~np.isfinite(bt)) | (bt > 500.0))
        bt[rm] = np.nan
    else:
        rm = None
    if len(bt2) > 0 and rm is not None:
        bt2 = np.asarray(bt2, dtype=np.float32); bt2[rm] = -500.0
    if len(bt3) > 0 and rm is not None:
        bt3 = np.asarray(bt3, dtype=np.float32); bt3[rm] = 500.0
    rm = None

    assert (len(bt) == 0) or bt.shape == master_shape
    if do_subset and mw > 1:
        assert (master_shape[0] % mw == 0) and (master_shape[1] % mw == 0), master_shape

    # mmap-backed lat/lon may be read-only, so copy before writing to netCDF.
    lon_clean = np.ascontiguousarray(lon_s, dtype=np.float32)
    lat_clean = np.ascontiguousarray(lat_s, dtype=np.float32)

    # ================================ write ======================================
    t_write = time.time()
    Scaler  = DataScaler(nbytes=4, signed=True)
    xyres   = 0.5 if not no_write_vis else 2.0
    pat     = (' resampled onto HRFI data grid' if not no_write_vis
               else ' resampled onto FDHSI data grid')

    if verbose:
        print('Writing combined VIS/IR output netCDF ' + out_nc)

    f = None
    try:
        f = netCDF4.Dataset(out_nc, 'a' if mode == 'append' else 'w', format='NETCDF4')
        keys1 = list(f.variables.keys())

        if mode == 'create':
            f.createDimension('Y',    lon_clean.shape[0])
            f.createDimension('X',    lon_clean.shape[1])
            f.createDimension('time', 1)

            v = f.createVariable('longitude', 'f4', ('Y', 'X',), zlib=True,
                                 complevel=1, least_significant_digit=3)
            v.long_name, v.standard_name, v.units = \
                'longitude -180 to 180 degrees east', 'longitude', 'degrees_east'
            v[:, :] = lon_clean

            v = f.createVariable('latitude', 'f4', ('Y', 'X',), zlib=True,
                                 complevel=1, least_significant_digit=3)
            v.long_name, v.standard_name, v.units = \
                'latitude -90 to 90 degrees north', 'latitude', 'degrees_north'
            v[:, :] = lat_clean

            vt = f.createVariable('time', np.float64, ('time',))
            vt.long_name, vt.standard_name, vt.units = t_long, t_std, t_units
            vt[:] = netCDF4.date2num(date.replace(tzinfo=None), t_units)

            ip = f.createVariable('imager_projection', np.int32, zlib=True)
            ip.long_name                      = pa['long_name']
            ip.satellite_name                 = sat0
            ip.grid_mapping_name              = pa['grid_mapping_name']
            ip.perspective_point_height       = pa['perspective_point_height']
            ip.semi_major_axis                = pa['semi_major_axis']
            ip.semi_minor_axis                = pa['semi_minor_axis']
            ip.inverse_flattening             = pa['inverse_flattening']
            ip.latitude_of_projection_origin  = pa['latitude_of_projection_origin']
            ip.longitude_of_projection_origin = pa['longitude_of_projection_origin']
            ip.sweep_angle_axis               = pa['sweep_angle_axis']
            bl, br, bb, bt_ = _bounds_from_area(sub_area, mode=bounds_from)
            ip.bounds       = '%s,%s,%s,%s' % (bl, br, bb, bt_)
            ip.bounds_units = 'm'

            f.proj4_string = (
                '+proj=geos +lon_0=%s +h=%s +sweep=%s +a=%s +b=%s +rf=%s +ellps=GRS80'
                % (pa['longitude_of_projection_origin'],
                   pa['perspective_point_height'], pa['sweep_angle_axis'],
                   pa['semi_major_axis'], pa['semi_minor_axis'],
                   pa['inverse_flattening']))
            f.Conventions = 'CF-1.8'
            f.description = (
                "This file combines unscaled IR data and Visible data but no GLM data "
                "into one NetCDF file. The VIS data is normalized by the solar zenith "
                "angle. Channels are calibrated by Satpy (fci_l1c_nc) and resampled "
                "onto the master grid with cv2.resize INTER_NEAREST. Brightness "
                "temperature differences are computed at native 2 km resolution before "
                "resampling. x_inds show 0th dimension min and max indices of "
                "subsetting region. y_inds show 1st dimension.")
            f.geospatial_lat_min = str(np.nanmin(lat_clean))
            f.geospatial_lat_max = str(np.nanmax(lat_clean))
            f.geospatial_lon_min = str(np.nanmin(lon_clean))
            f.geospatial_lon_max = str(np.nanmax(lon_clean))
            f.x_inds = rows if do_subset else []       # dim 0 (Y) -- old convention
            f.y_inds = cols if do_subset else []       # dim 1 (X)
            f.spatial_resolution = str(xyres) + 'km at nadir'

        def _write(vname, data, long_name, std_name, units, lsd=None):
            if vname in keys1 or len(np.shape(data)) != 2:
                return
            kw = dict(zlib=True, complevel=1, fill_value=Scaler._FillValue)
            if lsd is not None:
                kw['least_significant_digit'] = lsd
            var = f.createVariable(vname, np.int32, ('time', 'Y', 'X',), **kw)
            var.set_auto_maskandscale(False)
            var.long_name     = long_name
            var.standard_name = std_name
            var.units         = units
            var.coordinates   = 'longitude latitude time'
            d, sc, off = _safe_scale(Scaler, data, vname, verbose=verbose)
            var[0, :, :]     = d
            var.add_offset   = off
            var.scale_factor = sc

        if need['ir']:
            _write('ir_brightness_temperature', bt,
                   'Infrared Brightness Temperature Image' + pat,
                   'IR_brightness_temperature', 'kelvin')
        bt = None

        if need['vis']:
            _write('visible_reflectance', vis_img,
                   'Visible Reflectance Normalized by Solar Zenith Angle',
                   'Visible_Reflectance',
                   'reflectance_normalized_by_solar_zenith_angle')
        vis_img = None

        if need['zen'] and zen is not None:
            _write('solar_zenith_angle', np.degrees(zen).astype(np.float32),
                   'Solar Zenith Angle', 'solar_zenith_angle', 'degrees', lsd=2)
        zen = None

        if need['irdiff']:
            _write('ir_brightness_temperature_diff', bt2,
                   '6.3 - 10.5 micron Infrared Brightness Temperature Image' + pat,
                   'IR_brightness_temperature_difference', 'kelvin', lsd=4)
        bt2 = None

        if need['dirtyir']:
            _write('dirtyir_brightness_temperature_diff', bt3,
                   '12.3 - 10.5 micron Dirty Infrared Brightness Temperature '
                   'Difference Image' + pat,
                   'Dirty_IR_brightness_temperature_difference', 'kelvin', lsd=4)
        bt3 = None

        if need['cirrus']:
            _write('cirrus_reflectance', cirrus_img,
                   '1.3 micron Near-Infrared Reflectance Image' + pat,
                   'Cirrus_Band_Reflectance',
                   'reflectance_normalized_by_solar_zenith_angle', lsd=4)
        cirrus_img = None

        if need['snowice']:
            _write('snowice_reflectance', snowice_img,
                   '1.6 micron Near-Infrared Reflectance Image' + pat,
                   'Snow_Ice_Band_Reflectance',
                   'reflectance_normalized_by_solar_zenith_angle', lsd=4)
        snowice_img = None
        gc.collect()

        shape_arr = lon_clean.shape[0]
        if profile:
            print('   [profile] variable scale + zlib write = %.2f sec'
                  % (time.time() - t_write))
    finally:
        if f is not None:
            try:
                f.close()
            except Exception:
                pass

    if verbose:
        print('Time to write data combined netCDF file = %.2f sec' % (time.time() - t00))
    return(out_nc, shape_arr)


# ================================================================================
# Calibration
# ================================================================================
def mtg_get_ir_bt_from_rad(_ir_dataset, radiance):
    wavenumber = _ir_dataset.variables['radiance_to_bt_conversion_coefficient_wavenumber'].values.astype(np.float32)
    a          = _ir_dataset.variables['radiance_to_bt_conversion_coefficient_a'].values.astype(np.float32)
    b          = _ir_dataset.variables['radiance_to_bt_conversion_coefficient_b'].values.astype(np.float32)
    c1         = _ir_dataset.variables['radiance_to_bt_conversion_constant_c1'].values.astype(np.float32)
    c2         = _ir_dataset.variables['radiance_to_bt_conversion_constant_c2'].values.astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        nom   = wavenumber * c2
        denom = a * np.log(1 + (c1 * wavenumber ** np.float32(3.)) / radiance)
        bt    = (nom / denom) - (b / a)
    return(bt)


def mtg_get_ref_from_rad(_vis_dataset, sun):
    radiance           = np.asarray(_vis_dataset.variables['effective_radiance']).astype(np.float32)
    solar_irradiance   = np.asarray(_vis_dataset.variables['channel_effective_solar_irradiance']).astype(np.float32)
    earth_sun_distance = np.asarray(sun.variables['earth_sun_distance'])
    sun_earth_distance = np.nanmean(earth_sun_distance) / _AU_KM
    ref_img            = radiance * np.float32(np.pi) * np.float32(sun_earth_distance) ** np.float32(2) / solar_irradiance
    return(ref_img)


def get_lat_lon_from_mtg(dataset, x, y, extract_proj_coordinates=False, verbose=True):
    lat_rad_1d  = np.asarray(y)
    lon_rad_1d  = np.asarray(x)
    x1          = (lon_rad_1d * dataset.variables['mtg_geos_projection'].attrs['perspective_point_height']).astype('float64')
    y1          = (lat_rad_1d * dataset.variables['mtg_geos_projection'].attrs['perspective_point_height']).astype('float64')
    proj_extent = (np.min(x1), np.max(x1), np.min(y1), np.max(y1))
    proj_img    = dataset.variables['mtg_geos_projection']
    lon_origin  = proj_img.attrs['longitude_of_projection_origin']
    H           = proj_img.attrs['perspective_point_height'] + proj_img.attrs['semi_major_axis']
    r_eq        = proj_img.attrs['semi_major_axis']
    r_pol       = proj_img.attrs['semi_minor_axis']
    lon_rad     = lon_rad_1d
    lat_rad     = lat_rad_1d 
    sin_lon_rad = np.sin(lon_rad)
    cos_lon_rad = np.cos(lon_rad)
    cos_lat_rad = np.cos(lat_rad)
    sin_lat_rad = np.sin(lat_rad)
    r_eq_sq     = r_eq ** 2
    r_pol_sq    = r_pol ** 2
    sin_lat_sq  = np.square(sin_lat_rad)
    cos_lat_sq  = np.square(cos_lat_rad)
    a_var       = (np.square(sin_lon_rad) + np.square(cos_lon_rad) * (cos_lat_sq + (r_eq_sq / r_pol_sq) * sin_lat_sq))
    b_var       = -2.0 * H * cos_lon_rad * cos_lat_rad
    c_var       = np.square(H) - r_eq_sq
    r_s         = (-1.0*b_var - np.sqrt((np.square(b_var))-(4.0*a_var*c_var)))/(2.0*a_var)
    s_x         = r_s * cos_lon_rad * cos_lat_rad
    s_y         = -r_s * sin_lon_rad
    s_z         = r_s * cos_lon_rad * sin_lat_rad
    lat_arr     = np.degrees(np.arctan((r_eq_sq * s_z) / (r_pol_sq * np.sqrt(np.square(H - s_x) + np.square(s_y)))))
    lon_arr     = lon_origin - np.degrees(np.arctan(s_y / (H - s_x)))
    if extract_proj_coordinates:
        return(lon_arr, lat_arr, proj_img, proj_extent, x1, y1)    
    else:
        return(lon_arr, lat_arr, proj_img, proj_extent)


# def get_lat_lon_from_mtg2(dataset, x, y, extract_proj_coordinates = False, verbose = True):
#     lat_rad_1d  = np.asarray(y)
#     lon_rad_1d  = np.asarray(x)
#     proj_info   = dataset.variables['mtg_geos_projection']
#     x1          = (lon_rad_1d * dataset.variables['mtg_geos_projection'].attrs['perspective_point_height']).astype('float64')
#     y1          = (lat_rad_1d * dataset.variables['mtg_geos_projection'].attrs['perspective_point_height']).astype('float64')
#     proj_extent = (np.min(x1), np.max(x1), np.min(y1), np.max(y1))
#     lat_rad_1d  = y1
#     lon_rad_1d  = x1
#     try:
#         globe = ccrs.Globe(semimajor_axis=proj_info.attrs['semi_major_axis'],
#                            semiminor_axis=proj_info.attrs['semi_minor_axis'],
#                            inverse_flattening=proj_info.attrs['inverse_flattening'])
#         geos  = ccrs.Geostationary(central_longitude=proj_info.attrs['longitude_of_projection_origin'], 
#                                    satellite_height=proj_info.attrs['perspective_point_height'],
#                                    sweep_axis=proj_info.attrs['sweep_angle_axis'],
#                                    globe=globe)
#     except:
#         globe = ccrs.Globe(semimajor_axis=proj_info.attrs['semi_major_axis'][0],
#                            semiminor_axis=proj_info.attrs['semi_minor_axis'][0],
#                            inverse_flattening=proj_info.attrs['inverse_flattening'][0])
#         geos  = ccrs.Geostationary(central_longitude=proj_info.attrs['longitude_of_projection_origin'][0], 
#                                    satellite_height=proj_info.attrs['perspective_point_height'][0],
#                                    sweep_axis=proj_info.attrs['sweep_angle_axis'],
#                                    globe=globe)   
#     a           = ccrs.PlateCarree().transform_points(geos, lon_rad_1d, lat_rad_1d)
#     lons, lats, _ = a[:,:,0], a[:,:,1], a[:,:,2]
#     lats[np.isinf(lats)] = np.nanmin(lats)
#     lons[np.isinf(lons)] = np.nanmin(lons)
#     print('Longitude bounds = ' + str(np.nanmin(lons)) + ', ' + str(np.nanmax(lons)))
#     print('Latitude bounds = ' + str(np.nanmin(lats)) + ', ' + str(np.nanmax(lats)))
#     if extract_proj_coordinates:
#         return(lons, lats, proj_info, proj_extent, x1, y1)    
#     else:
#         return(lons, lats, proj_info, proj_extent)

def upscale_img_to_fit(_small_img, _large_img):
    return(cv2.resize(_small_img, (_large_img.shape[1], _large_img.shape[0]), interpolation=cv2.INTER_NEAREST))

if __name__ == '__main__': sys.exit()