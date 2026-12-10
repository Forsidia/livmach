"""
Build the thorax baseline phantom from the official XCIST voxelized phantom
"Adult_Male_50percentile_Chest_Phantom_1700x1050x900" (XCAT-derived, 0.25 mm
isotropic, binary int8 maps for 12 NCAT materials; github.com/xcist/phantoms-voxelized).

Steps
  1. crop to a z-range (mm, in the source phantom's own centred coordinates)
  2. block-average by an integer factor (0.25 mm -> 0.5 mm by default), turning
     the binary label maps into partial-volume fractions
  3. write a new XCIST phantom (json + float32 maps) via VoxelPhantom.save_xcist

Orientation of the source phantom (organ centres from the XCIST map offsets, read
with the corrected y convention -- see ctsim/phantom.py and devlog/2026-12-06.md):
  heart centre x=+20.8 mm, liver centre x=-31.4 mm  -> +x (column) = patient Left
  heart centre y=-25.5 mm, spine centre y=+59.9 mm  -> +y (row)    = Posterior
  liver/heart at low slice index                     -> +z (slice)  = Superior
i.e. the source is already LPS and is used as-is.  (Before 2026-12-06 the offsets
were misread, which mirrored map centres; a y-flip then put the centres back but
left every organ mirrored A-P inside its bounding box, with overlaps and holes.)
"""
import json
import os

import numpy as np

from .phantom import VoxelPhantom, xcist_start_from_offset


def build_thorax_baseline(src_json, out_dir, basename, z_range_mm, factor=2, log=print):
    with open(src_json) as f:
        vp = json.load(f)
    src_dir = os.path.dirname(os.path.abspath(src_json))
    n = vp["n_materials"]
    # all maps share the same voxel size and the same global grid in this phantom
    d = float(vp["x_size"][0])
    assert all(float(vp[k][i]) == d for k in ("x_size", "y_size", "z_size") for i in range(n)), \
        "expected isotropic identical voxel sizes"
    # global grid: maps' x_offset are relative to the isocentre; reconstruct the global size
    # from the json name convention NXxNYxNZ (1700x1050x900) - verify with offsets.
    NX, NY, NZ = 1700, 1050, 900
    for i in range(n):
        assert float(vp["z_offset"][i]) == (NZ + 1) / 2 and vp["slices"][i] == NZ

    f_ = int(factor)
    zc_src = (np.arange(NZ) - (NZ - 1) / 2) * d
    k0 = int(np.searchsorted(zc_src, z_range_mm[0]))
    k1 = int(np.searchsorted(zc_src, z_range_mm[1]))
    k0 = (k0 // f_) * f_
    k1 = k0 + ((k1 - k0) // f_) * f_
    nz_out = (k1 - k0) // f_
    z_center_src = (zc_src[k0] + zc_src[k1 - 1]) / 2
    shape = (nz_out, NY // f_, NX // f_)
    log(f"[thorax] source slices {k0}:{k1} (z {zc_src[k0]:.2f}..{zc_src[k1-1]:.2f} mm), "
        f"output grid {shape} @ {d*f_} mm")

    ph = VoxelPhantom(shape, (d * f_,) * 3,
                      description="Upper-thorax baseline derived from XCIST Adult_Male_50percentile_Chest_Phantom "
                                  "(XCAT-derived, github.com/xcist/phantoms-voxelized)")
    ph.provenance = {"source_json": os.path.relpath(src_json), "source_voxel_mm": d,
                     "downsample_factor": f_, "source_slice_range": [k0, k1],
                     "z_center_in_source_mm": float(z_center_src)}

    for i in range(n):
        mat = vp["mat_name"][i]
        c, r, s = vp["cols"][i], vp["rows"][i], vp["slices"][i]
        x0 = xcist_start_from_offset(vp["x_offset"][i], c, NX, "x")
        y0 = xcist_start_from_offset(vp["y_offset"][i], r, NY, "y")
        a = np.memmap(os.path.join(src_dir, vp["volumefractionmap_filename"][i]),
                      dtype=np.int8, mode="r").reshape(s, r, c)
        ax0, ay0 = (x0 // f_) * f_, (y0 // f_) * f_
        ax1, ay1 = -(-(x0 + c) // f_) * f_, -(-(y0 + r) // f_) * f_
        out = np.zeros((nz_out, (ay1 - ay0) // f_, (ax1 - ax0) // f_), np.float32)
        chunk = 32 * f_
        for kk in range(k0, k1, chunk):
            ke = min(kk + chunk, k1)
            slab = np.zeros((ke - kk, ay1 - ay0, ax1 - ax0), np.float32)
            slab[:, y0 - ay0:y0 - ay0 + r, x0 - ax0:x0 - ax0 + c] = a[kk:ke]
            blk = slab.reshape((ke - kk) // f_, f_, slab.shape[1] // f_, f_,
                               slab.shape[2] // f_, f_).mean(axis=(1, 3, 5))
            out[(kk - k0) // f_:(ke - k0) // f_] = blk
        m = ph.add_map(mat, out, start=(0, ay0 // f_, ax0 // f_), crop=True)
        if m is not None:
            log(f"[thorax]   {mat:18s} bbox start {m.start} shape {m.data.shape} "
                f"sum-fraction {float(m.data.sum())*(d*f_)**3/1000:.1f} cm^3")
        del a
    path = ph.save_xcist(out_dir, basename)
    log(f"[thorax] baseline written: {path}")
    return path
