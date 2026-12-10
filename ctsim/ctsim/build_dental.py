"""
Build the dental / maxillofacial baseline phantom from an anatomical CT/CBCT
volume by converting intensities to XCIST material volume-fraction maps.

Method (same principle as XCIST's official DICOM_to_voxelized_phantom.py in
github.com/xcist/phantoms-voxelized, re-implemented with fixes):
  1. read volume, express it in LPS [z,y,x]
  2. intensity -> HU (two-point linear calibration: air peak -> -1000 HU,
     soft-tissue peak -> +40 HU; required for CBCT whose grey values are not HU)
  3. light denoising (median 3^3 + Gaussian) so source noise is not re-simulated
     as anatomy (XCIST adds its own quantum + electronic noise later)
  4. remove external objects (keep the largest connected body component)
  5. optional metal removal (orthodontic brackets etc.) -> replaced by soft tissue
  6. HU -> linear attenuation at an assumed effective energy E_eff:
        mu = mu_water(E_eff) * (1 + HU/1000)
  7. HU bands -> XCIST materials; within its band each voxel gets
        volume_fraction = mu / mu_material(E_eff)
     i.e. a relative density, which XCIST multiplies by the material's
     energy-dependent attenuation during the polychromatic simulation.

Differences vs. the official script: slices are ordered by geometry rather
than by filename digits, slice spacing (not SliceThickness) is used, the
external table / chin-rest is removed, and metal is handled explicitly.

The output is an *approximate* anatomical phantom: its anatomical detail is
limited by the source scan's resolution and noise; tissue composition is
inferred from intensity only.
"""
import gzip
import struct

import numpy as np
from scipy import ndimage

from .phantom import VoxelPhantom

# Default HU bands (lower bound, material) - upper bound is the next band's lower bound.
DEFAULT_BANDS = [
    (-950.0, "ICRU_adipose_adult2"),                 # fat, and partial-volume air/tissue
    (-30.0, "ICRU_muscle_adult"),                    # soft tissue (muscle, tongue, mucosa, brain)
    (250.0, "ICRU_skeleton_cortical_bone_adult"),    # bone (cancellous bone = lower relative density)
    (1500.0, "tooth_dentin"),                        # ctsim custom material (phantom/materials)
    (2100.0, "tooth_enamel"),                        # ctsim custom material (phantom/materials)
]


def read_gipl(path):
    """Minimal GIPL reader (256-byte big-endian header).  Returns array [z,y,x] and spacing (dz,dy,dx).
    Orientation: ITK reads GIPL with identity direction, i.e. +x=L, +y=P, +z=S (LPS)."""
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rb") as f:
        b = f.read()
    if struct.unpack(">I", b[252:256])[0] not in (0xEFFFE9B0, 0x2AE389B8):
        raise ValueError("not a GIPL file: " + path)
    nx, ny, nz, _ = struct.unpack(">4H", b[0:8])
    itype = struct.unpack(">H", b[8:10])[0]
    dx, dy, dz, _ = struct.unpack(">4f", b[10:26])
    dt = {8: ">u1", 7: ">i1", 15: ">i2", 16: ">u2", 31: ">u4", 32: ">i4", 64: ">f4", 65: ">f8"}[itype]
    n = nx * ny * nz
    a = np.frombuffer(b[256:256 + n * np.dtype(dt).itemsize], dtype=dt).reshape(nz, ny, nx)
    return a.astype(np.float32), (float(dz), float(dy), float(dx))


def read_dicom_series(folder):
    """Read an axial CT DICOM series into LPS [z,y,x] HU (sorted by ImagePositionPatient)."""
    import glob, os
    import pydicom
    ds = [pydicom.dcmread(f) for f in glob.glob(os.path.join(folder, "*"))
          if os.path.isfile(f)]
    ds = [d for d in ds if "ImagePositionPatient" in d]
    iop = np.array(ds[0].ImageOrientationPatient, float)
    if not np.allclose(iop, [1, 0, 0, 0, 1, 0], atol=1e-3):
        raise ValueError(f"only axial IOP [1,0,0,0,1,0] supported, got {iop}")
    ds.sort(key=lambda d: float(d.ImagePositionPatient[2]))
    z = np.array([float(d.ImagePositionPatient[2]) for d in ds])
    dz = np.diff(z)
    if not np.allclose(dz, dz[0], atol=1e-3):
        raise ValueError("non-uniform slice spacing (gaps?) - refusing to build a phantom from it")
    v = np.stack([d.pixel_array * float(d.RescaleSlope) + float(d.RescaleIntercept) for d in ds])
    px = [float(s) for s in ds[0].PixelSpacing]      # row spacing (y), column spacing (x)
    return v.astype(np.float32), (float(dz[0]), px[0], px[1])


def histogram_peaks(vol, lo=1.0, hi=None, bins=400):
    v = vol[vol > lo] if hi is None else vol[(vol > lo) & (vol < hi)]
    h, e = np.histogram(v, bins=bins)
    hs = ndimage.gaussian_filter1d(h.astype(float), 2)
    pk = [i for i in range(1, bins - 1) if hs[i] > hs[i - 1] and hs[i] >= hs[i + 1] and hs[i] > 0.01 * hs.max()]
    return [(0.5 * (e[i] + e[i + 1]), hs[i]) for i in pk]


def build_dental_baseline(src_path, out_dir, basename, src_kind="gipl", grey_air=None, grey_soft=None,
                          hu_soft=40.0, e_eff_kev=60.0, metal_hu=3000.0, remove_metal=True, metal_dilate_vox=3,
                          bands=DEFAULT_BANDS, crop_margin_mm=5.0, search_paths=(), log=print):
    from .xray import mu_per_mm

    if src_kind == "gipl":
        g, spacing = read_gipl(src_path)
        # --- intensity calibration from histogram peaks (air inside FOV, soft tissue)
        if grey_air is None or grey_soft is None:
            pk = histogram_peaks(g, lo=1.0, hi=np.percentile(g, 99.9))
            pk_sorted = sorted(pk, key=lambda p: p[0])
            auto_air = pk_sorted[0][0]
            auto_soft = max(pk, key=lambda p: p[1] if p[0] > auto_air + 100 else -1)[0]
            grey_air = auto_air if grey_air is None else grey_air
            grey_soft = auto_soft if grey_soft is None else grey_soft
        scale = (hu_soft + 1000.0) / (grey_soft - grey_air)
        hu = (g - grey_air) * scale - 1000.0
        hu[g <= 0] = -1000.0                       # outside the CBCT reconstruction cylinder
        calib = {"grey_air": float(grey_air), "grey_soft": float(grey_soft), "hu_soft": hu_soft,
                 "HU_per_grey": float(scale)}
        log(f"[dental] grey->HU: air peak {grey_air:.0f} -> -1000 HU, soft-tissue peak {grey_soft:.0f} "
            f"-> {hu_soft:.0f} HU ({scale:.3f} HU/grey)")
    elif src_kind == "dicom":
        hu, spacing = read_dicom_series(src_path)
        calib = {"source_is_HU": True}
    else:
        raise ValueError(src_kind)
    log(f"[dental] source volume {hu.shape} [z,y,x], spacing {spacing} mm")

    # --- denoise
    hu = ndimage.median_filter(hu, size=3)
    hu = ndimage.gaussian_filter(hu, 0.5)

    # --- metal
    metal = hu > metal_hu
    n_metal = int(metal.sum())
    if remove_metal and n_metal:
        metal_d = ndimage.binary_dilation(metal, iterations=int(metal_dilate_vox))
        hu[metal_d] = hu_soft
        log(f"[dental] removed {n_metal} metal voxels (> {metal_hu} HU, e.g. orthodontic brackets); "
            f"{int(metal_d.sum())} voxels after {metal_dilate_vox}-voxel dilation (blooming) set to soft tissue")

    # --- keep the largest connected body component (drops chin rest / positioning aids / table)
    body = ndimage.binary_closing(hu > -400, iterations=2)
    lab, n = ndimage.label(body)
    if n > 1:
        sizes = ndimage.sum(body, lab, range(1, n + 1))
        body = lab == (int(np.argmax(sizes)) + 1)
    body = ndimage.binary_fill_holes(body)
    body = ndimage.binary_dilation(body, iterations=2)
    hu[~body] = -1000.0

    # --- crop to body + margin, keep even sizes
    nzs = np.nonzero(body)
    lo = [max(0, int(a.min() - crop_margin_mm / s)) for a, s in zip(nzs, spacing)]
    hi = [min(sh, int(a.max() + 1 + crop_margin_mm / s)) for a, sh, s in zip(nzs, hu.shape, spacing)]
    hi = [l + ((h - l) // 2) * 2 for l, h in zip(lo, hi)]
    hu = hu[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    log(f"[dental] cropped to {hu.shape} (source index ranges z{lo[0]}:{hi[0]} y{lo[1]}:{hi[1]} x{lo[2]}:{hi[2]})")

    # --- HU -> mu -> material fractions
    E = np.array([float(e_eff_kev)])
    mu_w = float(mu_per_mm("water", search_paths, E=E)[0])
    mu = mu_w * (1.0 + hu / 1000.0)
    mu[mu < 0] = 0
    ph = VoxelPhantom(hu.shape, spacing,
                      description="Maxillofacial baseline derived from a CBCT/CT volume by HU->material conversion")
    edges = [b[0] for b in bands] + [np.inf]
    for (lo_hu, mat), hi_hu in zip(bands, edges[1:]):
        mu_m = float(mu_per_mm(mat, search_paths, E=E)[0])
        sel = (hu >= lo_hu) & (hu < hi_hu)
        frac = np.where(sel, mu / mu_m, 0.0).astype(np.float32)
        m = ph.add_map(mat, frac, crop=True)
        if m is not None:
            log(f"[dental]   {mat:36s} HU [{lo_hu:7.0f},{hi_hu:7.0f})  voxels {int(sel.sum()):9d}  "
                f"mean rel. density {float(frac[sel].mean()):.3f}")
    ph.provenance = {"source": str(src_path), "source_kind": src_kind, "intensity_calibration": calib,
                     "E_eff_keV": e_eff_kev, "mu_water_Eeff_per_mm": mu_w,
                     "bands_HU": [[b[0], b[1]] for b in bands], "metal_threshold_HU": metal_hu,
                     "metal_removed": bool(remove_metal), "metal_voxels": n_metal,
                     "source_crop_zyx": [lo, hi], "source_spacing_zyx_mm": list(spacing)}
    path = ph.save_xcist(out_dir, basename)
    np.save(path.replace(".json", "_source_HU.npy"), hu.astype(np.float32))
    log(f"[dental] baseline written: {path}")
    return path
