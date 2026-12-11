"""Procedural anatomical detail for CT phantoms (used by the export, not by the viewer).

The Z-Anatomy organs are solid shells, so a voxelised body is a set of uniform blobs in "muscle": bowel is
solid tissue with no gas, kidneys have no cortex or sinus, bone is uniform, and the abdominal cavity is
muscle instead of fat. That looks nothing like a real CT. This module adds the structures that give an
abdominal / pelvic CT its look, from simple rules on depth below an organ's surface and smooth noise:

  body       skin, subcutaneous fat (thicker over the abdomen), a muscular wall, and in the abdominal and
             pelvic cavity: fat around the organs, muscle next to the spine and pelvis (psoas, paraspinal,
             iliacus, gluteal muscles); fat directly in front of the vertebral bodies (aorta / IVC lie there)
  bowel      wall (soft tissue, takes the organ's contrast) around the lumen. Small bowel: fluid with a few
             gas bubbles. Colon: stool mottled with gas, and gas on the non-dependent (anterior, patient
             supine) side of some segments
  stomach    wall, fluid, and an anterior gas cap (air-fluid level)
  bladder, gallbladder   wall around fluid
  kidneys    cortex, medulla in lobulated pyramids, renal sinus fat and the collecting system (fluid)
  hollow     colon, bladder and oesophagus meshes are open shells (the wall): their lumen is filled slice by
             slice (holes up to MAX_LUMEN_MM2) and gets contents
  bone       cortical shell around cancellous bone: spongiosa with marrow spaces

Noise is seeded by organ name, so an export is reproducible. Everything works on the sub-grid of one organ
(the caller's supersampled grid), depth from raster.edt.
"""
import zlib

import numpy as np
from scipy import ndimage

from . import raster, tissues

T = tissues.LABEL

# body layers (mm)
SKIN_MM = 2.0
FAT_MM = 10.0                 # subcutaneous fat, default
FAT_ABDOMEN_MM = 18.0         # over the abdomen / pelvis
WALL_MM = 12.0                # muscular wall under the fat (abdominal wall, back muscles)
NEAR_BONE_MM = 22.0           # cavity voxels this close to bone are muscle (psoas, paraspinal, iliacus, gluteal)
ARM_GAP_MM = 4.0              # arm removal: close gaps of up to this thickness along z
CAVITY = 255                  # temporary label: body interior of the abdominal / pelvic cavity

BOWEL = {"small_intestine", "large_intestine", "stomach", "oesophagus"}
HOLLOW = {"large_intestine", "bladder", "oesophagus"}     # meshes are open shells (wall only): fill the lumen
MAX_LUMEN_MM2 = 3000.0                                    # largest lumen cross-section filled (caecum ~ 60 mm)
WALLED = {"bladder": (3.0, "soft_tissue"), "gallbladder": (2.0, "soft_tissue")}
KIDNEYS = {"kidney_left", "kidney_right"}


def _seed(key):
    return zlib.crc32(key.encode())


def _gpu():
    """(cupy, cupyx.scipy.ndimage) when the CUDA backend is active, else None (CPU fallbacks)."""
    if raster.backend() != "cuda":
        return None
    try:
        import cupy as cp
        import cupyx.scipy.ndimage as cndi
        return cp, cndi
    except ImportError:
        return None


def _np(xp, a):
    return a.get() if xp is not np else a


def _free(cp):
    cp.get_default_memory_pool().free_all_blocks()


def _mix(xp, k):
    """32-bit integer hash (lowbias32)."""
    k = k ^ (k >> 16)
    k = k * xp.uint32(0x7FEB352D)
    k = k ^ (k >> 15)
    k = k * xp.uint32(0x846CA68B)
    return k ^ (k >> 16)


def _white(xp, seed, z_abs, ny, nx):
    """Standard normal white noise from a hash of (seed, absolute slice, y, x): the same numbers on CPU and
    GPU, for any chunking."""
    z = xp.asarray(z_abs).astype(xp.uint32)[:, None, None]
    y = xp.arange(ny, dtype=xp.uint32)[None, :, None]
    x = xp.arange(nx, dtype=xp.uint32)[None, None, :]
    with np.errstate(over="ignore"):
        k = _mix(xp, z * xp.uint32(0x9E3779B1) ^ _mix(xp, y * xp.uint32(0x85EBCA77) ^ _mix(xp, x + xp.uint32(seed & 0xFFFFFFFF))))
        u1 = ((_mix(xp, k) >> 8).astype(xp.float32) + 0.5) / 16777216.0
        u2 = ((_mix(xp, k ^ xp.uint32(0x68E31DA4)) >> 8).astype(xp.float32) + 0.5) / 16777216.0
    return (xp.sqrt(-2 * xp.log(u1)) * xp.cos(np.float32(2 * np.pi) * u2)).astype(xp.float32)


def _kernel_norm(sigma):
    """SD of white noise after scipy's Gaussian filter with sigma (per axis), so fields are unit-SD
    without measuring them (chunks stay consistent)."""
    d = np.zeros(int(8 * sigma) + 3)
    d[len(d) // 2] = 1
    return float(np.sqrt((ndimage.gaussian_filter1d(d, sigma) ** 2).sum()))


def noise_chunks(shape, sigma_vox, seed, z0_mm=0.0, h=1.0, chunk=96):
    """Smooth unit-SD Gaussian noise in z chunks: (k0, k1, field[k0:k1]) as float32 numpy. White noise is a
    hash of (seed, absolute slice z0_mm / h + k, y, x), so chunks join without seams and the result does not
    depend on the backend. Runs on the GPU when the CUDA backend is active."""
    nz = shape[0]
    m = int(np.ceil(4 * sigma_vox)) + 1
    norm = _kernel_norm(sigma_vox) ** 3
    kz0 = int(round(z0_mm / h))
    g = _gpu()
    xp, fnd = (g[0], g[1]) if g else (np, ndimage)
    for k0 in range(0, nz, chunk):
        k1 = min(nz, k0 + chunk)
        z = np.arange(k0 - m, k1 + m) + kz0 + (1 << 20)
        w = _white(xp, seed, z, shape[1], shape[2])
        f = fnd.gaussian_filter(w, sigma_vox, mode="wrap")[m:m + k1 - k0] / np.float32(norm)
        yield k0, k1, (f.get() if g else f)
        del w, f
    if g:
        _free(g[0])


def smooth_noise(shape, sigma_vox, seed):
    """Zero-mean, unit-SD Gaussian random field with correlation length ~sigma_vox voxels."""
    out = np.empty(shape, np.float32)
    for k0, k1, g in noise_chunks(shape, sigma_vox, seed):
        out[k0:k1] = g
    return out


def coarse_noise(shape, sigma_vox, seed):
    """Like smooth_noise for long correlation lengths: drawn on a grid sigma/3 times coarser and linearly
    upsampled (a 50-voxel Gaussian at full resolution costs minutes, this well under a second)."""
    f = max(1, int(sigma_vox // 3))
    if f == 1:
        return smooth_noise(shape, sigma_vox, seed)
    small = smooth_noise(tuple(-(-n // f) + 1 for n in shape), sigma_vox / f, seed)
    g = _gpu()
    xp = g[0] if g else np
    small = xp.asarray(small)
    out = np.empty(shape, np.float32)
    for k0 in range(0, shape[0], 64):
        k1 = min(shape[0], k0 + 64)
        t = _upsample(xp, small, f, (k0, k1), shape)
        out[k0:k1] = t.get() if g else t
    return out


def depth(inside, h):
    """Depth (mm) below the organ surface. Only y and x are padded: an organ cut by the grid's z end
    gets no false surface there."""
    return raster.edt(np.pad(inside, ((0, 0), (1, 1), (1, 1))), h)[:, 1:-1, 1:-1]


def _run_len(m, axis):
    """Length of the run of True ending at each element, counted along +axis."""
    c = np.cumsum(m, axis=axis, dtype=np.int32)
    reset = np.where(m, 0, c)
    return c - np.maximum.accumulate(reset, axis=axis)


def anterior_fraction(m):
    """Position of each lumen voxel along its own anterior -> posterior run (axis 1 = y = posterior):
    0 at the anterior wall, 1 at the posterior wall. Patient supine: gas collects where this is small."""
    a = _run_len(m, 1)
    p = np.flip(_run_len(np.flip(m, 1), 1), 1)
    return np.where(m, (a - 0.5) / np.maximum(a + p - 1, 1), 1.0).astype(np.float32)


# -------------------------------------------------------------------------------------------- organs

def _holes_gpu(cp, cndi, a, amax):
    """Holes of `a` in every slice along axis 0 (background not connected to the slice border), each at most
    amax voxels."""
    st = cp.zeros((3, 3, 3), bool)
    st[1] = cp.asarray(ndimage.generate_binary_structure(2, 1))
    comp, n = cndi.label(~a, structure=st)
    if n == 0:
        return cp.zeros_like(a)
    edge = cp.concatenate([comp[:, 0].ravel(), comp[:, -1].ravel(), comp[:, :, 0].ravel(), comp[:, :, -1].ravel()])
    ok = cp.bincount(comp.ravel(), minlength=n + 1) <= amax
    ok[edge] = False
    ok[0] = False
    return ok[comp]


def fill_lumen(shell, h):
    """Lumen enclosed by an open tube-shaped shell: holes of the shell in axial, coronal and sagittal slices,
    up to MAX_LUMEN_MM2 each (bigger holes are spaces between loops, not lumen)."""
    g = _gpu()
    if g:
        cp, cndi = g
        a = cp.asarray(shell)
        lum = cp.zeros_like(a)
        for ax in range(3):
            lum |= cp.moveaxis(_holes_gpu(cp, cndi, cp.ascontiguousarray(cp.moveaxis(a, ax, 0)),
                                          MAX_LUMEN_MM2 / (h * h)), 0, ax)
        out = lum.get()
        del a, lum
        _free(cp)
        return out
    lumen = np.zeros_like(shell)
    amax = MAX_LUMEN_MM2 / (h * h)
    for ax in range(3):
        a, out = np.moveaxis(shell, ax, 0), np.moveaxis(lumen, ax, 0)
        for k in range(a.shape[0]):
            if not a[k].any():
                continue
            holes = ndimage.binary_fill_holes(a[k]) & ~a[k]
            if not holes.any():
                continue
            lab, n = ndimage.label(holes)
            size = np.bincount(lab.ravel(), minlength=n + 1)
            ok = size <= amax
            ok[0] = False
            out[k] |= ok[lab]
    return lumen


def organ_labels(key, inside, h, tissue, tissue_for):
    """(labels, region) for one organ, or None if it has no detail rule. region can be larger than `inside`
    (the filled lumen of a hollow organ). tissue: the organ's tissue (contrast-enhanced if overridden)."""
    if key in KIDNEYS:
        return _kidney(key, inside, h, tissue, tissue_for), inside
    if key in HOLLOW:
        lumen = fill_lumen(inside, h)
        if lumen.sum() > 0.05 * inside.sum():
            return _hollow(key, inside, lumen, h, tissue), inside | lumen
    if key in BOWEL:
        return _bowel(key, inside, h, tissue), inside
    if key in WALLED:
        wall_mm, wall_t = WALLED[key]
        d = depth(inside, h)
        out = np.full(inside.shape, T[tissue], np.uint8)
        out[d <= wall_mm] = T[wall_t]
        return out, inside
    return None


def _hollow(key, wall, lumen, h, tissue):
    """Organ given as its wall: the wall keeps the organ's tissue (bladder: soft tissue), the lumen gets contents."""
    out = np.full(wall.shape, T["soft_tissue"] if key == "bladder" else T[tissue], np.uint8)
    if key == "bladder":
        out[lumen] = T["fluid"]
    elif key == "oesophagus":                                                # mostly collapsed, a little gas
        out[lumen] = T[tissue]
        out[lumen & (smooth_noise(lumen.shape, 1.5 / h, _seed(key)) > 1.5)] = T["air"]
    else:                                                                     # colon
        _colon_contents(out, lumen, h, _seed(key))
    return out


def _colon_contents(out, lumen, h, s):
    out[lumen] = T["feces"]
    mottle = smooth_noise(lumen.shape, 1.0 / h, s) > 1.1                     # ~14 % gas in stool
    out[lumen & mottle] = T["air"]
    # gas on the anterior side of the lumen, in about half of the colon (large-scale noise picks where)
    seg = coarse_noise(lumen.shape, 25.0 / h, s + 1) > 0.0
    out[lumen & seg & (anterior_fraction(lumen) < 0.3)] = T["air"]


def _kidney(key, inside, h, tissue, tissue_for):
    d = depth(inside, h)
    dmax = float(d.max())
    out = np.full(inside.shape, T[tissue], np.uint8)                          # cortex
    cortex = min(6.0, 0.3 * dmax)
    sinus = 0.62 * dmax
    lob = smooth_noise(inside.shape, 4.0 / h, _seed(key + "pyramids"))        # pyramids, columns between
    out[(d > cortex) & (d <= sinus) & (lob > -0.45)] = T[tissue_for.get(key + ":medulla", "kidney_medulla")]
    out[d > sinus] = T["adipose"]                                             # renal sinus fat
    out[d > 0.8 * dmax] = T["fluid"]                                          # renal pelvis / calyces
    return out


def _bowel(key, inside, h, tissue):
    d = depth(inside, h)
    wall = 4.0 if key == "stomach" else 2.0 if key != "oesophagus" else 3.0
    out = np.full(inside.shape, T[tissue], np.uint8)                          # wall: organ tissue (enhances)
    lumen = inside & (d > wall)
    if not lumen.any() or key == "oesophagus":
        return out
    s = _seed(key)
    if key == "small_intestine":
        out[lumen] = T["fluid"]
        bubbles = smooth_noise(inside.shape, 1.5 / h, s) > 2.3                # ~1 % small gas bubbles
        out[lumen & bubbles] = T["air"]
    elif key == "large_intestine":
        _colon_contents(out, lumen, h, s)
    elif key == "stomach":
        out[lumen] = T["fluid"]
        out[lumen & (anterior_fraction(lumen) < 0.3)] = T["air"]              # air-fluid level (supine)
    return out


def trabecular(inside_spongiosa, h, key, z0=0.0):
    """Cancellous bone: spongiosa with marrow spaces (smooth blobs, ~5 % of the volume), which gives the
    mottled look of cancellous bone at CT resolution without the speckle of explicit trabeculae.
    z0: z (mm) of the first slice, so z chunks of one bone continue the same texture."""
    out = np.full(inside_spongiosa.shape, T["spongiosa"], np.uint8)
    for k0, k1, n in noise_chunks(inside_spongiosa.shape, 1.2 / h, _seed(key + "trab"), z0_mm=z0, h=h):
        out[k0:k1][n > 1.6] = T["marrow"]
    return out


# -------------------------------------------------------------------------------------------- body

def cavity_z_range(model):
    """z range (mm) of the abdominal / pelvic cavity: bottom of the bladder to just above the lung bases."""
    by = {o["key"]: o["build"]["bbox_mm"] for o in model.meta["organs"]}
    lo = by["bladder"][0][2] if "bladder" in by else None
    lungs = [by[k][0][2] for k in ("lung_left", "lung_right") if k in by]
    hi = min(lungs) + 30.0 if lungs else None
    return lo, hi


def fat_thickness(z, z_lo, z_hi, ramp=40.0):
    """Subcutaneous fat (mm) per z: FAT_ABDOMEN_MM inside the cavity range, FAT_MM elsewhere, linear ramps."""
    if z_lo is None or z_hi is None:
        return np.full_like(z, FAT_MM)
    w = np.clip(np.minimum(z - z_lo, z_hi - z) / ramp + 0.5, 0, 1)
    return FAT_MM + (FAT_ABDOMEN_MM - FAT_MM) * w


def body_labels(inside, d, z_mm, z_lo, z_hi, interior):
    """Body envelope: skin, fat, then `interior` tissue; in the cavity range the muscular wall and the
    CAVITY placeholder (resolved by resolve_cavity once the bones are painted)."""
    fat = fat_thickness(z_mm, z_lo, z_hi)[:, None, None]
    out = np.full(inside.shape, T[interior], np.uint8)
    if z_lo is not None and z_hi is not None:
        inz = ((z_mm >= z_lo) & (z_mm <= z_hi))[:, None, None]
        out[inz & (d > fat + WALL_MM)] = CAVITY
    out[d <= fat] = T["adipose"]
    out[d <= SKIN_MM] = T["skin"]
    out[~inside] = 0
    return out


def resolve_cavity(lab, h, log=print):
    """CAVITY voxels -> fat, or muscle within NEAR_BONE_MM of bone (not straight in front of it).
    Works on a ~1.5 mm grid over the cavity's z range, on the GPU when the CUDA backend is active."""
    zs = np.nonzero(np.concatenate([(lab[k:k + 64] == CAVITY).any(axis=(1, 2))
                                    for k in range(0, lab.shape[0], 64)]))[0]
    if not len(zs):
        return
    g = _gpu()
    xp, fnd = (g[0], g[1]) if g else (np, ndimage)
    f = max(1, int(round(1.5 / h)))
    marg = int(np.ceil(NEAR_BONE_MM / h)) + f
    z0 = max(0, (zs[0] - marg) // f * f)
    z1 = min(lab.shape[0], zs[-1] + 1 + marg)
    z1 = z0 + (z1 - z0) // f * f
    ny, nx = lab.shape[1] // f * f, lab.shape[2] // f * f
    lut = xp.zeros(256, bool)
    lut[[T["cortical_bone"], T["spongiosa"], T["marrow"]]] = True
    step = 32 * f
    b = xp.concatenate([lut[xp.asarray(lab[k:min(k + step, z1), :ny, :nx])]
                        .reshape(-1, f, ny // f, f, nx // f, f).any(axis=(1, 3, 5)) for k in range(z0, z1, step)])
    if not bool(b.any()):
        lab[lab == CAVITY] = T["adipose"]
        return
    dist, idx = fnd.distance_transform_edt(~b, return_indices=True)
    dist = dist.astype(xp.float32) * np.float32(f * h)
    # direction to the nearest bone: mostly posterior (+y) means the voxel lies in front of the bone
    dy = (idx[1] - xp.arange(b.shape[1])[None, :, None]).astype(xp.float32) * np.float32(f * h)
    in_front = dy > 0.8 * xp.maximum(dist, 1e-6)
    del idx, dy
    muscle_c = fnd.gaussian_filter(((dist <= NEAR_BONE_MM) & ~in_front).astype(xp.float32), 0.8)
    del dist, in_front
    shape = (z1 - z0,) + lab.shape[1:]
    for k0 in range(0, z1 - z0, 16 * f):                       # linear upsampling in z chunks (memory)
        k1 = min(z1 - z0, k0 + 16 * f)
        m = _upsample(xp, muscle_c, f, (k0, k1), shape) > 0.5
        L = xp.asarray(lab[z0 + k0:z0 + k1])
        c = L == CAVITY
        L[c & m] = T["muscle"]
        L[c & ~m] = T["adipose"]
        lab[z0 + k0:z0 + k1] = L.get() if g else L
    for k in range(0, lab.shape[0], 64):                       # beyond the coarse grid's last partial cell
        L = lab[k:k + 64]
        L[L == CAVITY] = T["adipose"]
    if g:
        del b, muscle_c
        _free(g[0])


def _upsample(xp, a, f, zr, shape):
    """Linear interpolation of coarse grid `a` (cell size f) onto fine voxels z in [zr), all y, x."""
    def axis_w(n_fine, n_coarse, i0=0):
        c = (xp.arange(i0, i0 + n_fine) + 0.5) / f - 0.5
        c = xp.clip(c, 0, n_coarse - 1)
        if n_coarse == 1:
            z = xp.zeros(n_fine, int)
            return z, z, xp.zeros(n_fine, xp.float32)
        lo = xp.minimum(xp.floor(c).astype(int), n_coarse - 2)
        return lo, lo + 1, (c - lo).astype(xp.float32)
    zl, zh, zw = axis_w(zr[1] - zr[0], a.shape[0], zr[0])
    t = a[zl] * (1 - zw)[:, None, None] + a[zh] * zw[:, None, None]
    yl, yh, yw = axis_w(shape[1], a.shape[1])
    t = t[:, yl] * (1 - yw)[None, :, None] + t[:, yh] * yw[None, :, None]
    xl, xh, xw = axis_w(shape[2], a.shape[2])
    return t[:, :, xl] * (1 - xw) + t[:, :, xh] * xw


def _z_gap(m, n, chunk=64, both=True):
    """Chunks (k0, k1, mask) of the voxels not in m with m within n slices below (k-n..k-1) and (both) / or
    (not both) above (k+1..k+n)."""
    nz = m.shape[0]
    for k0 in range(0, nz, chunk):
        k1 = min(nz, k0 + chunk)
        a0, a1 = max(0, k0 - n), min(nz, k1 + n)
        c = np.zeros((a1 - a0 + 1,) + m.shape[1:], np.uint16)
        np.cumsum(m[a0:a1], axis=0, dtype=np.uint16, out=c[1:])
        k = np.arange(k0, k1) - a0                                  # local index of slice k
        below = c[k] > c[np.maximum(k - n, 0)]
        above = c[np.minimum(k + 1 + n, a1 - a0)] > c[k + 1]
        yield k0, k1, ((below & above) if both else (below | above)) & ~m[k0:k1]


def remove_arms(lab, oid, model, origin, h, log=print):
    """Arms raised out of the field (clinical position for chest / abdomen CT): in every axial slice, drop
    body parts that contain arm bones but no trunk or leg bone, and bone-free islands far to the side
    (fingertips). Where an arm is joined to the trunk (shoulder, axilla), the voxels whose nearest bone in
    the slice is an arm bone go (humerus with deltoid and upper-arm muscles); the chest wall stays with the
    ribs and scapula. Returns the number of voxels removed."""
    keys = [o["key"] for o in model.meta["organs"]]
    if "arm_bones" not in keys:
        return 0
    arm = model.organ_index("arm_bones")
    other = [model.organ_index(k) for k in ("spine", "pelvis", "ribcage", "shoulder_girdle", "leg_bones", "skull")
             if k in keys]
    g = _gpu()
    xp, fnd = (g[0], g[1]) if g else (np, ndimage)
    st = np.zeros((3, 3, 3), bool)
    st[1] = ndimage.generate_binary_structure(2, 1)            # connectivity within a slice only
    st = xp.asarray(st)
    x = xp.asarray(origin[0] + np.arange(lab.shape[2]) * h, dtype=xp.float32)
    other = xp.asarray(other)
    removed = 0
    gone = np.zeros(lab.shape, bool)                # removed (x, y) per slice, for the z gap closing below
    step = 64 if g else 8
    for k0 in range(0, lab.shape[0], step):
        k1 = min(lab.shape[0], k0 + step)
        L, O = xp.asarray(lab[k0:k1]), xp.asarray(oid[k0:k1])
        comp, n = fnd.label(L > 0, structure=st)
        if n == 0:
            continue
        has_arm = xp.bincount(comp[O == arm], minlength=n + 1) > 0
        has_other = xp.bincount(comp[xp.isin(O, other)], minlength=n + 1) > 0
        size = xp.bincount(comp.ravel(), minlength=n + 1)
        cx = xp.bincount(comp.ravel(), weights=xp.broadcast_to(x, L.shape).ravel(), minlength=n + 1) \
            / xp.maximum(size, 1)
        drop = (has_arm & ~has_other) | (~has_arm & ~has_other & (xp.abs(cx) > 200.0))
        drop[0] = False
        m = drop[comp]
        mixed = has_arm & has_other                 # arm joined to the trunk in this slice (shoulder, axilla)
        mixed[0] = False
        if bool(mixed.any()):
            # split by nearest bone within the slice (huge z sampling = 2D EDT per slice): arm side goes
            mx = mixed[comp]
            for k in np.nonzero(_np(xp, mx.any(axis=(1, 2))))[0]:
                Ok = O[k]
                bone = (Ok == arm) | xp.isin(Ok, other)
                _, idx = fnd.distance_transform_edt(~bone, return_indices=True)   # 2D: GPU EDT pads to a square
                m[k] |= mx[k] & (Ok[idx[0], idx[1]] == arm)
                del idx, bone
        if bool(m.any()):
            L[m] = 0
            O[m] = 0
            removed += int(m.sum())
            lab[k0:k1] = L.get() if g else L
            oid[k0:k1] = O.get() if g else O
            gone[k0:k1] = _np(xp, m)
    if g:
        _free(g[0])
    # a slice of arm soft tissue without arm bone (top of the shoulder, deltoid between humeral head and
    # acromion) is kept by the per-slice rule: also remove body voxels within ARM_GAP_MM (z) of removed arm
    n = max(1, int(round(ARM_GAP_MM / h)))
    if gone.any():
        for k0, k1, gap in _z_gap(gone, n, both=False):
            gap &= lab[k0:k1] > 0
            if gap.any():
                lab[k0:k1][gap] = 0
                oid[k0:k1][gap] = 0
                removed += int(gap.sum())
    if log and removed:
        log(f"[voxel] arms up: removed {removed * h ** 3 / 1000:.0f} cm^3 of arm from the field")
    return removed
