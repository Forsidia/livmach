"""Body surface with a detailed face (roadmap F1).

The body envelope is a 2 mm voxel solid of the Z-Anatomy skin patches (6 mm closing): good for the trunk and
limbs, too coarse for a face scan. Here the head and neck above a seam plane are rebuilt from the same patches at
FINE_MM, with
  - the palpebral fissures opened over the eyeballs (almond openings, lids meeting the globe), and
  - the lips parted along the oral fissure, with a thin vestibule around the facial side of the teeth and gums,
so the eyes and the teeth show through the skin, as on a face scan. The two surfaces are stitched at the seam
into one closed mesh (the seam plane lies in the neck, where both have a single cross-section loop).

The jaw opens about the condyles (livmach.motion): the lower lip, chin and floor of the vestibule follow it with
the weight motion.Motion.jaw_weight builds from the `mouth` landmarks stored with the body.

Frame: DICOM LPS mm (+x patient left, +y posterior, +z superior)."""
import os

import numpy as np
from scipy import ndimage

from . import geometry as G
from . import raster

FINE_MM = 0.6           # head voxel size
FINE_CLOSE_MM = 1.8     # closing of the head skin patches (seals patch seams, keeps lips / nostrils / ears)
SEAM_BELOW_CHIN_MM = 50.0
BLEND_MM = 15.0         # coarse -> fine field blend above the seam
LIP_GAP_MM = 4.0        # rest opening of the lips at the midline (lips apart: the upper incisal edges show)
UPPER_SHOW_MM = 2.5     # upper incisor shown below the relaxed upper lip
VESTIBULE_MM = 1.6      # air layer on the facial side of the teeth and gums
LID_GAP_MM = (4.2, 3.8)  # palpebral fissure: upper / lower lid arc height above / below the globe centre
LID_WIDTH = 0.93        # fissure half-width / globe radius (the canthi lie on the globe)
CANTHAL_TILT = 0.08     # lateral canthus higher (mm per mm)
CAVITY_BELOW_MM = 2.0   # oral cavity proper: from the tongue dorsum (below the occlusal plane) ...
CAVITY_ABOVE_MM = 7.0   # ... up toward the palate
CAVITY_BACK_MM = 8.0    # ... back past the last molars (fauces)
CORE_MM = 7.0           # the coarse solid deeper than this (inside the 6 mm-closed envelope) is always filled


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _load(extract_dir, key):
    """Source surface of an organ, every part closed and outward-facing (the mirrored left-side objects have
    inverted winding, which the winding raster reads as empty)."""
    p = os.path.join(extract_dir, key + ".npz")
    if not os.path.exists(p):
        return None
    from .dental import _oriented
    d = np.load(p)
    V, F, part = d["verts"].astype(np.float64), d["faces"].astype(np.int64), d["part"]
    if key.startswith("gingiva"):                   # generated, closed and oriented (parts are surface regions)
        return V, F
    Vs, Fs, n = [], [], 0
    for i in np.unique(part):
        f = F[part == i]
        u, inv = np.unique(f, return_inverse=True)
        v, f = _oriented(V[u], inv.reshape(-1, 3))
        Vs.append(v)
        Fs.append(f + n)
        n += len(v)
    return np.concatenate(Vs), np.concatenate(Fs)


# ---------------------------------------------------------------------------- landmarks
def landmarks(extract_dir, body_parts=None):
    """Eyes (centre, radii per side), incisal edges, commissures and occlusal slope from the extracted sources."""
    out = {}
    e = _load(extract_dir, "eyeballs")
    if e is not None:
        V = e[0]
        out["eyes"] = []
        for side in (V[:, 0] < 0, V[:, 0] > 0):
            P = V[side]
            out["eyes"].append(dict(c=((P.min(0) + P.max(0)) / 2).tolist(), r=((P.max(0) - P.min(0)) / 2).tolist()))
    tu, tl = _load(extract_dir, "teeth_upper"), _load(extract_dir, "teeth_lower")
    if tu is not None and tl is not None:
        U, L = tu[0], tl[0]
        y_inc = float(min(U[:, 1].min(), L[:, 1].min()))
        fu = U[(np.abs(U[:, 0]) < 5) & (U[:, 1] < U[:, 1].min() + 8)]
        fl = L[(np.abs(L[:, 0]) < 5) & (L[:, 1] < L[:, 1].min() + 8)]
        z_ui, z_li = float(fu[:, 2].min()), float(fl[:, 2].max())
        y_mol = float(max(U[:, 1].max(), L[:, 1].max())) - 6.0
        bu, bl = U[U[:, 1] > y_mol - 6], L[L[:, 1] > y_mol - 6]
        z_mol = (float(bu[:, 2].min()) + float(bl[:, 2].max())) / 2          # molar occlusal contact
        z_f = z_ui + UPPER_SHOW_MM - LIP_GAP_MM / 2                         # fissure centre line at the midline
        xs = [abs((lo[0] + hi[0]) / 2) for name, (lo, hi) in (body_parts or {}).items()
              if name.startswith("Angle of mouth")]
        x_c = float(np.mean(xs)) if xs else 26.0
        out["mouth"] = dict(z_f=z_f, z_ui=z_ui, z_li=z_li, x_c=float(x_c), gap=LIP_GAP_MM, y_inc=y_inc,
                            y_mol=y_mol, z_mol=z_mol, slope=float((z_mol - (z_ui + z_li) / 2) / (y_mol - y_inc)),
                            curve=1.0, chin_z=float(L[:, 2].min()))
    return out


def fissure(m, x):
    """Oral fissure centre line z(x) and half opening (mm) across the mouth."""
    t = np.clip(np.abs(x) / m["x_c"], 0, 1)
    return m["z_f"] + m["curve"] * t ** 2, 0.5 * m["gap"] * np.clip(1 - t ** 2, 0, 1) ** 0.6


# ---------------------------------------------------------------------------- fine head solid
def _grid_points(lo, h, shape, axis):
    return lo[axis] + np.arange(shape[2 - axis]) * h


def _fill_closed(V, F, lo, h, shape):
    """Inside of closed surfaces on the grid (union)."""
    if V is None or len(F) == 0:
        return np.zeros(shape, bool)
    return raster.winding_raster(V.astype(np.float32), F.astype(np.int32), np.asarray(lo, np.float64), h, shape)


def _carve_eyes(mask, lo, h, eyes):
    nz, ny, nx = mask.shape
    x = lo[0] + np.arange(nx) * h
    y = lo[1] + np.arange(ny) * h
    z = lo[2] + np.arange(nz) * h
    carved = 0
    for e in eyes:
        c, r = np.array(e["c"]), np.array(e["r"])
        a = LID_WIDTH * r[0]
        lat = np.sign(c[0])                                  # lateral = away from the midline
        ix = np.nonzero(np.abs(x - c[0]) < a + 1)[0]
        iz = np.nonzero(np.abs(z - c[2]) < 10)[0]
        iy = np.nonzero(y < c[1] + 1)[0]
        if not len(ix) or not len(iz) or not len(iy):
            continue
        X, Z = np.meshgrid(x[ix] - c[0], z[iz] - c[2], indexing="xy")        # (nz', nx')
        dzc = Z - 0.5 - CANTHAL_TILT * lat * X
        s = np.clip(1 - (X / a) ** 2, 0, 1) ** 0.8
        inside = (dzc < LID_GAP_MM[0] * s) & (dzc > -LID_GAP_MM[1] * s)
        # depth: from the skin to just behind the front surface of the globe
        q = np.clip(1 - (X / r[0]) ** 2 - (Z / r[2]) ** 2, 0, None)
        y_front = c[1] - r[1] * np.sqrt(q) + 1.0
        Y = y[iy][None, :, None]
        cut = inside[:, None, :] & (Y < y_front[:, None, :])
        sub = mask[iz[0]:iz[-1] + 1, iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1]
        carved += int((sub & cut).sum())
        sub[cut] = False
    return carved


def _carve_mouth(mask, lo, h, m, dental, teeth):
    """Lips parted along the fissure, down to the teeth; vestibule on the facial side of teeth and gums."""
    nz, ny, nx = mask.shape
    x = lo[0] + np.arange(nx) * h
    y = lo[1] + np.arange(ny) * h
    z = lo[2] + np.arange(nz) * h
    zc, half = fissure(m, x)                                       # (nx,)
    # front of the dentition per (z, x) column (lips reach back to it)
    has = dental.any(1)
    y_front = np.where(has, y[np.argmax(dental, axis=1)], np.inf)  # (nz, nx)
    Z = z[:, None]
    lens = (np.abs(x)[None, :] < m["x_c"]) & (np.abs(Z - zc[None, :]) < half[None, :])
    stop = np.where(np.isfinite(y_front), y_front + 1.0, m["y_inc"] + 10.0)
    tunnel = lens[:, None, :] & (y[None, :, None] < stop[:, None, :])
    # vestibule: thin shell around teeth + gums, on the facial side (outside the arch as seen from its centre)
    d_out = raster.edt(~dental, h)
    shell = (d_out > 0) & (d_out <= VESTIBULE_MM)
    cy = (m["y_inc"] + m["y_mol"]) / 2 + 5.0
    kz, ky, kx = np.nonzero(dental)
    nb = 360
    ang = lambda X, Y: ((np.degrees(np.arctan2(Y - cy, X)) + 360) % 360).astype(int) % nb
    rmin = np.full((nz, nb), np.inf)
    np.minimum.at(rmin, (kz, ang(x[kx], y[ky])), np.hypot(x[kx], y[ky] - cy))
    rmin = ndimage.minimum_filter1d(np.where(np.isfinite(rmin), rmin, 1e6), 5, axis=1)
    sz, sy, sx = np.nonzero(shell)
    facial = np.hypot(x[sx], y[sy] - cy) > rmin[sz, ang(x[sx], y[sy])]
    vest = np.zeros_like(mask)
    vest[sz[facial], sy[facial], sx[facial]] = True
    # oral cavity proper: inside the arch (lingual of the teeth seen from its centre), from the tongue dorsum just
    # below the occlusal plane up toward the palate, back to behind the last molars. When the jaw opens its floor
    # (the tongue) goes with the mandible and the roof stays: the open mouth shows palate, tongue and fauces.
    # inside the arch = convex hull of the teeth seen from above (extended CAVITY_BACK_MM past the last molars):
    # robust where a polar bound was capped by any tooth fragment set inward and left solid panels
    from skimage.morphology import convex_hull_image
    proj = teeth.any(0)                                            # (ny, nx)
    back = int(round(CAVITY_BACK_MM / h))
    ext = proj.copy()
    ext[back:] |= proj[:-back]
    hull = convex_hull_image(ext)
    Y = y[None, :, None]
    zs = m["z_f"] + m["slope"] * (np.clip(Y, m["y_inc"], m["y_mol"]) - m["y_inc"])
    Zg = z[:, None, None]
    band = (Zg > zs - CAVITY_BELOW_MM) & (Zg < zs + CAVITY_ABOVE_MM)
    cav_mask = band & hull[None] & ~dental
    cav = cav_mask
    # and the teeth and gums themselves (their own organs fill them): otherwise the skin traces every tooth and
    # the traces of touching upper and lower teeth are joined, stretching into curtains when the jaw opens
    cut = tunnel | vest | cav | dental
    n = int((mask & cut).sum())
    mask[cut] = False
    return n


def head_solid(V, F, lo, shape, h, z_seam, coarse_at, marks, extract_dir, log=print):
    """Fine filled head on the grid (lo, shape): skin patches closed by FINE_CLOSE_MM, the inside guaranteed by the
    coarse solid (patch seams cannot hollow the head), then eyes and mouth carved."""
    shell = G.surface_mask(V, F, lo, h, shape)
    # the neck is cut by the box: close it with the coarse cross-section so the fill cannot leak
    shell[0] |= coarse_at[0]
    shell[1] |= coarse_at[1]
    dil = raster.edt(~shell, h) <= FINE_CLOSE_MM
    solid = ndimage.binary_fill_holes(dil)
    solid = raster.edt(solid, h) > FINE_CLOSE_MM                       # erode back: the closing
    solid |= ndimage.binary_fill_holes(shell)
    solid |= raster.edt(coarse_at, h) > CORE_MM                         # coarse interior
    stats = {}
    if "eyes" in marks:
        stats["eye_carved_mm3"] = round(_carve_eyes(solid, lo, h, marks["eyes"]) * h ** 3, 1)
    if "mouth" in marks:
        m = marks["mouth"]
        teeth = np.zeros(shape, bool)
        dental = np.zeros(shape, bool)
        for k in ("teeth_upper", "teeth_lower", "gingiva_upper", "gingiva_lower"):
            s = _load(extract_dir, k)
            if s is not None:
                f = _fill_closed(*s, lo, h, shape)
                dental |= f
                if k.startswith("teeth"):
                    teeth |= f
        stats["mouth_carved_mm3"] = round(_carve_mouth(solid, lo, h, m, dental, teeth) * h ** 3, 1)
    return solid, stats


def smooth_field(solid, h, sigma_vox=1.1, band_vox=4):
    """Smooth occupancy-like field (0.5 on the surface, > 0.5 inside) from a mask, via its signed distance:
    marching cubes on it has no voxel terraces."""
    d_in, d_out = raster.edt(solid, h), raster.edt(~solid, h)
    sdf = np.where(solid, d_in - 0.5 * h, 0.5 * h - d_out).astype(np.float32)
    del d_in, d_out
    band = band_vox * h
    np.clip(sdf, -band, band, out=sdf)
    sdf = ndimage.gaussian_filter(sdf, sigma_vox)
    return 0.5 + sdf / (2 * band)


# ---------------------------------------------------------------------------- stitching
def _loops(F):
    """Boundary loops as vertex lists, in the winding direction of their faces."""
    be = G.boundary_edges(F)
    nxt = {int(a): int(b) for a, b in be}
    loops, seen = [], set()
    for s in nxt:
        if s in seen:
            continue
        loop, v = [], s
        while v not in seen:
            seen.add(v)
            loop.append(v)
            v = nxt[v]
        loops.append(loop)
    return loops


def _area_xy(P):
    return 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])


def zip_loops(V, F, a, b):
    """Triangle strip joining boundary loops a and b of mesh (V, F), oriented consistently with F."""
    a, b = list(a), list(b)
    if np.sign(_area_xy(V[a])) != np.sign(_area_xy(V[b])):
        b = b[::-1]
    k = int(np.argmin(np.linalg.norm(V[b] - V[a[0]], axis=1)))
    b = b[k:] + b[:k]
    n, m = len(a), len(b)
    tris, i, j = [], 0, 0
    while i < n or j < m:
        ai, aj = a[i % n], a[(i + 1) % n]
        bi, bj = b[j % m], b[(j + 1) % m]
        if j >= m or (i < n and np.linalg.norm(V[aj] - V[bi]) <= np.linalg.norm(V[ai] - V[bj])):
            tris.append((ai, aj, bi))
            i += 1
        else:
            tris.append((ai, bj, bi))
            j += 1
    T = np.array(tris, np.int64)
    # orientation: each strip triangle holds one loop edge, which must run opposite to its use in F
    used = set(map(tuple, G.boundary_edges(F).tolist()))
    for t in range(len(T)):
        x0, x1, x2 = T[t]
        if (x0, x1) in used or (x1, x2) in used or (x2, x0) in used:
            T[t] = T[t][::-1]
    return T


# ---------------------------------------------------------------------------- body
def _mc(field, origin, h, open_bottom=False, open_top=False):
    """Iso-surface field = 0.5 (inside > 0.5); padded with 0 except on the open z ends (left open there)."""
    from skimage.measure import marching_cubes
    pz = (0 if open_bottom else 1, 0 if open_top else 1)
    f = np.pad(field, (pz, (1, 1), (1, 1)))
    v, fc, _, _ = marching_cubes(f, 0.5)
    v = v[:, ::-1].copy()
    v[:, 0] -= 1
    v[:, 1] -= 1
    v[:, 2] -= pz[0]
    v = v * h + origin
    fc = fc.astype(np.int64)
    return v, fc


def build_body(V, F, h, close_mm, extract_dir, parts=None, log=print):
    log = log or (lambda *a: None)
    """Closed body surface: coarse envelope below the seam, fine head above it. Returns (verts, faces, vol_mm3,
    info)."""
    import time
    t0 = time.time()
    marks = landmarks(extract_dir, parts)
    mask_c, lo_c = G.solidify(V, F, h, close_mm)
    fc = ndimage.gaussian_filter(mask_c.astype(np.float32), 0.7)
    if "mouth" not in marks:
        v, f = G.mask_to_mesh(mask_c, lo_c, h)
        return v, f, float(mask_c.sum()) * h ** 3, {"face": None}
    m = marks["mouth"]
    k_seam = int(round((m["chin_z"] - SEAM_BELOW_CHIN_MM - lo_c[2]) / h))
    z_seam = lo_c[2] + k_seam * h
    # coarse part: z <= seam, open at the top
    Vc, Fc = _mc(fc[:k_seam + 1], lo_c, h, open_top=True)
    # fine part: box over the head
    hf = FINE_MM
    sel = np.any(V[F][:, :, 2] > z_seam - 10, axis=1)
    Fh = F[sel]
    Ph = V[np.unique(Fh)]
    lo_f = np.array([Ph[:, 0].min() - 4, Ph[:, 1].min() - 4, z_seam])
    hi_f = np.array([Ph[:, 0].max() + 4, Ph[:, 1].max() + 4, Ph[:, 2].max() + 4])
    shape = tuple((np.ceil((hi_f - lo_f) / hf).astype(int) + 1)[::-1])
    zf = lo_f[2] + np.arange(shape[0]) * hf
    yf = lo_f[1] + np.arange(shape[1]) * hf
    xf = lo_f[0] + np.arange(shape[2]) * hf
    log(f"[face] head grid {shape[2]}x{shape[1]}x{shape[0]} at {hf} mm, seam z = {z_seam:.1f}")
    # coarse field sampled on the fine grid (trilinear), for the seam blend and the interior
    nb = int(np.ceil((BLEND_MM + 2 * h) / hf)) + 1
    Zi, Yi, Xi = np.meshgrid((zf[:nb] - lo_c[2]) / h, (yf - lo_c[1]) / h, (xf - lo_c[0]) / h, indexing="ij")
    fc_low = ndimage.map_coordinates(fc, [Zi, Yi, Xi], order=1, cval=0.0).astype(np.float32)
    del Zi, Yi, Xi
    near = [np.clip(np.round((g - lo_c[a]) / h).astype(int), 0, mask_c.shape[2 - a] - 1)
            for a, g in ((2, zf), (1, yf), (0, xf))]
    coarse_at = mask_c[np.ix_(*near)]
    solid, stats = head_solid(V, Fh, lo_f, shape, hf, z_seam, coarse_at, marks, extract_dir, log)
    del coarse_at
    ff = smooth_field(solid, hf)
    w = _smooth((zf[:nb] - z_seam) / BLEND_MM)[:, None, None].astype(np.float32)
    ff[:nb] = (1 - w) * fc_low + w * ff[:nb]
    Vf, Ff = _mc(ff, lo_f, hf, open_bottom=True)
    vol = float(mask_c[:k_seam].sum()) * h ** 3 + float(solid.sum()) * hf ** 3
    del ff, solid
    # stitch
    Vall = np.concatenate([Vc, Vf])
    Fall = np.concatenate([Fc, Ff + len(Vc)])
    la, lb = _loops(Fc), [[i + len(Vc) for i in l] for l in _loops(Ff)]
    if not la or not lb:
        raise RuntimeError("face: no seam loop")
    a = max(la, key=len)
    b = max(lb, key=len)
    if len(la) > 1 or len(lb) > 1:
        log(f"[face] warning: {len(la)} / {len(lb)} seam loops (using the largest)")
    Fall = np.concatenate([Fall, zip_loops(Vall, Fall, a, b)])
    Vall, Fall, _ = G.drop_small_components(Vall.astype(np.float32), Fall.astype(np.int32), 200)
    if G.signed_volume(Vall, Fall) < 0:
        Fall = Fall[:, ::-1].copy()
    info = dict(face=dict(fine_mm=hf, seam_z=round(float(z_seam), 2), build_s=round(time.time() - t0, 1),
                          watertight=bool(G.is_watertight(Fall)), **stats),
                mouth={k: round(float(v), 3) for k, v in m.items()}, eyes=marks.get("eyes"))
    log(f"[face] {len(Fall):,} faces, watertight {info['face']['watertight']}, {stats}, "
        f"{time.time() - t0:.0f} s")
    return Vall, Fall, vol, info
