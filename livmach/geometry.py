"""Mesh <-> voxel geometry.

solidify()        any triangle soup (holes, overlaps, open tubes)  -> filled voxel mask
mask_to_mesh()    voxel mask -> smooth watertight outward-oriented triangle mesh (marching cubes)
winding_raster()  watertight outward-oriented mesh(es) -> inside mask on any grid, any crop (exact)

Coordinates are mm in the model frame (DICOM LPS). Grids are indexed [z, y, x]; a grid is described by
origin_xyz (centre of voxel [0,0,0]) and an isotropic voxel size h.
"""
import numpy as np
from scipy import ndimage


# ---------------------------------------------------------------------------- mesh utilities
def components(faces, n_verts):
    """Connected component id per face (faces sharing a vertex)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    f = faces
    rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    cols = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    g = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(n_verts, n_verts))
    _, lab = connected_components(g, directed=False)
    return lab[f[:, 0]]


def boundary_edges(faces):
    """Edges used by exactly one triangle, as (k,2) vertex pairs in the triangle's winding order."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    key = np.sort(e, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return e[cnt[inv.ravel()] == 1]


def cap_holes(verts, faces):
    """Close every boundary loop with a fan around its centroid (open vessel ends, small mesh holes)."""
    be = boundary_edges(faces)
    if len(be) == 0:
        return verts, faces
    nxt = {}
    for a, b in be.tolist():
        nxt.setdefault(a, []).append(b)
    V, F = [verts], [faces]
    n = len(verts)
    used = set()
    for start in list(nxt):
        if start in used:
            continue
        loop, cur = [], start
        while cur not in used and cur in nxt:
            used.add(cur)
            loop.append(cur)
            cur = nxt[cur][0]
        if len(loop) < 3:
            continue
        c = verts[loop].mean(0, keepdims=True)
        V.append(c.astype(verts.dtype))
        loop = np.array(loop)
        # boundary edge a->b belongs to a face winding a->b, so the cap must run b->a
        F.append(np.stack([np.roll(loop, -1), loop, np.full(len(loop), n)], 1).astype(faces.dtype))
        n += 1
    return np.concatenate(V), np.concatenate(F)


def signed_volume(verts, faces):
    a, b, c = verts[faces[:, 0]].astype(np.float64), verts[faces[:, 1]], verts[faces[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def is_watertight(faces):
    return len(boundary_edges(faces)) == 0


# ---------------------------------------------------------------------------- surface -> solid
def surface_mask(verts, faces, origin, h, shape):
    """Mark every voxel touched by a triangle (dense barycentric sampling, spacing < h/2)."""
    m = np.zeros(shape, bool)
    T = verts[faces].astype(np.float64)                               # (k,3,3)
    L = np.max(np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2), 1)
    nsub = np.maximum(1, np.ceil(L / (0.45 * h))).astype(int)
    for n in np.unique(nsub):
        sel = T[nsub == n]
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        ok = i + j <= n
        w = np.stack([i[ok], j[ok]], 1) / n                            # (s,2)
        for s in range(0, len(sel), max(1, 4_000_000 // len(w))):
            t = sel[s:s + max(1, 4_000_000 // len(w))]
            P = t[:, None, 0] + w[None, :, :1] * (t[:, None, 1] - t[:, None, 0]) \
                + w[None, :, 1:] * (t[:, None, 2] - t[:, None, 0])
            idx = np.rint((P.reshape(-1, 3) - origin) / h).astype(np.int64)
            ok2 = np.all((idx >= 0) & (idx < np.array(shape[::-1])), 1)
            idx = idx[ok2]
            m[idx[:, 2], idx[:, 1], idx[:, 0]] = True
    return m


def _ball_dilate(mask, r):
    if r <= 0:
        return mask
    return ndimage.distance_transform_edt(~mask) <= r


def _ball_erode(mask, r):
    if r <= 0:
        return mask
    return ndimage.distance_transform_edt(mask) > r


def solidify(verts, faces, h, close_mm=0.0, pad_vox=2):
    """Filled voxel mask of a triangle soup. Returns (mask[z,y,x], origin_xyz).
    Holes narrower than ~2*close_mm are sealed by a morphological closing around the fill."""
    r = close_mm / h
    pad = pad_vox + int(np.ceil(r)) + 1
    lo = verts.min(0) - pad * h
    shape = tuple((np.ceil((verts.max(0) + pad * h - lo) / h).astype(int) + 1)[::-1])
    shell = surface_mask(verts, faces, lo, h, shape)
    if r > 0:
        solid = _ball_erode(ndimage.binary_fill_holes(_ball_dilate(shell, r)), r) | ndimage.binary_fill_holes(shell)
    else:
        solid = ndimage.binary_fill_holes(shell)
    return solid, lo


def mask_to_mesh(mask, origin, h, sigma=0.7):
    """Smooth closed surface of a voxel mask, outward-facing triangles. Returns (verts float32, faces int32)."""
    from skimage.measure import marching_cubes
    f = ndimage.gaussian_filter(np.pad(mask, 2).astype(np.float32), sigma) if sigma else np.pad(mask, 2).astype(np.float32)
    if f.max() < 0.5:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32)
    v, fc, _, _ = marching_cubes(f, 0.5)
    v = (v[:, ::-1] - 2) * h + origin                                  # (z,y,x) index -> x,y,z mm
    fc = fc.astype(np.int32)
    if signed_volume(v, fc) < 0:
        fc = fc[:, ::-1].copy()
    return v.astype(np.float32), fc


def field_to_mesh(field, origin, h, level=0.0):
    """Closed surface {field = level} of a scalar field on the grid (inside where field < level, e.g. a signed
    distance or a max of constraints), outward-facing. The grid border must be outside. (verts, faces)."""
    from skimage.measure import marching_cubes
    if not (field < level).any():
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32)
    f = np.pad(-np.asarray(field, np.float32), 1, constant_values=-abs(float(field.max())) - 1.0)
    f[f == -level] = -level - 1e-4 * h                 # values exactly on the level make degenerate cells
    v, fc, _, _ = marching_cubes(f, -level)
    v = (v[:, ::-1] - 1) * h + origin
    fc = fc.astype(np.int32)
    if signed_volume(v, fc) < 0:
        fc = fc[:, ::-1].copy()
    return v.astype(np.float32), fc


def drop_small_components(V, F, min_faces):
    """Mesh without the connected components of fewer than min_faces triangles (vertices compacted)."""
    comp = components(F, len(V))
    ids, cnt = np.unique(comp, return_counts=True)
    keep = np.isin(comp, ids[cnt >= min_faces])
    F = F[keep]
    used, inv = np.unique(F, return_inverse=True)
    return V[used], inv.reshape(-1, 3).astype(np.int32), keep


def decimate(verts, faces, target_tris):
    """Quadric decimation to about target_tris triangles (no-op if already below)."""
    if len(faces) <= target_tris:
        return verts, faces
    import fast_simplification
    red = 1.0 - target_tris / len(faces)
    v, f = fast_simplification.simplify(verts, faces, target_reduction=red)
    return v.astype(np.float32), f.astype(np.int32)


# ---------------------------------------------------------------------------- mesh -> inside mask (exact)
def winding_raster(verts, faces, origin, h, shape, max_pairs=20_000_000, counts=False):
    """Inside mask [z,y,x] of closed, outward-oriented meshes, sampled at voxel centres origin + i*h.

    For each (x,y) column, every triangle crossing it is a +1 (entering, normal facing -z) or -1 (leaving)
    step of the winding number along +z; inside where the winding number is > 0. Overlapping closed
    meshes therefore combine as a union, and the grid may cut through a mesh anywhere (region crops).
    counts=True returns the winding numbers themselves (int16): 0/1 only for a clean closed surface."""
    nz, ny, nx = shape
    o = np.asarray(origin, np.float64)
    T = verts[faces].astype(np.float64)
    nzs = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])[:, 2]
    keep = np.abs(nzs) > 1e-12
    T, sgn = T[keep], np.where(nzs[keep] < 0, 1, -1).astype(np.int16)
    # column-space bounding boxes (tiny jitter keeps column centres off shared edges / vertices)
    jit = np.array([1.37e-4, 2.71e-4]) * h
    xy = (T[:, :, :2] - o[:2] - jit) / h
    c0 = np.maximum(np.ceil(xy.min(1)).astype(np.int64), 0)
    c1 = np.minimum(np.floor(xy.max(1)).astype(np.int64), [nx - 1, ny - 1])
    span = c1 - c0 + 1
    ok = np.all(span > 0, 1)
    T, sgn, c0, span = T[ok], sgn[ok], c0[ok], span[ok]
    diff = np.zeros((ny, nx, nz + 1), np.int16)
    cnt = span[:, 0] * span[:, 1]
    order = np.argsort(cnt)
    T, sgn, c0, span, cnt = T[order], sgn[order], c0[order], span[order], cnt[order]
    s = 0
    while s < len(T):
        # batch triangles with similar candidate-column counts
        e = int(np.searchsorted(cnt, cnt[s] * 2, side="right"))
        e = max(e, s + 1)
        batch = slice(s, e)
        Kx, Ky = int(span[batch, 0].max()), int(span[batch, 1].max())
        step = max(1, max_pairs // (Kx * Ky))
        for b0 in range(s, e, step):
            b = slice(b0, min(e, b0 + step))
            t, sg, cc, sp = T[b], sgn[b], c0[b], span[b]
            gx, gy = np.meshgrid(np.arange(Kx), np.arange(Ky), indexing="ij")
            gx, gy = gx.ravel(), gy.ravel()
            valid = (gx[None] < sp[:, :1]) & (gy[None] < sp[:, 1:])
            ti, gi = np.nonzero(valid)
            cx = cc[ti, 0] + gx[gi]
            cy = cc[ti, 1] + gy[gi]
            px = o[0] + cx * h + jit[0]
            py = o[1] + cy * h + jit[1]
            A, B, C = t[ti, 0], t[ti, 1], t[ti, 2]
            d = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (C[:, 0] - A[:, 0]) * (B[:, 1] - A[:, 1])
            l1 = ((px - A[:, 0]) * (C[:, 1] - A[:, 1]) - (C[:, 0] - A[:, 0]) * (py - A[:, 1])) / d
            l2 = ((B[:, 0] - A[:, 0]) * (py - A[:, 1]) - (px - A[:, 0]) * (B[:, 1] - A[:, 1])) / d
            inside = (l1 >= 0) & (l2 >= 0) & (l1 + l2 <= 1)
            zc = A[:, 2] + l1 * (B[:, 2] - A[:, 2]) + l2 * (C[:, 2] - A[:, 2])
            kz = np.clip(np.ceil((zc - o[2]) / h), 0, nz).astype(np.int64)
            sel = inside
            np.add.at(diff, (cy[sel], cx[sel], kz[sel]), sg[ti[sel]])
        s = e
    w = np.cumsum(diff[:, :, :nz], axis=2, dtype=np.int16)
    if counts:
        return np.ascontiguousarray(w.transpose(2, 0, 1))
    return np.ascontiguousarray((w > 0).transpose(2, 0, 1))
