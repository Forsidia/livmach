"""Fast backends for winding-number rasterisation and distance transforms.

Backend (env LIVMACH_BACKEND = cuda | numba | numpy; default: the first that works):
  cuda   CuPy RawKernel, one GPU thread per triangle, atomic +-1 steps into a per-column diff array,
         cumulative sum along z on the GPU; GPU memory is handed back after every call
  numba  JIT-compiled, parallel over grid rows (each row owned by one thread: no races)
Distance transforms run on the CPU with the multithreaded `edt` package (see edt()).
  numpy  vectorised reference implementation (geometry.winding_raster), slowest

All return the same inside mask; see geometry.winding_raster for the definition.
"""
import os

import numpy as np

_BACKEND = None

_CUDA_SRC = r"""
extern "C" __global__
void winding(const double* T, const signed char* sgn, const int ntri,
             const double ox, const double oy, const double oz, const double h,
             const double jx, const double jy,
             const int nx, const int ny, const int nz, int* diff)
{
    int t = blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= ntri) return;
    const double* p = T + 9 * (long long)t;
    double ax = p[0], ay = p[1], az = p[2], bx = p[3], by = p[4], bz = p[5], cx = p[6], cy = p[7], cz = p[8];
    double d = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
    if (fabs(d) < 1e-18) return;
    double xmin = fmin(ax, fmin(bx, cx)), xmax = fmax(ax, fmax(bx, cx));
    double ymin = fmin(ay, fmin(by, cy)), ymax = fmax(ay, fmax(by, cy));
    int i0 = max(0, (int)ceil((xmin - ox - jx) / h)), i1 = min(nx - 1, (int)floor((xmax - ox - jx) / h));
    int k0 = max(0, (int)ceil((ymin - oy - jy) / h)), k1 = min(ny - 1, (int)floor((ymax - oy - jy) / h));
    int s = sgn[t];
    for (int j = k0; j <= k1; ++j) {
        double py = oy + j * h + jy;
        for (int i = i0; i <= i1; ++i) {
            double px = ox + i * h + jx;
            double l1 = ((px - ax) * (cy - ay) - (cx - ax) * (py - ay)) / d;
            double l2 = ((bx - ax) * (py - ay) - (px - ax) * (by - ay)) / d;
            if (l1 < 0 || l2 < 0 || l1 + l2 > 1) continue;
            double z = az + l1 * (bz - az) + l2 * (cz - az);
            int kz = (int)ceil((z - oz) / h);
            kz = kz < 0 ? 0 : (kz > nz ? nz : kz);
            atomicAdd(diff + ((long long)j * nx + i) * (nz + 1) + kz, s);
        }
    }
}
"""
_cuda_kernel = None


def backend():
    global _BACKEND
    if _BACKEND:
        return _BACKEND
    want = os.environ.get("LIVMACH_BACKEND", "").lower()
    order = [want] if want else ["cuda", "numba", "numpy"]
    for b in order:
        try:
            if b == "cuda":
                import cupy as cp
                cp.zeros(1).sum()
                _get_cuda_kernel()
            elif b == "numba":
                import numba  # noqa: F401
            elif b != "numpy":
                continue
            _BACKEND = b
            return b
        except Exception:
            continue
    _BACKEND = "numpy"
    return _BACKEND


def _get_cuda_kernel():
    global _cuda_kernel
    if _cuda_kernel is None:
        import cupy as cp
        _cuda_kernel = cp.RawKernel(_CUDA_SRC, "winding")
    return _cuda_kernel


def _prep(verts, faces):
    T = verts[faces].astype(np.float64)
    nzs = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])[:, 2]
    keep = np.abs(nzs) > 1e-12
    return np.ascontiguousarray(T[keep]), np.where(nzs[keep] < 0, 1, -1).astype(np.int8)


def _jitter(h):
    return 1.37e-4 * h, 2.71e-4 * h


# ---------------------------------------------------------------------------- CUDA
def _winding_cuda(verts, faces, origin, h, shape, budget_bytes=2.5e9):
    """Rays along z per (y, x) column. The grid is done in y slabs of at most budget_bytes of GPU memory
    (~13 bytes per voxel: int32 crossings, int64 running sum, bool), so large regions (head to pelvis at
    0.5 mm, ~1e9 voxels) fit an 8-12 GB card."""
    import cupy as cp
    nz, ny, nx = shape
    T, sgn = _prep(verts, faces)
    if len(T) == 0:
        return np.zeros(shape, bool)
    jx, jy = _jitter(h)
    dT, dS = cp.asarray(T), cp.asarray(sgn)
    k = _get_cuda_kernel()
    n = len(T)
    out = np.zeros(shape, bool)
    rows = int(max(1, min(ny, budget_bytes // (13 * nx * (nz + 1)))))
    try:
        for j0 in range(0, ny, rows):
            j1 = min(ny, j0 + rows)
            diff = cp.zeros((j1 - j0, nx, nz + 1), cp.int32)
            k(((n + 255) // 256,), (256,), (dT, dS, np.int32(n), np.float64(origin[0]),
                                           np.float64(origin[1] + j0 * h), np.float64(origin[2]), np.float64(h),
                                           np.float64(jx), np.float64(jy), np.int32(nx), np.int32(j1 - j0),
                                           np.int32(nz), diff))
            w = cp.cumsum(diff[:, :, :nz], axis=2) > 0
            del diff
            out[:, j0:j1, :] = cp.asnumpy(w).transpose(2, 0, 1)
            del w
        return out
    finally:
        _free_gpu()


def _free_gpu():
    """Hand cached CuPy blocks back to the driver, so GPU memory drops as soon as a call ends."""
    import cupy as cp
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


# ---------------------------------------------------------------------------- numba
_numba_fn = None


def _get_numba():
    global _numba_fn
    if _numba_fn is not None:
        return _numba_fn
    import numba as nb

    @nb.njit(parallel=True, cache=True)
    def run(T, sgn, row_ptr, row_tri, ox, oy, oz, h, jx, jy, nx, ny, nz, diff):
        for j in nb.prange(ny):
            py = oy + j * h + jy
            for q in range(row_ptr[j], row_ptr[j + 1]):
                t = row_tri[q]
                ax, ay, az = T[t, 0, 0], T[t, 0, 1], T[t, 0, 2]
                bx, by, bz = T[t, 1, 0], T[t, 1, 1], T[t, 1, 2]
                cx, cy, cz = T[t, 2, 0], T[t, 2, 1], T[t, 2, 2]
                d = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
                if abs(d) < 1e-18:
                    continue
                xmin = min(ax, bx, cx)
                xmax = max(ax, bx, cx)
                i0 = max(0, int(np.ceil((xmin - ox - jx) / h)))
                i1 = min(nx - 1, int(np.floor((xmax - ox - jx) / h)))
                for i in range(i0, i1 + 1):
                    px = ox + i * h + jx
                    l1 = ((px - ax) * (cy - ay) - (cx - ax) * (py - ay)) / d
                    l2 = ((bx - ax) * (py - ay) - (px - ax) * (by - ay)) / d
                    if l1 < 0 or l2 < 0 or l1 + l2 > 1:
                        continue
                    z = az + l1 * (bz - az) + l2 * (cz - az)
                    kz = int(np.ceil((z - oz) / h))
                    kz = 0 if kz < 0 else (nz if kz > nz else kz)
                    diff[j, i, kz] += sgn[t]

    _numba_fn = run
    return run


def _winding_numba(verts, faces, origin, h, shape):
    nz, ny, nx = shape
    T, sgn = _prep(verts, faces)
    if len(T) == 0:
        return np.zeros(shape, bool)
    jx, jy = _jitter(h)
    y = T[:, :, 1]
    j0 = np.clip(np.ceil((y.min(1) - origin[1] - jy) / h), 0, ny).astype(np.int64)
    j1 = np.clip(np.floor((y.max(1) - origin[1] - jy) / h), -1, ny - 1).astype(np.int64)
    cnt = np.maximum(j1 - j0 + 1, 0)
    tri = np.repeat(np.arange(len(T)), cnt)
    rows = np.repeat(j0, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    order = np.argsort(rows, kind="stable")
    row_tri = tri[order]
    row_ptr = np.zeros(ny + 1, np.int64)
    np.cumsum(np.bincount(rows, minlength=ny), out=row_ptr[1:])
    diff = np.zeros((ny, nx, nz + 1), np.int16)
    _get_numba()(T.reshape(-1, 3, 3), sgn, row_ptr, row_tri, float(origin[0]), float(origin[1]), float(origin[2]),
                 float(h), jx, jy, nx, ny, nz, diff)
    w = np.cumsum(diff[:, :, :nz], axis=2, dtype=np.int16) > 0
    return np.ascontiguousarray(w.transpose(2, 0, 1))


# ---------------------------------------------------------------------------- public
def winding_raster(verts, faces, origin, h, shape):
    b = backend()
    if b == "cuda":
        try:
            return _winding_cuda(verts, faces, origin, h, shape)
        except Exception as e:          # e.g. out of GPU memory: fall through to the CPU
            print(f"[raster] CUDA failed ({type(e).__name__}: {e}); using CPU")
    if b in ("cuda", "numba"):
        try:
            return _winding_numba(verts, faces, origin, h, shape)
        except ImportError:
            pass
    from .geometry import winding_raster as ref
    return ref(verts, faces, origin, h, shape)


def edt(mask, h=1.0, max_mm=None):
    """Euclidean distance (mm) from every inside voxel to the nearest outside voxel.
    Always on the CPU: the multithreaded `edt` package does ~300 M voxels in ~2 s, while CuPy's GPU EDT pads
    to a cube of the largest grid side (a 1000 x 600 slab costs ~10 GB of GPU memory).
    max_mm is accepted for API stability (callers only need distances up to it)."""
    try:
        import edt as _edt              # multithreaded exact EDT (seung-lab), ~10x scipy
        d = _edt.edt(np.ascontiguousarray(mask), parallel=max(1, (os.cpu_count() or 2) - 2))
    except ImportError:
        from scipy import ndimage
        d = ndimage.distance_transform_edt(mask)
    return d.astype(np.float32) * h


# ---------------------------------------------------------------------------- partial-volume fractions
_numba_frac = None


def iter_block_fractions(lab, ss, labels):
    """(label, fraction map) one label at a time: memory for one map instead of all of them."""
    b = backend()
    if b == "cuda":
        try:
            import cupy as cp
            nz, ny, nx = (s // ss for s in lab.shape)
            try:
                g = cp.asarray(lab[:nz * ss, :ny * ss, :nx * ss]).reshape(nz, ss, ny, ss, nx, ss)
                for t in labels:
                    yield t, cp.asnumpy((g == t).sum(axis=(1, 3, 5), dtype=cp.uint16).astype(cp.float32) / ss ** 3)
                return
            finally:
                _free_gpu()
        except Exception as e:                          # e.g. out of GPU memory: per label on the CPU
            print(f"[raster] CUDA fractions failed ({type(e).__name__}); using CPU")
    for t in labels:
        yield t, block_fractions(lab, ss, [t], _cpu=True)[t]


def block_fractions(lab, ss, labels, _cpu=False):
    """Fraction of each label inside every ss^3 block of `lab` [z,y,x] -> {label: float32 [z/ss, y/ss, x/ss]}."""
    nz, ny, nx = (s // ss for s in lab.shape)
    b = backend() if not _cpu else ("numba" if backend() in ("cuda", "numba") else backend())
    if b == "cuda":
        try:
            import cupy as cp
            try:
                g = cp.asarray(lab).reshape(nz, ss, ny, ss, nx, ss)
                out = {}
                for t in labels:
                    out[t] = cp.asnumpy((g == t).sum(axis=(1, 3, 5), dtype=cp.uint16).astype(cp.float32) / ss ** 3)
                return out
            finally:
                _free_gpu()
        except Exception as e:
            print(f"[raster] CUDA fractions failed ({type(e).__name__}); using CPU")
    if b in ("cuda", "numba"):
        try:
            import numba as nb
            global _numba_frac
            if _numba_frac is None:
                @nb.njit(parallel=True, cache=True)
                def run(lab, ss, lut, counts):
                    for k in nb.prange(counts.shape[1]):
                        for zz in range(ss):
                            for j in range(lab.shape[1]):
                                for i in range(lab.shape[2]):
                                    c = lut[lab[k * ss + zz, j, i]]
                                    if c >= 0:
                                        counts[c, k, j // ss, i // ss] += 1
                _numba_frac = run
            lut = np.full(256, -1, np.int64)
            for n, t in enumerate(labels):
                lut[t] = n
            counts = np.zeros((len(labels), nz, ny, nx), np.uint16)
            _numba_frac(np.ascontiguousarray(lab[:nz * ss, :ny * ss, :nx * ss]), ss, lut, counts)
            return {t: counts[n].astype(np.float32) / ss ** 3 for n, t in enumerate(labels)}
        except ImportError:
            pass
    return {t: (lab == t).reshape(nz, ss, ny, ss, nx, ss).mean(axis=(1, 3, 5), dtype=np.float32) for t in labels}
