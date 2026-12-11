"""Fast CT backend: polychromatic slice-by-slice CT simulation + FBP, on the GPU (CuPy) or CPU (Numba).

The alternative to XCIST (xcist_sim.py), with the same interface (run_axial_series) and the same XCIST
.cfg files, so a config can switch with "backend": "fast" | "xcist". It reads the protocol, scanner,
recon and physics settings it models from those files and ignores the rest.

Model, per axial slice (z resolution = slice interval, box slice profile):
  1. materials -> basis images. Each material's mu(E) is written as a combination of B <= 4 basis
     functions (weighted SVD over the detected spectrum), so B images are projected instead of one per
     material. Error of the fit is logged (typically < 0.1 %).
  2. parallel-beam ray-driven (Joseph) projection of the basis images, views over 360 deg
     (a fan-beam scanner rebinned to parallel rays; no cone beam, no scatter).
  3. polychromatic transmission: tube spectrum (XCIST tungsten tables) through the flat filter and
     the bowtie (by fan angle of the ray), energy-integrating detector (Lumex, efficiency by depth,
     graphite prefilter), `physics.energyCount` energy bins.
  4. noise: quantum (Gaussian with the energy-integrating variance sum N E^2, flux from mA, rotation
     time, views and the detector aperture) + electronic (scanner.eNoise / scanner.detectionGain).
     Optional angular tube current modulation (protocol.tubeCurrentModulation = "angular"): dose-neutral
     mA per view ~ sqrt(attenuation of its thickest ray), as clinical AEC does for lateral views.
  5. -log, water beam-hardening correction per detector channel (as on clinical scanners), so water
     reads flat; bone and iodine keep their (smaller) residual beam hardening.
  6. FBP: Ram-Lak filter with the kernel's window (soft / standard / bone), cut off at the recon pixel's or
     the detector's Nyquist frequency (whichever is lower), pixel-driven backprojection.

Output: mu (1/mm) volume [z, y, x] on the recon grid, same conventions as xcist_sim:
pixel j centred at (j - (M-1)/2) * fov / M, rows = +y (posterior), cols = +x (left), slices increasing z.

Backend: env CTSIM_FASTCT_BACKEND = cuda | numba (default: cuda if CuPy sees a GPU, else numba).
GPU memory is released after each scan.
"""
import math
import os
import time
import types

import numpy as np

from . import xray
from .phantom import VoxelPhantom
from .xcist_sim import plan_segments

# ---------------------------------------------------------------------------------------------- config

DEFAULTS = {
    "protocol": dict(viewsPerRotation=984, viewCount=984, rotationTime=1.0, mA=200,
                     spectrumFilename="tungsten_tar7.0_120_filt.dat", bowtie="large.txt", flatFilter=["Al", 3.0]),
    "scanner": dict(sid=540.0, sdd=950.0, detectorColSize=1.0, detectorRowSize=1.0,
                    detectorColFillFraction=0.9, detectorRowFillFraction=0.9, detectorPrefilter=["graphite", 1.0],
                    detectorMaterial="Lumex", detectorDepth=3.0, eNoise=5000.0, detectionGain=15.0),
    "recon": dict(fov=400.0, imageSize=512, kernelType="standard", sliceThickness=1.0),
    "physics": dict(energyCount=16, enableQuantumNoise=1, enableElectronicNoise=1),
}


def read_cfg(cfg_files, overrides=None):
    """XCIST .cfg files (python assignments like `protocol.mA = 200`) -> {section: SimpleNamespace}."""
    ns = {k: types.SimpleNamespace(**v) for k, v in DEFAULTS.items()}
    for sect in ("system", "phantom"):
        ns[sect] = types.SimpleNamespace()
    for f in cfg_files:
        with open(f) as fh:
            exec(compile(fh.read(), f, "exec"), {"__builtins__": {}}, ns)   # trusted local config files
    for k, v in (overrides or {}).items():
        sect, key = k.split(".", 1)
        setattr(ns.setdefault(sect, types.SimpleNamespace()), key, v)
    return ns


# ---------------------------------------------------------------------------------------------- kernels

_CUDA_SRC = r"""
extern "C" __global__
void fp(const float* img, const int nz, const int B, const int ny, const int nx, const float dx, const float dy,
        const float* cs, const float* sn, const int nv, const int nu, const float du, float* out)
{
    long long t = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    long long tot = (long long)nz * nv * nu;
    if (t >= tot) return;
    int u = t % nu; int v = (t / nu) % nv; int z = t / ((long long)nu * nv);
    float uc = (u - 0.5f * (nu - 1)) * du, c = cs[v], s = sn[v];
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const float* im = img + (long long)z * B * ny * nx;
    float scale;
    if (fabsf(c) >= fabsf(s)) {
        for (int j = 0; j < ny; j++) {
            float y = (j - 0.5f * (ny - 1)) * dy;
            float x = uc * c - (y - uc * s) / c * s;
            float fx = x / dx + 0.5f * (nx - 1);
            int i0 = (int)floorf(fx); float w = fx - i0;
            if (i0 < -1 || i0 >= nx) continue;
            for (int b = 0; b < B; b++) {
                const float* r = im + ((long long)b * ny + j) * nx;
                float a0 = (i0 >= 0) ? r[i0] : 0.f, a1 = (i0 + 1 < nx) ? r[i0 + 1] : 0.f;
                acc[b] += a0 + w * (a1 - a0);
            }
        }
        scale = dy / fabsf(c);
    } else {
        for (int i = 0; i < nx; i++) {
            float x = (i - 0.5f * (nx - 1)) * dx;
            float y = uc * s + (uc * c - x) / s * c;
            float fy = y / dy + 0.5f * (ny - 1);
            int j0 = (int)floorf(fy); float w = fy - j0;
            if (j0 < -1 || j0 >= ny) continue;
            for (int b = 0; b < B; b++) {
                const float* col = im + (long long)b * ny * nx + i;
                float a0 = (j0 >= 0) ? col[(long long)j0 * nx] : 0.f, a1 = (j0 + 1 < ny) ? col[(long long)(j0 + 1) * nx] : 0.f;
                acc[b] += a0 + w * (a1 - a0);
            }
        }
        scale = dx / fabsf(s);
    }
    float* o = out + (((long long)z * nv + v) * B) * nu + u;
    for (int b = 0; b < B; b++) o[(long long)b * nu] = acc[b] * scale;
}

extern "C" __global__
void bp(const float* q, const int nz, const int nv, const int nu, const float du,
        const float* cs, const float* sn, const int M, const float px, const float scale, float* out)
{
    long long t = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    long long tot = (long long)nz * M * M;
    if (t >= tot) return;
    int i = t % M; int j = (t / M) % M; int z = t / ((long long)M * M);
    float x = (i - 0.5f * (M - 1)) * px, y = (j - 0.5f * (M - 1)) * px;
    const float* qz = q + (long long)z * nv * nu;
    float acc = 0.f;
    for (int v = 0; v < nv; v++) {
        float fu = (x * cs[v] + y * sn[v]) / du + 0.5f * (nu - 1);
        int k = (int)floorf(fu); float w = fu - k;
        if (k < 0 || k + 1 >= nu) continue;
        const float* r = qz + (long long)v * nu;
        acc += r[k] + w * (r[k + 1] - r[k]);
    }
    out[t] = acc * scale;
}

extern "C" __global__
void conv(const float* p, const int rows, const int nu, const float* g, const int npad, float* q)
{
    long long t = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= (long long)rows * nu) return;
    int j = t % nu;
    const float* r = p + (t / nu) * nu;
    float acc = 0.f;
    for (int k = 0; k < nu; k++) {
        int l = j - k; if (l < 0) l += npad;
        acc += r[k] * g[l];
    }
    q[t] = acc;
}
"""


def _numba_kernels():
    import numba

    @numba.njit(parallel=True, fastmath=True, cache=True)
    def fp(img, dx, dy, cs, sn, nu, du):
        nz, B, ny, nx = img.shape
        nv = cs.shape[0]
        out = np.zeros((nz, nv, B, nu), np.float32)
        for zv in numba.prange(nz * nv):
            z, v = zv // nv, zv % nv
            c, s = cs[v], sn[v]
            for u in range(nu):
                uc = (u - 0.5 * (nu - 1)) * du
                if abs(c) >= abs(s):
                    for j in range(ny):
                        y = (j - 0.5 * (ny - 1)) * dy
                        fx = (uc * c - (y - uc * s) / c * s) / dx + 0.5 * (nx - 1)
                        i0 = int(math.floor(fx)); w = fx - i0
                        if i0 < -1 or i0 >= nx:
                            continue
                        for b in range(B):
                            a0 = img[z, b, j, i0] if i0 >= 0 else 0.0
                            a1 = img[z, b, j, i0 + 1] if i0 + 1 < nx else 0.0
                            out[z, v, b, u] += a0 + w * (a1 - a0)
                    sc = dy / abs(c)
                else:
                    for i in range(nx):
                        x = (i - 0.5 * (nx - 1)) * dx
                        fy = (uc * s + (uc * c - x) / s * c) / dy + 0.5 * (ny - 1)
                        j0 = int(math.floor(fy)); w = fy - j0
                        if j0 < -1 or j0 >= ny:
                            continue
                        for b in range(B):
                            a0 = img[z, b, j0, i] if j0 >= 0 else 0.0
                            a1 = img[z, b, j0 + 1, i] if j0 + 1 < ny else 0.0
                            out[z, v, b, u] += a0 + w * (a1 - a0)
                    sc = dx / abs(s)
                for b in range(B):
                    out[z, v, b, u] *= sc
        return out

    @numba.njit(parallel=True, fastmath=True, cache=True)
    def bp(q, du, cs, sn, M, px, scale):
        nz, nv, nu = q.shape
        out = np.zeros((nz, M, M), np.float32)
        for zj in numba.prange(nz * M):
            z, j = zj // M, zj % M
            y = (j - 0.5 * (M - 1)) * px
            for i in range(M):
                x = (i - 0.5 * (M - 1)) * px
                acc = 0.0
                for v in range(nv):
                    fu = (x * cs[v] + y * sn[v]) / du + 0.5 * (nu - 1)
                    k = int(math.floor(fu)); w = fu - k
                    if k < 0 or k + 1 >= nu:
                        continue
                    acc += q[z, v, k] + w * (q[z, v, k + 1] - q[z, v, k])
                out[z, j, i] = acc * scale
        return out

    return fp, bp


class _Engine:
    """Array module + projector/backprojector for one backend."""

    def __init__(self, backend=None):
        backend = (backend or os.environ.get("CTSIM_FASTCT_BACKEND", "")).lower() or None
        self.name = None
        if backend in (None, "cuda"):
            try:
                import cupy as cp
                if cp.cuda.runtime.getDeviceCount() > 0:
                    mod = cp.RawModule(code=_CUDA_SRC)
                    self.xp, self.name = cp, "cuda"
                    self._fp, self._bp, self._conv = (mod.get_function(k) for k in ("fp", "bp", "conv"))
            except Exception as e:
                if backend == "cuda":
                    raise RuntimeError(f"CUDA backend unavailable: {e}")
        if self.name is None:
            self.xp = np
            self._nfp, self._nbp = _numba_kernels()
            self.name = "numba"

    def asarray(self, a):
        return self.xp.asarray(a, dtype=self.xp.float32)

    def get(self, a):
        return a.get() if self.name == "cuda" else a

    def project(self, img, dx, dy, cs, sn, nu, du):
        if self.name == "numba":
            return self._nfp(img, np.float32(dx), np.float32(dy), cs, sn, nu, np.float32(du))
        xp = self.xp
        nz, B, ny, nx = img.shape
        out = xp.empty((nz, len(cs), B, nu), xp.float32)
        n = nz * len(cs) * nu
        self._fp(((n + 255) // 256,), (256,), (img, np.int32(nz), np.int32(B), np.int32(ny), np.int32(nx),
                                               np.float32(dx), np.float32(dy), cs, sn, np.int32(len(cs)),
                                               np.int32(nu), np.float32(du), out))
        return out

    def filter(self, p, g, T):
        """Ramp filtering along the last axis: linear convolution with kernel g (circular, length npad).
        CPU: GEMM with the Toeplitz matrix T; GPU: own kernel (CuPy's cuFFT / cuBLAS need not be present)."""
        nu = p.shape[-1]
        if self.name == "numba":
            return (p.reshape(-1, nu) @ T).reshape(p.shape)
        p = self.xp.ascontiguousarray(p, dtype=self.xp.float32)
        q = self.xp.empty_like(p)
        n = p.size
        self._conv(((n + 255) // 256,), (256,), (p, np.int32(n // nu), np.int32(nu),
                                                 g, np.int32(g.size), q))
        return q

    def backproject(self, q, du, cs, sn, M, px, scale):
        if self.name == "numba":
            return self._nbp(q, np.float32(du), cs, sn, M, np.float32(px), np.float32(scale))
        xp = self.xp
        nz, nv, nu = q.shape
        out = xp.empty((nz, M, M), xp.float32)
        n = nz * M * M
        self._bp(((n + 255) // 256,), (256,), (q, np.int32(nz), np.int32(nv), np.int32(nu), np.float32(du), cs, sn,
                                               np.int32(M), np.float32(px), np.float32(scale), out))
        return out

    def free(self):
        if self.name == "cuda":
            self.xp.get_default_memory_pool().free_all_blocks()
            self.xp.get_default_pinned_memory_pool().free_all_blocks()


# ---------------------------------------------------------------------------------------------- physics

def _ramp(nu, du, px, kernel, det_iso=None):
    """Frequency response of the Ram-Lak filter (Kak & Slaney spatial form) with the kernel's window.
    The window ends at the recon pixel's Nyquist frequency 1/(2 px), but never beyond the detector's
    1/(2 det_iso) (det_iso: detector cell at the isocentre): a small FOV with fine pixels then gets finer
    pixels, not noise the detector could never resolve."""
    n = 1 << int(math.ceil(math.log2(2 * nu)))
    k = np.arange(n)
    k = np.where(k > n // 2, k - n, k)
    h = np.zeros(n)
    h[0] = 1.0 / (4 * du * du)
    odd = (k % 2) == 1
    h[odd] = -1.0 / (np.pi * k[odd] * du) ** 2
    H = np.real(np.fft.rfft(h)) * du
    fc = 1 / (2 * px)
    if det_iso:
        fc = min(fc, 1 / (2 * det_iso))
    f = np.fft.rfftfreq(n, du) / fc                # frequency / cut-off
    kernel = (kernel or "standard").lower()
    if kernel in ("bone", "sharp", "ramlak"):
        win = np.sinc(f / 2)                        # Shepp-Logan
    elif kernel in ("soft", "smooth"):
        win = 0.5 * (1 + np.cos(np.pi * np.minimum(f / 0.8, 1)))   # Hann, cut at 0.8 Nyquist
    else:
        win = np.cos(np.pi / 2 * np.minimum(f, 1))  # cosine ("standard")
    win[f > 1] = 0
    return n, (H * win).astype(np.float32)


class Physics:
    """Spectrum, filters, detector and noise model of one scan, in `energyCount` energy bins."""

    def __init__(self, cfg, u, du, slice_mm, materials, search_paths, log=print):
        P, S, Ph = cfg["protocol"], cfg["scanner"], cfg["physics"]
        E = xray.energies().astype(np.float64)
        spec, self.kvp = xray.spectrum(P.spectrumFilename)
        mu = lambda name: xray.mu_per_mm(name, search_paths)
        att = np.zeros_like(E)
        ff = getattr(P, "flatFilter", None) or []
        for i in range(0, len(ff), 2):
            att += mu(ff[i]) * float(ff[i + 1])
        spec = spec * np.exp(-att)
        # detector: prefilter + absorption efficiency of the scintillator depth
        pre = getattr(S, "detectorPrefilter", None) or []
        eta = np.ones_like(E)
        for i in range(0, len(pre), 2):
            eta *= np.exp(-mu(pre[i]) * float(pre[i + 1]))
        eta *= 1 - np.exp(-mu(S.detectorMaterial) * float(S.detectorDepth))
        # photons per ray and view: fluence at 1 m -> iso aperture du x slice, mAs per view
        mas_view = float(P.mA) * float(P.rotationTime) / float(P.viewsPerRotation)
        fill = float(S.detectorColFillFraction) * float(S.detectorRowFillFraction)
        flux = 0.01 * (1000.0 / float(S.sid)) ** 2 * du * slice_mm * fill * mas_view
        n0 = spec * flux                                       # photons / ray / keV bin, before the bowtie
        # bowtie by fan angle of each parallel ray (distance u from the isocentre)
        bt = xray.bowtie(getattr(P, "bowtie", None))
        n0u = np.repeat(n0[None, :], len(u), 0)
        if bt is not None:
            ang = np.arcsin(np.clip(u / float(S.sid), -1, 1))
            tb = np.zeros((len(u), len(E)))
            for k, m in enumerate(xray.BOWTIE_MATERIALS):
                th = np.interp(ang, bt[0], bt[1][:, k])
                if th.any():
                    tb += th[:, None] * mu(m)[None, :]
            n0u *= np.exp(-tb)
        det = n0u * eta[None, :]                              # detected photons [u, E]
        # energy bins: equal shares of the signal behind ~200 mm of water at the centre channel
        mu_w = mu("water")
        ref = det[len(u) // 2] * E * np.exp(-mu_w * 200.0)
        cdf = np.cumsum(ref) / ref.sum()
        nE = int(getattr(Ph, "energyCount", 16) or 16)
        edges = np.searchsorted(cdf, np.linspace(0, 1, nE + 1)[1:-1])
        bins = np.split(np.arange(len(E)), edges)
        bins = [b for b in bins if len(b) and ref[b].sum() > 0]
        self.w_sig = np.stack([(det[:, b] * E[b]).sum(1) for b in bins], 1)          # [u, e] signal (keV)
        self.w_var = np.stack([(det[:, b] * E[b] ** 2).sum(1) for b in bins], 1)     # [u, e] variance (keV^2)
        wgt = [ref[b] / ref[b].sum() for b in bins]
        self.mu_bin = lambda m: np.array([(m[b] * w).sum() for b, w in zip(bins, wgt)])
        self.E_bin = np.array([(E[b] * w).sum() for b, w in zip(bins, wgt)])
        self.air = self.w_sig.sum(1)
        n_cells = (du / (float(S.detectorColSize) * S.sid / S.sdd)) * (slice_mm / (float(S.detectorRowSize) * S.sid / S.sdd))
        self.sigma_e = float(S.eNoise) / float(S.detectionGain) * math.sqrt(max(n_cells, 1e-6))
        self.quantum = bool(int(getattr(Ph, "enableQuantumNoise", 1)))
        self.electronic = bool(int(getattr(Ph, "enableElectronicNoise", 1)))
        self.photons_centre = float(n0u[len(u) // 2].sum())
        # tube current modulation (fast backend only; XCIST ignores the key): "angular" = dose-neutral mA per
        # view proportional to sqrt(attenuation of the view's thickest ray), like the angular part of AEC
        self.tcm = str(getattr(P, "tubeCurrentModulation", "none") or "none").lower()
        # material basis: mu_m(E_bin) ~= sum_b C[m, b] A[b, E_bin]
        self.materials = list(materials)
        MU = np.stack([self.mu_bin(mu(m)) for m in self.materials])                   # [M, e]
        sw = np.sqrt(np.array([ref[b].sum() for b in bins]) / ref.sum())
        if len(self.materials) <= 4:
            self.C, self.A = np.eye(len(self.materials)), MU
        else:
            Uu, s, Vt = np.linalg.svd(MU * sw[None, :], full_matrices=False)
            B = int(min(4, max(2, (s > 1e-4 * s[0]).sum())))
            self.C = Uu[:, :B] * s[:B]
            self.A = Vt[:B] / sw[None, :]
        self.fit_err = float(np.max(np.abs(self.C @ self.A - MU) / np.maximum(MU, 1e-9)))
        # water beam-hardening correction, per channel: p -> equivalent water length * mu_ref
        mw = self.mu_bin(mu_w)
        L = np.linspace(0, 700, 701)
        pw = -np.log((self.w_sig[:, None, :] * np.exp(-mw[None, None, :] * L[None, :, None])).sum(2) / self.air[:, None])
        self.mu_ref = float(pw[len(u) // 2, 200] / L[200])                             # effective mu of water at 200 mm
        self.pmax = float(pw[:, -1].min())
        K = 2048
        self.dp = self.pmax / (K - 1)
        pg = np.arange(K) * self.dp
        self.bhc = np.stack([np.interp(pg, pw[i], L) for i in range(len(u))]) * self.mu_ref   # [u, K]
        log(f"[fastct] {self.kvp} kVp, {len(bins)} energy bins ({self.E_bin[0]:.0f}..{self.E_bin[-1]:.0f} keV), "
            f"{self.photons_centre:.3g} photons/ray/view at the centre, mu_water,ref {self.mu_ref:.5f}/mm; "
            f"{len(self.materials)} materials -> {self.A.shape[0]} basis images (fit error {100 * self.fit_err:.3f} %)")

    def sinogram(self, xp, P, rng):
        """Line integrals of the basis images P [z, v, B, u] -> corrected projections p [z, v, u]."""
        A = xp.asarray(self.A, xp.float32)
        ws = xp.asarray(self.w_sig.T, xp.float32)        # [e, u]
        wv = xp.asarray(self.w_var.T, xp.float32)
        sig = xp.zeros(P.shape[:2] + P.shape[3:], xp.float32)
        var = xp.zeros_like(sig) if self.quantum else None
        for e in range(A.shape[1]):
            line = P[:, :, 0] * A[0, e]
            for b in range(1, A.shape[0]):
                line += P[:, :, b] * A[b, e]
            t = xp.exp(-line)
            sig += ws[e] * t
            if var is not None:
                var += wv[e] * t
        air = xp.asarray(self.air, xp.float32)
        m = None
        if self.tcm == "angular":
            # mA factor per (slice, view): sqrt of the transmission ratio of the view's thickest ray, mean 1
            a = -xp.log(xp.maximum(sig, 1e-6 * air.min()) / air).max(axis=2)          # [z, v]
            m = xp.exp(0.5 * (a - a.mean(axis=1, keepdims=True)))
            m = xp.clip(m / m.mean(axis=1, keepdims=True), 0.4, 2.5)
            m = (m / m.mean(axis=1, keepdims=True))[:, :, None].astype(xp.float32)
        noise = var if var is not None else xp.zeros_like(sig)
        if m is not None:                      # signal scales with m: relative quantum variance 1/m, electronic 1/m^2
            noise = noise / m
        if self.electronic:
            noise = noise + (self.sigma_e ** 2 if m is None else self.sigma_e ** 2 / (m * m))
        if self.quantum or self.electronic:
            sig += xp.sqrt(noise) * rng.standard_normal(sig.shape, dtype=xp.float32)
        p = -xp.log(xp.maximum(sig, 1e-3 * air.min()) / air)
        # water beam-hardening correction (linear interpolation in the per-channel table)
        K = self.bhc.shape[1]
        tab = xp.asarray(self.bhc, xp.float32)
        f = xp.clip(p / self.dp, 0, K - 1.001)
        k0 = f.astype(xp.int32)
        w = f - k0.astype(xp.float32)
        base = (xp.arange(p.shape[-1], dtype=xp.int32) * K)[None, None, :]
        flat = tab.ravel()
        lo = flat[base + k0]
        hi = flat[base + k0 + 1]
        out = lo + w * (hi - lo)
        over = p > self.pmax                               # beyond 700 mm of water: extrapolate linearly
        return xp.where(over, out + (p - self.pmax) * self.mu_ref, out).astype(xp.float32)


# ---------------------------------------------------------------------------------------------- scan

def _slice_weights(ph, z_slices, thickness):
    """Box slice profile: weight of each phantom plane k in each output slice (overlap / thickness)."""
    dz = ph.spacing[0]
    zc = ph.axis_coords(0)
    W = np.zeros((len(z_slices), len(zc)), np.float32)
    for s, z in enumerate(z_slices):
        lo, hi = z - thickness / 2, z + thickness / 2
        ov = np.clip(np.minimum(hi, zc + dz / 2) - np.maximum(lo, zc - dz / 2), 0, None)
        W[s] = ov / thickness
    return W


def _basis_chunk(ph, C, W, out):
    """Basis images of a chunk of output slices: out[s, b] = sum_m C[m,b] sum_k W[s,k] f_m[k]."""
    out[:] = 0
    for mi, m in enumerate(ph.maps):
        (z0, y0, x0), (z1, y1, x1) = m.start, m.stop
        w = W[:, z0:z1]
        if not w.any():
            continue
        img = np.tensordot(w, m.data, axes=(1, 0))         # [s, y, x] of this material
        for b in range(C.shape[1]):
            if C[mi, b] != 0:
                out[:, b, y0:y1, x0:x1] += np.float32(C[mi, b]) * img


def run_axial_series(phantom_json, cfg_files, work_dir, z_min, z_max, slices_per_segment, slice_interval,
                     overrides=None, search_paths=(), keep_raw=False, seed=None, log=print, backend=None):
    """Simulate + reconstruct; returns (mu volume [z,y,x] in 1/mm, z positions (mm), info dict).
    Same signature and output as xcist_sim.run_axial_series (work_dir and keep_raw are unused)."""
    t0 = time.time()
    cfg = read_cfg(cfg_files, overrides)
    P, R = cfg["protocol"], cfg["recon"]
    seg_centres, z_slices = plan_segments(z_min, z_max, slices_per_segment, slice_interval)
    ph = VoxelPhantom.load_xcist(phantom_json)
    search = list(search_paths) + [os.path.join(os.path.dirname(os.path.abspath(phantom_json)), "materials")]
    dz, dy, dx = ph.spacing
    nz, ny, nx = ph.shape
    fov, M = float(R.fov), int(R.imageSize)
    px = fov / M
    du = float(min(px, dx, dy))
    half_diag = 0.5 * math.hypot(nx * dx, ny * dy)
    nu = int(math.ceil(2 * half_diag / du)) + 4
    nu += nu % 2
    u = (np.arange(nu) - (nu - 1) / 2) * du
    nv = int(P.viewCount)
    theta = 2 * np.pi * np.arange(nv) / nv
    eng = _Engine(backend)
    xp = eng.xp
    names = sorted(set(ph.materials()))
    phys = Physics(cfg, u, du, float(slice_interval), names, search, log=log)
    C = np.zeros((len(ph.maps), phys.A.shape[0]))
    for i, m in enumerate(ph.maps):
        C[i] = phys.C[names.index(m.material)]
    W = _slice_weights(ph, z_slices, float(slice_interval))
    S = cfg["scanner"]
    det_iso = float(S.detectorColSize) * float(S.sid) / float(S.sdd)
    n_pad, H = _ramp(nu, du, px, getattr(R, "kernelType", "standard"), det_iso)
    g = np.fft.irfft(H, n=n_pad)                                   # filter kernel in space (circular)
    lag = np.arange(nu)[None, :] - np.arange(nu)[:, None]          # out - in
    T = g[lag % n_pad].astype(np.float32)                          # q = p @ T (linear convolution as GEMM:
                                                                   # needs only cuBLAS / BLAS, no FFT library)
    cs, sn = eng.asarray(np.cos(theta)), eng.asarray(np.sin(theta))
    gx = eng.asarray(g)
    rng = xp.random.default_rng(seed)
    B = phys.A.shape[0]
    # slices per chunk: keep the sinogram chunk ~ 1.5 GB
    chunk = int(max(1, min(len(z_slices), 1.5e9 / (nv * nu * (B + 6) * 4))))
    log(f"[fastct] {eng.name}: phantom {nx}x{ny}x{nz} @ {dx:g} mm, {len(z_slices)} slices x {slice_interval:g} mm, "
        f"{nv} views x {nu} rays ({du:.3f} mm), recon {M}x{M} @ {px:.3f} mm, kernel {R.kernelType}")
    vol = np.zeros((len(z_slices), M, M), np.float32)
    basis = np.zeros((chunk, B, ny, nx), np.float32)
    t_sim = t_rec = 0.0
    try:
        for s0 in range(0, len(z_slices), chunk):
            s1 = min(len(z_slices), s0 + chunk)
            ta = time.time()
            _basis_chunk(ph, C, W[s0:s1], basis[:s1 - s0])
            img = eng.asarray(basis[:s1 - s0])
            Pb = eng.project(img, dx, dy, cs, sn, nu, du)
            del img
            p = phys.sinogram(xp, Pb, rng)
            del Pb
            tb = time.time()
            q = eng.filter(p, gx, T)
            del p
            vol[s0:s1] = eng.get(eng.backproject(q, du, cs, sn, M, px, np.pi / nv))
            del q
            if eng.name == "cuda":
                xp.cuda.Stream.null.synchronize()
            tc = time.time()
            t_sim += tb - ta
            t_rec += tc - tb
            log(f"[fastct]   slices {s0 + 1}-{s1}/{len(z_slices)}  ({tc - t0:.1f} s)")
    finally:
        eng.free()
    info = {"backend": f"fast/{eng.name}", "sim_s": t_sim, "recon_s": t_rec, "fov": fov, "size": M,
            "kvp_spectrum": str(P.spectrumFilename), "kvp": phys.kvp, "mA": float(P.mA), "views": nv,
            "rays": nu, "ray_spacing_mm": du, "kernel": str(R.kernelType), "energy_bins": len(phys.E_bin),
            "basis_images": B, "basis_fit_error": phys.fit_err, "mu_water_ref_per_mm": phys.mu_ref,
            "photons_per_ray_centre": phys.photons_centre, "n_segments": 1,
            "segment_centres_mm": [float(np.mean(z_slices))],
            "model": "parallel-beam (rebinned fan), polychromatic, water BHC, FBP; no scatter / cone beam"}
    log(f"[fastct] done in {time.time() - t0:.1f} s (simulation {t_sim:.1f} s, recon {t_rec:.1f} s)")
    return vol, z_slices, info
