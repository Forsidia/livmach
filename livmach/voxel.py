"""Voxelise the body model on any grid: tissue labels (for X-ray / CT) and organ ids (for picking).

Organs are painted in catalogue `order` (higher wins where solids overlap). Two derived layers:
  * body envelope: muscle inside; adipose within FAT_MM of the skin surface, skin within SKIN_MM
  * bones (shell_mm set): cortical bone within shell_mm of the bone surface, spongiosa inside
"""
import json
import os
import time

import numpy as np
from . import MODEL_DIR, raster, tissues

FAT_MM = 10.0       # subcutaneous fat layer (simplified: uniform thickness)
SKIN_MM = 2.0


class Model:
    """The built body model: metadata + watertight CT meshes (+ view meshes on demand)."""

    def __init__(self, model_dir=MODEL_DIR):
        self.dir = model_dir
        self.meta = json.load(open(os.path.join(model_dir, "body_model.json")))
        self.organs = sorted(self.meta["organs"], key=lambda o: o["order"])
        self._ct = None

    @property
    def ct(self):
        if self._ct is None:
            self._ct = dict(np.load(os.path.join(self.dir, "meshes_ct.npz")))
        return self._ct

    def view_meshes(self):
        return dict(np.load(os.path.join(self.dir, "meshes_view.npz")))

    def organ_index(self, key):
        return [o["key"] for o in self.meta["organs"]].index(key) + 1

    def bounds(self):
        lo = np.min([o["build"]["bbox_mm"][0] for o in self.organs], 0)
        hi = np.max([o["build"]["bbox_mm"][1] for o in self.organs], 0)
        return lo, hi


def rasterize(model, origin, h, shape, log=print, meshes=None, tissue_for=None, detail=False, arms=True):
    """(tissue_labels uint8, organ_ids uint8) on the grid origin + i*h (centres), shape (nz, ny, nx).
    meshes: optional {key_v, key_f} override of the CT meshes (e.g. deformed to a breathing / cardiac phase).
    tissue_for: optional {organ key: tissue name} override (e.g. contrast-enhanced blood, livmach.contrast).
    detail: add the procedural CT detail of livmach.detail (cavity fat, bowel gas, kidney structure, ...).
    arms: False = arms raised out of the field (removed), as for a clinical chest / abdomen CT."""
    from . import detail as D
    tissue_for = tissue_for or {}
    z_lo, z_hi = D.cavity_z_range(model) if detail else (None, None)
    t0 = time.time()
    origin = np.asarray(origin, np.float64)
    nz, ny, nx = shape
    lab = np.zeros(shape, np.uint8)
    oid = np.zeros(shape, np.uint8)
    hi_grid = origin + (np.array([nx, ny, nz]) - 1) * h
    for o in model.organs:
        src = meshes if meshes is not None else model.ct
        V, F = src[o["key"] + "_v"], src[o["key"] + "_f"]
        lo_b, hi_b = V.min(0), V.max(0)
        if np.any(hi_b < origin) or np.any(lo_b > hi_grid):
            continue
        # sub-grid covering the organ (z stays the full grid so crops through the organ are exact)
        i0 = np.clip(np.floor((lo_b - origin) / h).astype(int) - 1, 0, [nx, ny, nz])
        i1 = np.clip(np.ceil((hi_b - origin) / h).astype(int) + 2, 0, [nx, ny, nz])
        sub_o = origin + i0 * h
        sub_shape = (i1[2] - i0[2], i1[1] - i0[1], i1[0] - i0[0])
        if min(sub_shape) <= 0:
            continue
        inside = raster.winding_raster(V, F, sub_o, h, sub_shape)
        if not inside.any():
            continue
        sl = (slice(i0[2], i1[2]), slice(i0[1], i1[1]), slice(i0[0], i1[0]))
        L = lab[sl]
        if o["key"] == "body":
            need = (D.FAT_ABDOMEN_MM + D.WALL_MM) if detail else FAT_MM
            for k0, k1, d in _depth_chunks(inside, h, need):        # z chunks: bounded memory for any region
                ins, Lc = inside[k0:k1], L[k0:k1]
                if detail:
                    z_mm = sub_o[2] + np.arange(k0, k1) * h
                    Lc[ins] = D.body_labels(ins, d, z_mm, z_lo, z_hi, o["tissue"])[ins]
                else:
                    Lc[ins] = tissues.LABEL[o["tissue"]]
                    Lc[ins & (d <= FAT_MM)] = tissues.LABEL["adipose"]
                    Lc[ins & (d <= SKIN_MM)] = tissues.LABEL["skin"]
        elif o.get("shell_mm"):
            for k0, k1, d in _depth_chunks(inside, h, o["shell_mm"]):
                ins, Lc = inside[k0:k1], L[k0:k1]
                if detail:
                    Lc[ins] = D.trabecular(ins, h, o["key"], z0=sub_o[2] + k0 * h)[ins]
                else:
                    Lc[ins] = tissues.LABEL["spongiosa"]
                Lc[ins & (d <= o["shell_mm"])] = tissues.LABEL["cortical_bone"]
        else:
            t = tissue_for.get(o["key"], o["tissue"])
            det = D.organ_labels(o["key"], inside, h, t, tissue_for) if detail else None
            if det is not None:
                det, inside = det                       # hollow organs: region includes the filled lumen
                L[inside] = det[inside]
            else:
                L[inside] = tissues.LABEL[t]
        oid[sl][inside] = model.organ_index(o["key"])
    if detail:
        D.resolve_cavity(lab, h, log=log)
    if not arms:
        D.remove_arms(lab, oid, model, origin, h, log=log)
    if log:
        log(f"[voxel] {nx}x{ny}x{nz} @ {h} mm in {time.time() - t0:.1f} s ({raster.backend()})")
    return lab, oid


def _depth_chunks(inside, h, need_mm, budget_voxels=4e8):
    """Depth below the surface (mm) in z chunks: (k0, k1, depth[k0:k1]). Exact up to need_mm (each chunk is
    computed with need_mm of overlap); deeper voxels get a value > need_mm. Only y and x are padded, so the
    grid's z ends are not a surface."""
    m = int(np.ceil(need_mm / h)) + 2
    nz = inside.shape[0]
    chunk = int(max(4 * m, budget_voxels // max(1, inside.shape[1] * inside.shape[2])))   # one chunk if it fits
    for k0 in range(0, nz, chunk):
        k1 = min(nz, k0 + chunk)
        a0, a1 = max(0, k0 - m), min(nz, k1 + m)
        d = raster.edt(np.pad(inside[a0:a1], ((0, 0), (1, 1), (1, 1))), h)[:, 1:-1, 1:-1]
        yield k0, k1, d[k0 - a0:k1 - a0]


def body_grid(model, h, margin_mm=4.0, z_range=None):
    lo, hi = model.bounds()
    lo, hi = lo - margin_mm, hi + margin_mm
    if z_range is not None:
        lo[2], hi[2] = z_range
    n = np.ceil((hi - lo) / h).astype(int)
    return lo + h / 2, (int(n[2]), int(n[1]), int(n[0]))


def build_atlas(model=None, h=2.0, log=print):
    """Whole-body label atlas at h mm (model/atlas_<h>mm.npz), used by the viewer's X-ray preview and picking."""
    model = model or Model()
    origin, shape = body_grid(model, h)
    lab, oid = rasterize(model, origin, h, shape, log=log)
    path = os.path.join(model.dir, f"atlas_{h:g}mm.npz")
    np.savez_compressed(path, labels=lab, organs=oid, origin_xyz=origin, spacing_mm=h,
                        tissue_names=np.array(tissues.NAMES), organ_keys=np.array([o["key"] for o in model.meta["organs"]]))
    if log:
        vols = {tissues.NAMES[i - 1]: round(float((lab == i).sum()) * h ** 3 / 1e6, 2) for i in np.unique(lab) if i}
        log(f"[atlas] {path} ({os.path.getsize(path) / 1e6:.1f} MB); tissue volumes (L): {vols}")
    return path


def load_atlas(model_dir=MODEL_DIR, h=2.0):
    d = np.load(os.path.join(model_dir, f"atlas_{h:g}mm.npz"))
    return {k: d[k] for k in d.files}


def xray(labels, h, view="AP"):
    """Simple radiograph (monoenergetic ~70 keV, no scatter): line integral of mu through the atlas.
    view AP: rays along y (anterior -> posterior); LAT: along x. Returns attenuation image [z, u] (higher = denser)."""
    mu = tissues.mu_lut()[labels]
    axis = 1 if view.upper() == "AP" else 2
    return mu.sum(axis=axis) * h
