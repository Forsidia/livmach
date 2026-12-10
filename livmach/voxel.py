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


def rasterize(model, origin, h, shape, log=print, meshes=None, tissue_for=None):
    """(tissue_labels uint8, organ_ids uint8) on the grid origin + i*h (centres), shape (nz, ny, nx).
    meshes: optional {key_v, key_f} override of the CT meshes (e.g. deformed to a breathing / cardiac phase).
    tissue_for: optional {organ key: tissue name} override (e.g. contrast-enhanced blood, livmach.contrast)."""
    tissue_for = tissue_for or {}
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
            d = raster.edt(np.pad(inside, ((0, 0), (1, 1), (1, 1))), h, max_mm=FAT_MM)[:, 1:-1, 1:-1]
            L[inside] = tissues.LABEL[o["tissue"]]
            L[inside & (d <= FAT_MM)] = tissues.LABEL["adipose"]
            L[inside & (d <= SKIN_MM)] = tissues.LABEL["skin"]
        elif o.get("shell_mm"):
            d = raster.edt(np.pad(inside, ((0, 0), (1, 1), (1, 1))), h, max_mm=o["shell_mm"])[:, 1:-1, 1:-1]
            L[inside] = tissues.LABEL["spongiosa"]
            L[inside & (d <= o["shell_mm"])] = tissues.LABEL["cortical_bone"]
        else:
            L[inside] = tissues.LABEL[tissue_for.get(o["key"], o["tissue"])]
        oid[sl][inside] = model.organ_index(o["key"])
    if log:
        log(f"[voxel] {nx}x{ny}x{nz} @ {h} mm in {time.time() - t0:.1f} s ({raster.backend()})")
    return lab, oid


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
