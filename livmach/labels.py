"""Hover labels: which Z-Anatomy structure is under the mouse.

Build time   every triangle of the viewer meshes gets the index of the nearest source structure
             (model/part_labels.npz: <key>_l uint16 per triangle, <key>_n structure names).
Hover time   one ray per query against static cell locators on the CPU. Nothing is added to the 3D scene and
             nothing is rendered: the meshes stay on the GPU, and the only thing drawn is one tooltip.

The meshes are animated in the vertex shader (livmach.motion), so the locators hold the rest pose. Instead of
moving the mesh, the ray is moved back by the organ's displacement where the ray meets it.
"""
import json
import os
import re

import numpy as np

from . import EXTRACT_DIR, MODEL_DIR
from .motion import JAW, RIGID

FILE = "part_labels.npz"
PATCH = re.compile(r"\.[oe]\d*[lr]?$")      # muscle origin / insertion patches on bones: not structures of their own
MAX_SHIFT_MM = 25.0                         # bounding-box margin for moving organs (> largest displacement)


def pretty(name):
    """'Femur.r' -> 'Femur (right)'"""
    name = re.sub(r"\.\d{3}$", "", name)                                    # Blender duplicate suffix
    from .dental import fdi, tooth_label
    if fdi(name):
        return tooth_label(fdi(name))                                       # 'Tooth 16 (upper right first molar)'
    m = re.fullmatch(r"(.*)\.([lr])", name)
    return f"{m[1]} ({'left' if m[2] == 'l' else 'right'})" if m else name


def face_parts(V, F, verts, faces, part, parts):
    """(index per triangle of the mesh V, F; names): nearest source structure, by source vertices + centroids."""
    from scipy.spatial import cKDTree
    names = [p[0] for p in parts]
    ok = np.array([not PATCH.search(n) for n in names])
    if not ok.any():
        ok[:] = True
    sel = ok[part]
    faces, part = faces[sel], part[sel]
    P = np.concatenate([verts[faces].reshape(-1, 3), verts[faces].mean(1)])
    _, i = cKDTree(P).query(V[F].mean(1), workers=-1)
    used, idx = np.unique(np.concatenate([np.repeat(part, 3), part])[i], return_inverse=True)
    return idx.reshape(-1).astype(np.uint16), [pretty(names[u]) for u in used]


def build_labels(view, keys, log=print):
    """Label the triangles of the view meshes `view` for organs `keys`; other organs keep their labels."""
    path = os.path.join(MODEL_DIR, FILE)
    out = dict(np.load(path)) if os.path.exists(path) else {}
    for k in keys:
        d = np.load(os.path.join(EXTRACT_DIR, k + ".npz"))
        lab, names = face_parts(view[k + "_v"], view[k + "_f"], d["verts"], d["faces"], d["part"],
                                json.loads(str(d["parts"])))
        out[k + "_l"], out[k + "_n"] = lab, np.array(names)
    np.savez_compressed(path, **out)
    if log:
        n = sum(len(v) for k, v in out.items() if k.endswith("_n"))
        log(f"[labels] {n} structure names ({os.path.getsize(path) / 1e6:.1f} MB)")


class HoverPicker:
    """First structure along a ray, on the animated pose."""

    def __init__(self, meshes, motion, model_dir=MODEL_DIR):
        import pyvista as pv
        import vtk
        self.motion = motion
        path = os.path.join(model_dir, FILE)
        lab = dict(np.load(path)) if os.path.exists(path) else {}
        self.organs = {}
        for k in (n[:-2] for n in meshes if n.endswith("_v")):
            V, F = meshes[k + "_v"], meshes[k + "_f"]
            loc = vtk.vtkStaticCellLocator()
            loc.SetDataSet(pv.PolyData(V, np.hstack([np.full((len(F), 1), 3), F]).ravel()))
            loc.BuildLocator()
            idx = lab.get(k + "_l")
            if idx is not None and len(idx) != len(F):                      # labels of another build
                idx = None
            margin = 0.0 if k in RIGID else MAX_SHIFT_MM
            self.organs[k] = (loc, V.min(0) - margin, V.max(0) + margin, idx, lab.get(k + "_n"))
        self._t, self._sub, self._id = vtk.reference(0.0), vtk.reference(0), vtk.reference(0)
        self._x, self._pc = [0.0] * 3, [0.0] * 3

    def _cast(self, loc, a, b):
        """(ray parameter 0..1, triangle) or None"""
        if loc.IntersectWithLine(a, b, 1e-4, self._t, self._x, self._pc, self._sub, self._id):
            return float(self._t), int(self._id)
        return None

    def _rest_ray(self, k, a, b, jaw):
        """The ray a-b carried into organ k's rest frame for a jaw opening of `jaw` degrees: exact for the rigid jaw
        organs (weight 1); the skin, whose weight varies, is handled per hit in pick."""
        if jaw and k in JAW:
            a, b = self.motion.jaw_unrotate(np.stack([a, b]), 1.0, jaw)
        return a, b

    def pick(self, a, b, keys, r=0.0, c=0.0, jaw=0.0):
        """(organ key, structure name or None) of the first hit from a to b among organs `keys`, at breathing
        phase r, cardiac phase c and jaw opening `jaw` degrees. None if the ray hits nothing."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        cand = []
        for k in keys:
            ak, bk = self._rest_ray(k, a, b, jaw)
            dk = bk - ak
            inv = 1.0 / np.where(np.abs(dk) < 1e-12, 1e-12, dk)
            margin = MAX_SHIFT_MM if (jaw and k == "body") else 0.0          # the opened lower face leaves the box
            t0, t1 = (self.organs[k][1] - margin - ak) * inv, (self.organs[k][2] + margin - ak) * inv
            tn, tf = max(np.minimum(t0, t1).max(), 0.0), min(np.maximum(t0, t1).min(), 1.0)
            if tn <= tf:
                cand.append((tn, tf, k, ak, bk))
        best = None
        for tn, tf, k, ak, bk in sorted(cand, key=lambda e: e[0]):          # nearest box first
            if best and tn > best[0]:
                break
            loc = self.organs[k][0]
            moving = k not in RIGID and (r or c)
            skin_jaw = bool(jaw) and k == "body" and self.motion.jaw is not None
            if not moving and not skin_jaw:
                hit = self._cast(loc, ak, bk)
            else:
                # the displacement (breathing, heartbeat, jaw) where the ray meets the organ, refined from the hit
                t = (tn + tf) / 2
                for _ in range(4):
                    p = a + t * d
                    s = np.zeros(3)
                    if moving:
                        B, H, _p = self.motion.fields(k, p[None])
                        s = r * B[0] + c * H[0]
                    a2, b2 = ak - s, bk - s
                    if skin_jaw:
                        w = float(self.motion.jaw_weight(k, (p - s)[None])[0])
                        for _ in range(2):                                  # weight at the rest point
                            q = self.motion.jaw_unrotate((p - s)[None], w, jaw)
                            w = float(self.motion.jaw_weight(k, q)[0])
                        a2, b2 = self.motion.jaw_unrotate(np.stack([a2, b2]), w, jaw)
                    hit = self._cast(loc, a2, b2)
                    if hit is None or abs(hit[0] - t) * np.linalg.norm(d) < 1.0:
                        break
                    t = hit[0]
            if hit and (best is None or hit[0] < best[0]):
                best = (hit[0], k, hit[1])
        if best is None:
            return None
        _, k, f = best
        idx, names = self.organs[k][3:]
        return k, (str(names[idx[f]]) if idx is not None else None)
