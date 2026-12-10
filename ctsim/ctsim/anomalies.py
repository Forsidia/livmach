"""
Insert anomalies into a baseline VoxelPhantom to create new cases.

An anomaly is a geometric region (sphere / ellipsoid / cylinder / box) filled
with an XCIST material at a relative density.  Inside the region every
existing material fraction is scaled down by (1 - w) and the anomaly material
is added with fraction w * density, where w in [0, 1] is a soft-edged
occupancy (linear ramp of width edge_mm across the boundary, so edges are
partial-volumed instead of stair-stepped).  material "air" (or null) just
removes tissue (e.g. an extraction socket, a cyst cavity filled with air).

The anomaly is applied to the *phantom*, i.e. before the X-ray simulation, so
its appearance in the CT (noise, blur, beam hardening, metal artefacts...) is
produced by the XCIST physics, not painted onto the image.

Spec file (JSON)::

    {
      "case_name": "thorax_nodule_right_apex",
      "anomalies": [
        {"label": "nodule", "shape": "sphere",
         "center_ras_mm": [-45.0, 30.0, 40.0],          # or "center_lps_mm"
         "radius_mm": 6.0,
         "material": "ICRU_muscle_adult", "density": 1.0, "edge_mm": 0.5}
      ]
    }

Coordinates
  center_lps_mm : phantom/DICOM patient coordinates (+x Left, +y Posterior, +z Superior)
  center_ras_mm : what 3D Slicer shows in its data probe / markups (R = -x, A = -y, S = z)
  Because the exported DICOM uses the phantom frame directly, a point picked in
  Slicer on the *baseline* scan can be pasted here as center_ras_mm.

Shapes
  sphere    radius_mm
  ellipsoid radii_mm [rx, ry, rz] (LPS axes) + optional rotate_deg [about x, y, z]
  cylinder  radius_mm, length_mm, axis "x"|"y"|"z" (or "axis_lps": [vx,vy,vz])
  box       size_mm [sx, sy, sz]
"""
import json

import numpy as np

from .phantom import VoxelPhantom


def _rotation(deg):
    ax, ay, az = np.radians(deg)
    rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    return rz @ ry @ rx


def _centre_lps(a):
    if "center_lps_mm" in a:
        return np.array(a["center_lps_mm"], float)
    if "center_ras_mm" in a:
        r, aa, s = a["center_ras_mm"]
        return np.array([-r, -aa, s], float)
    raise ValueError("anomaly needs center_lps_mm or center_ras_mm")


def _signed_distance(a, X, Y, Z):
    """Approximate signed distance (mm, negative inside) on coordinate grids (LPS)."""
    c = _centre_lps(a)
    dx, dy, dz = X - c[0], Y - c[1], Z - c[2]
    shape = a.get("shape", "sphere")
    if shape == "sphere":
        return np.sqrt(dx ** 2 + dy ** 2 + dz ** 2) - float(a["radius_mm"])
    if shape == "ellipsoid":
        rx, ry, rz = [float(v) for v in a["radii_mm"]]
        R = _rotation(a.get("rotate_deg", [0, 0, 0])).T
        u = R[0, 0] * dx + R[0, 1] * dy + R[0, 2] * dz
        v = R[1, 0] * dx + R[1, 1] * dy + R[1, 2] * dz
        w = R[2, 0] * dx + R[2, 1] * dy + R[2, 2] * dz
        k = np.sqrt((u / rx) ** 2 + (v / ry) ** 2 + (w / rz) ** 2)
        return (k - 1.0) * min(rx, ry, rz)            # first-order distance estimate
    if shape == "cylinder":
        if "axis_lps" in a:
            ax = np.array(a["axis_lps"], float)
        else:
            ax = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}[a.get("axis", "z")]
            ax = np.array(ax, float)
        ax /= np.linalg.norm(ax)
        t = dx * ax[0] + dy * ax[1] + dz * ax[2]
        rad = np.sqrt(np.maximum(dx ** 2 + dy ** 2 + dz ** 2 - t ** 2, 0))
        return np.maximum(rad - float(a["radius_mm"]), np.abs(t) - float(a["length_mm"]) / 2)
    if shape == "box":
        sx, sy, sz = [float(v) / 2 for v in a["size_mm"]]
        return np.maximum.reduce([np.abs(dx) - sx, np.abs(dy) - sy, np.abs(dz) - sz])
    raise ValueError("unknown shape " + shape)


def _bbox_radius(a):
    shape = a.get("shape", "sphere")
    if shape == "sphere":
        return float(a["radius_mm"])
    if shape == "ellipsoid":
        return max(float(v) for v in a["radii_mm"])
    if shape == "cylinder":
        return float(np.hypot(a["radius_mm"], a["length_mm"] / 2))
    if shape == "box":
        return float(np.linalg.norm(a["size_mm"]) / 2)
    raise ValueError(shape)


def apply_anomalies(ph: VoxelPhantom, spec, log=print):
    """Modify ph in place.  Returns a uint8 label volume (0 = background, i = i-th anomaly)
    on the phantom grid (stored as a cropped array + start index to save memory)."""
    labels = []
    for idx, a in enumerate(spec.get("anomalies", []), start=1):
        edge = float(a.get("edge_mm", 0.5))
        c = _centre_lps(a)
        r = _bbox_radius(a) + edge + max(ph.spacing)
        # voxel bbox [z,y,x]
        lo, hi = [], []
        for axis, cc in zip((0, 1, 2), (c[2], c[1], c[0])):
            i0 = int(np.floor(ph.index_of(cc - r, axis)))
            i1 = int(np.ceil(ph.index_of(cc + r, axis))) + 1
            lo.append(max(0, i0)); hi.append(min(ph.shape[axis], i1))
        if any(h <= l for l, h in zip(lo, hi)):
            raise ValueError(f"anomaly {idx} ({a.get('label')}) lies outside the phantom")
        zc = ph.axis_coords(0)[lo[0]:hi[0]]
        yc = ph.axis_coords(1)[lo[1]:hi[1]]
        xc = ph.axis_coords(2)[lo[2]:hi[2]]
        Z, Y, X = np.meshgrid(zc, yc, xc, indexing="ij")
        sd = _signed_distance(a, X, Y, Z)
        w = np.clip(0.5 - sd / max(edge, 1e-6), 0, 1).astype(np.float32) if edge > 0 \
            else (sd <= 0).astype(np.float32)
        # scale existing materials inside the region
        for m in ph.maps:
            (z0, y0, x0), (z1, y1, x1) = m.start, m.stop
            oz0, oy0, ox0 = max(z0, lo[0]), max(y0, lo[1]), max(x0, lo[2])
            oz1, oy1, ox1 = min(z1, hi[0]), min(y1, hi[1]), min(x1, hi[2])
            if oz1 <= oz0 or oy1 <= oy0 or ox1 <= ox0:
                continue
            m.data[oz0 - z0:oz1 - z0, oy0 - y0:oy1 - y0, ox0 - x0:ox1 - x0] *= \
                1.0 - w[oz0 - lo[0]:oz1 - lo[0], oy0 - lo[1]:oy1 - lo[1], ox0 - lo[2]:ox1 - lo[2]]
        mat = a.get("material")
        if mat and mat.lower() not in ("air", "none", "vacuum"):
            ph.add_map(mat, w * float(a.get("density", 1.0)), start=tuple(lo), crop=True)
        vol_cc = float(w.sum()) * np.prod(ph.spacing) / 1000
        log(f"[anomaly] #{idx} '{a.get('label', '')}' {a.get('shape', 'sphere')} at LPS {np.round(c, 1).tolist()} "
            f"material={mat} density={a.get('density', 1.0)} volume={vol_cc:.3f} cc")
        labels.append({"index": idx, "spec": a, "center_lps_mm": c.tolist(), "start_zyx": lo,
                       "mask": (w >= 0.5)})
    return labels


def labels_to_volume(labels, shape):
    out = np.zeros(shape, np.uint8)
    for l in labels:
        z0, y0, x0 = l["start_zyx"]
        m = l["mask"]
        out[z0:z0 + m.shape[0], y0:y0 + m.shape[1], x0:x0 + m.shape[2]][m] = l["index"]
    return out


def load_spec(path):
    with open(path) as f:
        return json.load(f)
