"""Hover labels: names, nearest-structure labelling, and picking on a displaced organ."""
import numpy as np
import pyvista as pv

from livmach.labels import HoverPicker, face_parts, pretty


def _sphere(c, r=10.0):
    s = pv.Sphere(radius=r, center=c).triangulate()
    return np.asarray(s.points, np.float32), s.faces.reshape(-1, 4)[:, 1:].astype(np.int32)


class _Shift:
    """Every organ moves by r * (0, 0, -15)."""
    def fields(self, key, V, F=None):
        z = np.zeros_like(V)
        return z + [0, 0, -15.0], z, z


def test_pretty():
    assert pretty("Femur.r") == "Femur (right)"
    assert pretty("Kidney.l") == "Kidney (left)"
    assert pretty("Frontal bone") == "Frontal bone"


def test_face_parts_skips_attachment_patches():
    (v0, f0), (v1, f1) = _sphere((0, 0, 0)), _sphere((50, 0, 0))
    V, F = np.concatenate([v0, v1, v0]), np.concatenate([f0, f1 + len(v0), f0 + len(v0) + len(v1)])
    part = np.repeat([0, 1, 2], len(f0))
    idx, names = face_parts(np.concatenate([v0, v1]), F[:2 * len(f0)], V, F, part,
                            [["Tibia.r"], ["Fibula.r"], ["Soleus muscle.o1r"]])
    assert names == ["Tibia (right)", "Fibula (right)"]
    assert (idx == np.repeat([0, 1], len(f0))).all()


def test_pick_order_and_motion(tmp_path):
    (v0, f0), (v1, f1) = _sphere((0, 0, 0)), _sphere((0, 40, 0))
    p = HoverPicker({"liver_v": v0, "liver_f": f0, "spine_v": v1, "spine_f": f1}, _Shift(), str(tmp_path))
    keys = ["liver", "spine"]
    ray = lambda z: ((0.3, -500, z), (0.3, 500, z))
    assert p.pick(*ray(0.2), keys) == ("liver", None)                   # nearest first
    assert p.pick(*ray(0.2), ["spine"]) == ("spine", None)              # hidden organs are skipped
    assert p.pick(*ray(-20), keys) is None
    assert p.pick(*ray(-20), keys, r=1.0) == ("liver", None)            # liver moved down, spine is rigid
    assert p.pick(*ray(0.2), keys, r=1.0) == ("spine", None)
