"""livmach.dental: tooth identity, gingiva geometry, validation and export (roadmap D1/D2, G1-G4)."""
import os

import numpy as np
import pyvista as pv
import pytest

from livmach import EXTRACT_DIR, dental as D, geometry as G
from livmach import dental_report as R

HAVE_DATA = all(os.path.exists(os.path.join(EXTRACT_DIR, k + ".npz")) for k in ("teeth_lower", "mandible"))
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="run `python -m livmach extract` first")


def test_fdi_mapping():
    types = ["medial incisor", "lateral incisor", "canine", "first premolar", "second premolar",
             "first molar tooth", "second molar tooth"]
    names = [f"{j} {t}.{s}" for j in ("Upper", "Lower") for t in types for s in "lr"]
    nums = [D.fdi(n) for n in names]
    assert len(set(nums)) == 28 and None not in nums
    assert D.fdi("Upper medial incisor.r") == 11 and D.fdi("Upper medial incisor.l") == 21
    assert D.fdi("Lower first molar tooth.l") == 36 and D.fdi("Lower first molar tooth.r") == 46
    assert D.fdi("Mandible") is None
    assert D.arch_order([11, 12, 21, 22]) == [12, 11, 21, 22]
    assert D.tooth_label(16) == "Tooth 16 (upper right first molar)"


def test_field_to_mesh_sphere_closed():
    z, y, x = np.mgrid[:40, :40, :40]
    f = np.sqrt((x - 20.0) ** 2 + (y - 20) ** 2 + (z - 20) ** 2) - 12.3
    V, F = G.field_to_mesh(f, np.zeros(3), 1.0)
    assert G.is_watertight(F) and R.edge_stats(F)["nonmanifold_edges"] == 0
    assert abs(G.signed_volume(V, F) - 4 / 3 * np.pi * 12.3 ** 3) / (4 / 3 * np.pi * 12.3 ** 3) < 0.02


def test_obj_roundtrip(tmp_path):
    s = pv.Sphere(radius=5).triangulate()
    V, F = np.asarray(s.points, np.float32), s.faces.reshape(-1, 4)[:, 1:].astype(np.int32)
    part = (V[F].mean(1)[:, 2] > 0).astype(np.uint16)
    seg = np.array([[[0, 0, 0], [1, 0, 0]]], np.float32)
    R.write_obj(tmp_path / "a.obj", V, F, part, ["Free gingiva, tooth 11", "Attached gingiva (maxillary buccal)"],
                {"Gingival margin": seg})
    V2, F2, p2, parts, lines = R.read_obj(tmp_path / "a.obj")
    assert parts == ["Free gingiva, tooth 11", "Attached gingiva (maxillary buccal)"]
    assert len(F2) == len(F) and np.allclose(np.sort(V2[F2].reshape(-1, 3), 0), np.sort(V[F].reshape(-1, 3), 0),
                                             atol=1e-3)
    assert np.allclose(lines["Gingival margin"], seg)


def test_face_class():
    assert D.face_class("Interdental papilla 11|21") == "interdental_gingiva"
    assert D.face_class("Gingival sulcus (sulcular epithelium), tooth 11") == "sulcular"
    assert D.face_class("Alveolar mucosa (maxillary buccal)") == "alveolar_mucosa"
    assert D.face_class("Free gingiva, tooth 36") == "free_gingiva"


@pytest.fixture(scope="module")
def lower():
    teeth, bone = D.load_arch("lower")
    return teeth, bone, D.build_arch(teeth, bone, h=0.2, log=None)


@needs_data
def test_gingiva_lower_valid(lower):
    teeth, bone, r = lower
    assert sorted(t.fdi for t in teeth) == [31, 32, 33, 34, 35, 36, 37, 41, 42, 43, 44, 45, 46, 47]
    e = R.edge_stats(r.faces)
    assert G.is_watertight(r.faces) and e["nonmanifold_edges"] == 0 and e["duplicate_directed_edges"] == 0
    assert len(np.unique(G.components(r.faces, len(r.verts)))) == 1
    assert 1000 < G.signed_volume(r.verts, r.faces) < 6000                     # mm3: a few ml per arch
    assert R.overlap_mm3(r.verts, r.faces, [(t.verts, t.faces) for t in teeth], h=0.2) < 2.0
    classes = {D.face_class(n) for n in r.parts}
    assert {"free_gingiva", "attached_gingiva", "interdental_gingiva", "alveolar_mucosa", "sulcular",
            "tooth_attachment"} <= classes
    assert len(r.lines["margin"]) > 100 and len(r.lines["mgj"]) > 100


@needs_data
def test_gingiva_margin_and_sulcus_positions(lower):
    teeth, bone, r = lower
    m = R.measure(r, teeth)
    err = [v["buccal"]["margin_error"] for v in m.values() if "buccal" in v]
    assert len(err) >= 12 and np.median(np.abs(err)) < 0.3                    # margin where the parameters put it
    gaps = [v["buccal"]["sulcus_gap"] for v in m.values() if v.get("buccal", {}).get("sulcus_gap")]
    assert len(gaps) >= 10 and 0.1 < np.median(gaps) < 0.35                   # sulcus is a real gap


@needs_data
def test_gingiva_parameters_change_geometry(lower):
    teeth, bone, r = lower
    thick = D.build_arch(teeth, bone, D.GingivaParams(thickness_scale=1.4), h=0.2, log=None)
    assert G.signed_volume(thick.verts, thick.faces) > 1.15 * G.signed_volume(r.verts, r.faces)
    up = D.build_arch(teeth, bone, D.GingivaParams(margin_above_cej_mm=2.0), h=0.2, log=None)
    m0, m1 = R.measure(r, teeth), R.measure(up, teeth)
    d = [m1[k]["buccal"]["margin_above_cej"] - m0[k]["buccal"]["margin_above_cej"] for k in m0
         if "buccal" in m0[k] and "buccal" in m1[k]]
    assert abs(np.median(d) - 1.0) < 0.3                                       # margin moves 1 mm coronally


@needs_data
def test_gingiva_deterministic(lower):
    teeth, bone, r = lower
    r2 = D.build_arch(teeth, bone, h=0.2, log=None)
    assert np.array_equal(r.verts, r2.verts) and np.array_equal(r.face_part, r2.face_part)
