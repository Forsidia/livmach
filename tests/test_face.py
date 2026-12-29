"""Face surface (livmach.face) and jaw motion (livmach.motion)."""
import json
import os

import numpy as np
import pytest

from livmach import face
from livmach import geometry as G

MODEL = os.path.join(os.path.dirname(__file__), "..", "model", "body_model.json")


def _tube(n, z0, z1, cap_at):
    """Open cylinder r=10 with n segments from z0 to z1, capped (fan) at z = cap_at, outward faces."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = lambda z: np.stack([10 * np.cos(a), 10 * np.sin(a), np.full(n, z)], 1)
    V = np.concatenate([ring(z0), ring(z1), [[0, 0, cap_at]]])
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [(i, j, n + j), (i, n + j, n + i)]
    c = 2 * n
    off = 0 if cap_at == z0 else n
    for i in range(n):
        j = (i + 1) % n
        F.append((c, off + j, off + i) if cap_at == z0 else (c, off + i, off + j))
    return V.astype(np.float64), np.array(F, np.int64)


def test_zip_loops_closes_two_tubes():
    Va, Fa = _tube(12, 0.0, 1.0, cap_at=0.0)       # open at the top
    Vb, Fb = _tube(17, 1.0, 2.0, cap_at=2.0)       # open at the bottom, different sampling
    if G.signed_volume(Va, Fa) < 0:
        Fa = Fa[:, ::-1]
    if G.signed_volume(Vb, Fb) < 0:
        Fb = Fb[:, ::-1]
    V = np.concatenate([Va, Vb])
    F = np.concatenate([Fa, Fb + len(Va)])
    la, lb = face._loops(Fa), [[i + len(Va) for i in l] for l in face._loops(Fb)]
    assert len(la) == 1 and len(lb) == 1
    F = np.concatenate([F, face.zip_loops(V, F, la[0], lb[0])])
    assert G.is_watertight(F)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    assert len({tuple(x) for x in e.tolist()}) == len(e)          # each directed edge once: consistent winding
    assert G.signed_volume(V, F) > 0


def test_fissure_shape():
    m = dict(z_f=0.0, x_c=25.0, gap=4.0, curve=1.0)
    z, half = face.fissure(m, np.array([0.0, 12.5, 25.0, 30.0]))
    assert half[0] == pytest.approx(2.0)
    assert half[2] == 0 and half[3] == 0                         # closed at and beyond the commissures
    assert z[2] == pytest.approx(1.0)


@pytest.mark.skipif(not os.path.exists(MODEL), reason="model not built")
def test_jaw_rigid_and_body_face():
    from livmach.motion import Motion
    meta = json.load(open(MODEL))
    mo = Motion(meta)
    if mo.jaw is None:
        pytest.skip("model built without condyles")
    P = np.random.default_rng(0).normal(size=(50, 3)) * 20 + mo.jaw["pivot"] + [0, -50, -40]
    Q = mo.jaw_rotate(P, np.ones(len(P)), 25.0)
    d = lambda X: np.linalg.norm(X[:, None] - X[None], axis=2)
    assert np.allclose(d(P), d(Q), atol=1e-3)                    # weight 1: rigid
    assert np.allclose(mo.jaw_rotate(P, np.zeros(len(P)), 25.0), P, atol=1e-4)
    body = next(o for o in meta["organs"] if o["key"] == "body")["build"]
    assert body.get("face", {}).get("watertight")
    m = body["mouth"]
    # lips: upper lip edge stays, lower lip edge goes with the jaw
    up = np.array([[0.0, m["y_inc"] - 8, m["z_f"] + m["gap"] / 2 + 0.5]])
    lo = np.array([[0.0, m["y_inc"] - 8, m["z_f"] - m["gap"] / 2 - 0.5]])
    assert mo.jaw_weight("body", up)[0] < 0.05
    assert mo.jaw_weight("body", lo)[0] > 0.95
    # inverse (hover picking on the opened jaw)
    w = np.linspace(0, 1, len(P))
    assert np.allclose(mo.jaw_unrotate(mo.jaw_rotate(P, w, 25.0), w, 25.0), P, atol=1e-3)


@pytest.mark.skipif(not os.path.exists(MODEL), reason="model not built")
def test_hover_follows_opened_jaw():
    from livmach.labels import HoverPicker
    from livmach.motion import Motion
    meta = json.load(open(MODEL))
    mo = Motion(meta)
    if mo.jaw is None:
        pytest.skip("model built without condyles")
    mv = np.load(os.path.join(os.path.dirname(MODEL), "meshes_view.npz"))
    keys = ["teeth_lower", "teeth_upper", "mandible", "maxilla"]
    p = HoverPicker({f"{k}_{s}": mv[f"{k}_{s}"] for k in keys for s in "vf"}, mo, os.path.dirname(MODEL))
    V = mv["teeth_lower_v"]
    tip = V[np.argmax(V[:, 2] - 0.3 * V[:, 1])]                  # front incisal edge of the lower incisors
    tip_open = mo.jaw_rotate(tip[None], np.ones(1), 30.0)[0]
    a, b = tip_open + [0, -200, 0], tip_open + [0, 30, 0]     # straight in from the front, at the opened tooth
    assert p.pick(a, b, keys, jaw=30.0)[0] == "teeth_lower"
    hit = p.pick(a, b, keys, jaw=0.0)
    assert hit is None or hit[0] != "teeth_lower"
