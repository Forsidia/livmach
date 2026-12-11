"""livmach.detail: procedural CT detail helpers."""
import numpy as np

from livmach import detail as D, tissues
from livmach.voxel import _depth_chunks


def tube(shape=(40, 60, 60), r_out=20, r_in=14):
    """Open tube along z (a hollow organ wall): ring in every axial slice."""
    nz, ny, nx = shape
    y, x = np.mgrid[:ny, :nx]
    rr = np.hypot(y - ny / 2, x - nx / 2)
    ring = (rr <= r_out) & (rr > r_in)
    return np.broadcast_to(ring, shape).copy(), np.broadcast_to(rr <= r_in, shape)


def test_fill_lumen_tube():
    wall, lumen_true = tube()
    lumen = D.fill_lumen(wall, h=1.0)
    assert (lumen == lumen_true).all()


def test_fill_lumen_skips_large_holes():
    wall, _ = tube(r_out=40, r_in=36, shape=(10, 90, 90))      # hole ~4000 mm^2 > MAX_LUMEN_MM2
    assert not D.fill_lumen(wall, h=1.0).any()


def test_anterior_fraction():
    m = np.zeros((1, 10, 1), bool)
    m[0, 2:8, 0] = True
    f = D.anterior_fraction(m)[0, 2:8, 0]
    assert np.allclose(f, (np.arange(6) + 0.5) / 6)               # voxel centres along the run, anterior = 0


def test_noise_chunk_invariant_and_unit_sd():
    shape = (200, 48, 48)
    full = D.smooth_noise(shape, 2.0, seed=7)
    parts = np.concatenate([g for _, _, g in D.noise_chunks(shape, 2.0, 7, chunk=37)])
    assert np.array_equal(full, parts)
    assert abs(full.std() - 1) < 0.1


def test_depth_chunks_exact_up_to_need():
    from livmach import raster
    z, y, x = np.mgrid[:120, :40, :40]
    ball = (z - 60) ** 2 + (y - 20) ** 2 + (x - 20) ** 2 <= 18 ** 2
    ref = raster.edt(np.pad(ball, ((0, 0), (1, 1), (1, 1))), 1.0)[:, 1:-1, 1:-1]
    got = np.concatenate([d for _, _, d in _depth_chunks(ball, 1.0, 6.0, budget_voxels=25 * 40 * 40)])
    near = ref <= 6.0
    assert np.allclose(got[near], ref[near])
    assert np.all(got[~near & ball] > 6.0)


def test_remove_arms_keeps_trunk_drops_arm():
    class M:
        meta = {"organs": [{"key": k} for k in ("body", "spine", "arm_bones")]}

        def organ_index(self, k):
            return [o["key"] for o in self.meta["organs"]].index(k) + 1
    lab = np.zeros((2, 20, 60), np.uint8)
    oid = np.zeros_like(lab)
    lab[:, 5:15, 20:40] = tissues.LABEL["muscle"]                # trunk, x around 0
    oid[:, 9:11, 29:31] = 2                                     # spine inside
    lab[:, 8:12, 52:58] = tissues.LABEL["muscle"]                # arm, far right
    oid[:, 9:11, 54:56] = 3                                     # arm bone inside
    origin = np.array([-150.0, 0.0, 0.0])                       # x = -150 + 5 i mm
    D.remove_arms(lab, oid, M(), origin, 5.0, log=None)
    assert lab[:, 5:15, 20:40].all() and not lab[:, :, 50:].any()


def test_remove_arms_splits_joined_arm():
    class M:
        meta = {"organs": [{"key": k} for k in ("body", "spine", "arm_bones")]}

        def organ_index(self, k):
            return [o["key"] for o in self.meta["organs"]].index(k) + 1
    lab = np.zeros((2, 20, 60), np.uint8)
    oid = np.zeros_like(lab)
    lab[:, 5:15, 10:58] = tissues.LABEL["muscle"]                # trunk and arm in one piece
    oid[:, 9:11, 20:22] = 2                                     # spine (x index 20)
    oid[:, 9:11, 52:54] = 3                                     # humerus (x index 52)
    D.remove_arms(lab, oid, M(), np.array([-150.0, 0.0, 0.0]), 5.0, log=None)
    assert lab[:, 5:15, 10:36].all()                            # trunk side kept
    assert not lab[:, :, 38:].any()                             # arm side removed


def test_z_gap_chunked():
    m = np.zeros((200, 1, 1), bool)
    m[5] = m[9] = m[62] = m[66] = m[127] = m[129] = True        # gaps across chunk borders (64, 128)
    gap = np.concatenate([g for _, _, g in D._z_gap(m, 4, chunk=64)])
    assert list(np.nonzero(gap)[0]) == [6, 7, 8, 63, 64, 65, 128]
