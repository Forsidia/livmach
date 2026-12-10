"""livmach's XCIST writer must produce what ctsim's VoxelPhantom reads, identical to ctsim's own writer.

    .venv/bin/python -m pytest tests/      (skipped when ctsim is not installed)
"""
import json
import os
import sys

import numpy as np
import pytest

from livmach import CTSIM_ROOT
from livmach.xcist_io import XcistPhantom

ctsim_present = os.path.isdir(os.path.join(CTSIM_ROOT, "ctsim"))


@pytest.mark.skipif(not ctsim_present, reason="ctsim not installed")
def test_same_files_as_ctsim(tmp_path):
    sys.path.insert(0, CTSIM_ROOT)
    from ctsim.phantom import VoxelPhantom
    rng = np.random.default_rng(0)
    shape = (9, 11, 13)
    maps = {}
    for m in ("livmach_a", "livmach_b"):
        d = np.zeros(shape, np.float32)
        z0, y0, x0 = rng.integers(0, 4, 3)
        d[z0:z0 + 4, y0:y0 + 5, x0:x0 + 6] = rng.random((4, 5, 6), np.float32)
        maps[m] = d
    ours = XcistPhantom(shape, (0.5, 0.5, 0.5), "t")
    ref = VoxelPhantom(shape, (0.5, 0.5, 0.5), "t")
    for m, d in maps.items():
        ours.add_map(m, d)
        ref.add_map(m, d, crop=True)
    a = json.load(open(ours.save(tmp_path / "ours", "p")))
    b = json.load(open(ref.save_xcist(str(tmp_path / "ref"), "p")))
    assert a == b
    for fn in a["volumefractionmap_filename"]:
        assert (tmp_path / "ours" / fn).read_bytes() == (tmp_path / "ref" / fn).read_bytes()
    back = VoxelPhantom.load_xcist(str(tmp_path / "ours" / "p.json"))
    for i, (m, d) in enumerate(maps.items()):
        np.testing.assert_array_equal(back.dense(i), d)


def test_iodine_tissue():
    from livmach import tissues
    n = tissues.with_iodine("blood", 12)
    assert tissues.hu(n) == 45 + 12 * 26
    assert abs(tissues.composition(n)[53] - 0.012 / tissues.density(n)) < 1e-6
    assert abs(sum(tissues.composition(n).values()) - 1) < 1e-9
