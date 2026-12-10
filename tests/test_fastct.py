"""Fast CT backend (ctsim.fastct): water reads flat after beam-hardening correction; physics tables match XCIST."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ctsim"))


def _water_scan(tmp_path, backend):
    from ctsim import fastct
    from ctsim.calibration import build_water_cylinder
    pj = build_water_cylinder(str(tmp_path / "water"), 120.0, length_mm=12.0, voxel_mm=1.0)
    cfgs = [os.path.join(ROOT, "ctsim", "configs", c) for c in
            ("Scanner_thorax.cfg", "Protocol_thorax.cfg", "Physics_thorax.cfg", "Recon_thorax.cfg")]
    ov = {"protocol.viewsPerRotation": 360, "protocol.viewCount": 360, "recon.fov": 200.0, "recon.imageSize": 128}
    vol, z, info = fastct.run_axial_series(pj, cfgs, None, -2, 2, 4, 1.0, overrides=ov, seed=0, backend=backend,
                                           log=lambda *_: None)
    c = (np.arange(128) - 63.5) * 200.0 / 128
    r = np.hypot(c[None], c[:, None])
    return vol, r, info


@pytest.mark.parametrize("backend", ["numba", "cuda"])
def test_water_flat(tmp_path, backend):
    if backend == "cuda":
        cp = pytest.importorskip("cupy")
        try:
            if cp.cuda.runtime.getDeviceCount() == 0:
                pytest.skip("no GPU")
        except Exception:
            pytest.skip("no GPU")
    vol, r, info = _water_scan(tmp_path, backend)
    assert info["backend"] == f"fast/{backend}"
    centre = vol[:, r < 20].mean()
    edge = vol[:, (r > 40) & (r < 52)].mean()
    air = vol[:, (r > 70) & (r < 95)].mean()
    mu = info["mu_water_ref_per_mm"]
    assert abs(centre / mu - 1) < 0.01                  # water at its reference value (+-10 HU)
    assert abs(edge - centre) / mu < 0.01                # no cupping after water BHC
    assert abs(air) / mu < 0.02                          # air near -1000 HU


def test_mu_tables():
    from ctsim.xray import mu_per_mm
    # NIST water at 60 keV: 0.2059 cm^2/g
    assert abs(float(mu_per_mm("water", E=60.0)[0]) - 0.02059) < 2e-4
    assert mu_per_mm("ICRU_skeleton_cortical_bone_adult", E=70.0)[0] > 2 * mu_per_mm("water", E=70.0)[0]


def test_calibration_small_fov(tmp_path):
    """Region scans have recon FOVs smaller than the calibration cylinder (kidneys: 219 mm vs 300 mm).
    The calibration must still see air (it widens its own FOV), else HU = NaN and the DICOM shows black."""
    from ctsim import fastct
    from ctsim.calibration import calibrate
    cfgs = [os.path.join(ROOT, "ctsim", "configs", c) for c in
            ("Scanner_thorax.cfg", "Protocol_thorax.cfg", "Physics_thorax.cfg", "Recon_thorax.cfg")]
    ov = {"protocol.viewsPerRotation": 180, "protocol.viewCount": 180, "recon.fov": 100.0, "recon.imageSize": 128}
    c = calibrate(cfgs, str(tmp_path), 120.0, 1.0, 4, overrides=ov, log=lambda *_: None,
                  scanner=lambda *a, **k: fastct.run_axial_series(*a, backend="numba", **k), backend="fast")
    assert np.isfinite(c["mu_air_per_mm"]) and abs(c["mu_air_per_mm"]) < 1e-3
    assert abs(c["mu_water_per_mm"] - c["scanner_info"]["mu_water_ref_per_mm"]) < 2e-4
