"""
HU calibration for XCIST reconstructions.

gecatsim's own 'HU' unit is   HU = mu*1000/recon.mu - 1000   with a fixed,
user-supplied recon.mu (default 0.02 /mm).  That is not a calibration: the
effective water attenuation depends on kVp, filtration, bowtie, object size
and beam hardening.

Here we do what a CT scanner calibration does: scan a water cylinder of
roughly the patient's size with *exactly the same* XCIST configuration
(spectrum, filtration, bowtie, detector, recon kernel), measure mean
reconstructed mu in water and in air, and use the two-point linear map

    HU = 1000 * (mu - mu_water) / (mu_water - mu_air)

so that water -> 0 HU and air -> -1000 HU by construction.  The materials are
water ("water" material file, 1.0 g/cc) and vacuum (outside the cylinder);
air at 0.0012 g/cc is ~-999 HU, so treating the surroundings as air is fine.
"""
import json
import os

import numpy as np

from .phantom import VoxelPhantom


def build_water_cylinder(folder, diameter_mm, length_mm=60.0, voxel_mm=0.5):
    n = int(np.ceil((diameter_mm + 10) / voxel_mm)) // 2 * 2
    nz = int(np.ceil(length_mm / voxel_mm)) // 2 * 2
    ph = VoxelPhantom((nz, n, n), (voxel_mm,) * 3, f"water cylinder D={diameter_mm} mm")
    y = ph.axis_coords(1)[:, None]
    x = ph.axis_coords(2)[None, :]
    # 4x4 sub-sampling of the edge for partial-volume fractions
    sub = (np.arange(4) - 1.5) / 4 * voxel_mm
    frac = np.zeros((n, n), np.float32)
    for sy in sub:
        for sx in sub:
            frac += ((x + sx) ** 2 + (y + sy) ** 2 <= (diameter_mm / 2) ** 2)
    frac /= 16
    ph.add_map("water", np.repeat(frac[None], nz, axis=0), crop=True)
    return ph.save_xcist(folder, "water_cylinder")


def calibrate(cfg_files, work_dir, diameter_mm, slice_interval, slices, overrides=None,
              search_paths=(), log=print, scanner=None, backend="xcist"):
    """scanner: run_axial_series of the backend (default XCIST)."""
    if scanner is None:
        from .xcist_sim import run_axial_series as scanner
    cache = os.path.join(work_dir, "hu_calibration.json")
    os.makedirs(work_dir, exist_ok=True)
    key = {"cfg": [open(c).read() for c in cfg_files], "d": diameter_mm, "fov_rule": "d+60",
           "overrides": {k: v for k, v in (overrides or {}).items()}}
    if backend != "xcist":
        key["backend"] = backend
    if os.path.exists(cache):
        with open(cache) as f:
            c = json.load(f)
        if c.get("key") == key:
            log(f"[calib] using cached calibration {cache}")
            return c
    pj = build_water_cylinder(os.path.join(work_dir, "water_phantom"), diameter_mm)
    # the recon FOV only crops the image: widen it so the whole cylinder and an air ring are in view
    # (a region scan, e.g. kidneys with a 219 mm FOV, would otherwise leave no air -> mu_air = NaN)
    cal_over = dict(overrides or {})
    cal_over["recon.fov"] = float(diameter_mm) + 60.0
    vol, z, info = scanner(pj, cfg_files, os.path.join(work_dir, "calib_work"),
                                    -slices * slice_interval / 2, slices * slice_interval / 2,
                                    slices, slice_interval, overrides=cal_over,
                                    search_paths=search_paths, seed=12345, log=log)
    fov, m = info["fov"], info["size"]
    c = (np.arange(m) - (m - 1) / 2) * fov / m
    r = np.sqrt(c[None, :] ** 2 + c[:, None] ** 2)
    mid = vol[slices // 4: 3 * slices // 4]
    water = mid[:, r < 0.35 * diameter_mm / 2]
    air = mid[:, (r > diameter_mm / 2 + 8) & (r < fov / 2 - 8)]
    # radial profile of water to quantify cupping (beam hardening)
    edge = mid[:, (r > 0.75 * diameter_mm / 2) & (r < 0.9 * diameter_mm / 2)]
    if water.size == 0 or air.size == 0:
        raise RuntimeError(f"calibration: no {'water' if water.size == 0 else 'air'} pixels in the "
                           f"{fov:.0f} mm FOV for a {diameter_mm:.0f} mm water cylinder")
    res = {"key": key,
           "mu_water_per_mm": float(water.mean()), "mu_air_per_mm": float(air.mean()),
           "water_noise_sd_per_mm": float(water.std()),
           "cupping_edge_minus_centre_per_mm": float(edge.mean() - water.mean()),
           "phantom_diameter_mm": diameter_mm, "scanner_info": info}
    s = 1000.0 / (res["mu_water_per_mm"] - res["mu_air_per_mm"])
    res["water_noise_sd_HU"] = res["water_noise_sd_per_mm"] * s
    res["cupping_HU"] = res["cupping_edge_minus_centre_per_mm"] * s
    log(f"[calib] mu_water={res['mu_water_per_mm']:.5f}/mm  mu_air={res['mu_air_per_mm']:.6f}/mm  "
        f"noise={res['water_noise_sd_HU']:.1f} HU  cupping(edge-centre)={res['cupping_HU']:.1f} HU")
    with open(cache, "w") as f:
        json.dump(res, f, indent=1)
    return res


def mu_to_hu(mu, calib):
    return 1000.0 * (mu - calib["mu_water_per_mm"]) / (calib["mu_water_per_mm"] - calib["mu_air_per_mm"])
