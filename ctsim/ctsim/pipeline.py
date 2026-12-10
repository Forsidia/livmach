"""
End-to-end pipeline shared by generate_dental_ct.py and generate_thorax_ct.py.

  baseline phantom (built once, cached in phantom/<name>_baseline/)
    -> optional anomalies (new XCIST phantom per case + ground-truth labels)
    -> HU calibration scan (water cylinder, same scanner config and backend; cached)
    -> CT simulation + reconstruction with the chosen backend:
         fast   (default) ctsim.fastct: polychromatic slice-wise simulation + FBP on the GPU / CPU, seconds
         xcist  XCIST simulation + FDK recon, step-and-shoot axial segments (minutes to hours, CPU)
    -> HU volume -> DICOM series (pydicom)
    -> validation report (+ optional headless 3D Slicer load test)
"""
import datetime
import json
import os
import platform
import shutil
import time

import numpy as np

from . import anomalies as anom
from . import validate as val
from .calibration import calibrate, mu_to_hu
from .dicom_export import write_ct_series
from .phantom import VoxelPhantom

BACKENDS = ("fast", "xcist")


def scanner_for(backend):
    if backend == "fast":
        from .fastct import run_axial_series
    elif backend == "xcist":
        from .xcist_sim import run_axial_series
    else:
        raise ValueError(f"unknown backend '{backend}' (choose from {BACKENDS})")
    return run_axial_series

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _p(path):
    path = os.path.expanduser(os.path.expandvars(path))
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def write_nrrd_labels(path, labels_zyx, origin_lps, spacing_xyz):
    """Label map Slicer can load directly (File > Add Data), aligned with the DICOM series."""
    nz, ny, nx = labels_zyx.shape
    hdr = ("NRRD0004\n# ctsim anomaly ground-truth labels (0=background, i=anomaly i)\n"
           "type: uint8\ndimension: 3\nspace: left-posterior-superior\n"
           f"sizes: {nx} {ny} {nz}\n"
           f"space directions: ({spacing_xyz[0]},0,0) (0,{spacing_xyz[1]},0) (0,0,{spacing_xyz[2]})\n"
           "kinds: domain domain domain\nendian: little\nencoding: raw\n"
           f"space origin: ({origin_lps[0]},{origin_lps[1]},{origin_lps[2]})\n\n")
    with open(path, "wb") as f:
        f.write(hdr.encode())
        f.write(np.ascontiguousarray(labels_zyx, dtype=np.uint8).tobytes())


def save_preview(path, hu, gt, z, title, label="recon"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nz, ny, nx = hu.shape
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    kw = dict(cmap="gray", vmin=-1000, vmax=2000)
    asp = (z[1] - z[0]) / 1.0 if len(z) > 1 else 1
    for r, (vol, name) in enumerate(((hu, label), (gt, "ground truth"))):
        ax[r, 0].imshow(vol[nz // 2], **kw); ax[r, 0].set_title(f"{name}: axial (A up, R left)")
        ax[r, 1].imshow(vol[:, ny // 2, :], origin="lower", aspect=asp * nx / nx, **kw)
        ax[r, 1].set_title("coronal (S up)")
        ax[r, 2].imshow(vol[:, :, nx // 2], origin="lower", aspect=asp, **kw); ax[r, 2].set_title("sagittal (A left)")
    for a in ax.ravel():
        a.axis("off")
    fig.suptitle(title + "  [SYNTHETIC - simulated CT]")
    plt.tight_layout()
    plt.savefig(path, dpi=80)
    plt.close(fig)


def build_baseline(cfg, log=print):
    b = cfg["baseline"]
    js = _p(b["json"])
    if os.path.exists(js):
        return js
    log(f"[baseline] building {js}")
    if b["builder"] == "thorax":
        from .build_thorax import build_thorax_baseline
        return build_thorax_baseline(_p(b["source"]), os.path.dirname(js), os.path.basename(js)[:-5],
                                     tuple(b["z_range_mm"]), b.get("downsample", 2), log=log)
    if b["builder"] == "dental":
        from .build_dental import build_dental_baseline
        kw = {k: v for k, v in b.items() if k in ("grey_air", "grey_soft", "hu_soft", "e_eff_kev", "metal_hu",
                                                 "remove_metal", "metal_dilate_vox", "src_kind")}
        return build_dental_baseline(_p(b["source"]), os.path.dirname(js), os.path.basename(js)[:-5],
                                     search_paths=[_p(p) for p in cfg.get("material_search_paths", [])],
                                     log=log, **kw)
    if b["builder"] == "icrp":
        from .build_icrp import build_icrp_phantom
        kw = {k: v for k, v in b.items() if k in ("voxel_mm", "supersample", "phantom", "inplane",
                                                 "box_xy_mm", "margin_mm", "exclude_organs")}
        return build_icrp_phantom(_p(b["source"]), os.path.dirname(js), os.path.basename(js)[:-5],
                                  b["center_lps_mm"], b["z_size_mm"], log=log, **kw)
    raise ValueError(b["builder"])


def run(config_path, anomalies_path=None, case_name=None, quick=False, keep_raw=False, seed=None,
        slicer_exe=None, skip_slicer=False, backend=None, log=print):
    """backend: fast | xcist (default: the config's "backend", else fast)."""
    t_start = time.time()
    with open(config_path) as f:
        cfg = json.load(f)
    backend = backend or cfg.get("backend", "fast")
    run_axial_series = scanner_for(backend)
    log(f"[ctsim] backend: {backend}")
    search = [_p(p) for p in cfg.get("material_search_paths", [])]
    if search and backend == "xcist":
        from gecatsim.pyfiles.CommonTools import my_path
        for p in search:
            my_path.add_search_path(p)
    cfg_files = [_p(c) for c in cfg["xcist_cfg_files"]]
    scan = dict(cfg["scan"])
    overrides = dict(cfg.get("xcist_overrides", {}))
    if quick:
        scan.update(cfg.get("quick", {}).get("scan", {}))
        overrides.update(cfg.get("quick", {}).get("xcist_overrides", {}))

    # ---- phantom
    baseline_json = build_baseline(cfg, log=log)
    spec = anom.load_spec(anomalies_path) if anomalies_path else None
    case = case_name or (spec.get("case_name") if spec else "baseline")
    if quick:
        case += "_quick"
    if backend != "xcist":
        case += f"_{backend}"
    out_dir = _p(os.path.join(cfg["output_dir"], case))
    if os.path.exists(os.path.join(out_dir, "DICOM")):
        shutil.rmtree(os.path.join(out_dir, "DICOM"))
    os.makedirs(out_dir, exist_ok=True)
    log(f"[case] {case} -> {out_dir}")
    ph = VoxelPhantom.load_xcist(baseline_json)
    anomaly_labels = []
    if spec:
        anomaly_labels = anom.apply_anomalies(ph, spec, log=log)
        phantom_json = ph.save_xcist(os.path.join(out_dir, "phantom"), case)
        with open(os.path.join(out_dir, "anomalies.json"), "w") as f:
            json.dump(spec, f, indent=1)
    else:
        phantom_json = baseline_json

    # ---- calibration
    calib_dir = "_calibration" + ("_quick" if quick else "") + ("" if backend == "xcist" else f"_{backend}")
    calib = calibrate(cfg_files, _p(os.path.join(cfg["output_dir"], calib_dir)),
                      cfg["calibration"]["water_diameter_mm"], scan["slice_interval_mm"],
                      cfg["calibration"].get("slices", 16), overrides=overrides, search_paths=search, log=log,
                      scanner=run_axial_series, backend=backend)

    # ---- simulate + reconstruct
    z0, z1 = scan["z_range_mm"]
    mu, z, info = run_axial_series(phantom_json, cfg_files, os.path.join(out_dir, "work"), z0, z1,
                                   scan["slices_per_segment"], scan["slice_interval_mm"], overrides=overrides,
                                   search_paths=search, keep_raw=keep_raw, seed=seed, log=log)
    if not keep_raw:
        shutil.rmtree(os.path.join(out_dir, "work"), ignore_errors=True)
    hu = mu_to_hu(mu, calib).astype(np.float32)
    if not np.isfinite(hu).all():                      # never write a NaN volume as DICOM (shows black)
        raise RuntimeError(f"non-finite HU in the reconstruction ({int((~np.isfinite(hu)).sum())} voxels); "
                           f"calibration mu_water={calib['mu_water_per_mm']}, mu_air={calib['mu_air_per_mm']}")
    fov, m = info["fov"], info["size"]
    px = fov / m
    xy = (np.arange(m) - (m - 1) / 2) * px

    # ---- DICOM
    d = cfg["dicom"]
    views = info["views"]
    engine = "XCIST" if backend == "xcist" else "ctsim-fast"
    sim_name = ("XCIST polychromatic simulation" if backend == "xcist" else
                f"ctsim fast polychromatic simulation ({info['backend']}, {info['model']})")
    recon_name = "XCIST FDK" if backend == "xcist" else "FBP"
    meta = dict(d, kvp=info.get("kvp", d.get("kvp", 120)), ma=info["mA"], exposure_time_ms=1000, mas=info["mA"] * 1.0,
                kernel=f"{engine}-{info['kernel']}", recon_diameter=fov,
                sid=540.0, sdd=950.0,
                series_description=f"{d['series_description']} [{case}]",
                study_description=d["study_description"],
                software_versions=f"ctsim; {engine}" + (f" gecatsim {_gecatsim_version()}" if backend == "xcist" else ""),
                image_comments=f"case={case}; {info['n_segments']} axial segments; {views} views/rot; "
                               f"HU calibrated on simulated water cylinder D={cfg['calibration']['water_diameter_mm']} mm",
                derivation=f"{sim_name} ({info['kvp_spectrum']}) + {recon_name} ({info['kernel']}) "
                           f"from phantom {os.path.basename(phantom_json)}")
    dcm_dir = os.path.join(out_dir, "DICOM")
    dres = write_ct_series(hu, z, (px, px), dcm_dir, meta, window=tuple(d.get("window", (40, 400))))
    log(f"[dicom] wrote {len(dres['files'])} files to {dcm_dir}")

    # ---- validation
    print("[validate]")
    rep = val.Report()
    e_eff = val.effective_energy(calib["mu_water_per_mm"])
    rep.info("calibration", f"mu_water={calib['mu_water_per_mm']:.5f}/mm -> E_eff={e_eff:.1f} keV; "
                            f"water noise {calib['water_noise_sd_HU']:.1f} HU; cupping {calib['cupping_HU']:.1f} HU")
    gt, mu_mat, _ = val.ground_truth_hu(ph, e_eff, xy, z,
                                        search_paths=search + [os.path.join(os.path.dirname(phantom_json), "materials")])
    val.check_volume(rep, hu, (len(z), m, m))
    hu_rows = val.check_hu_accuracy(rep, hu, gt, cfg["validation"]["hu_classes"])
    val.check_geometry(rep, hu, gt)
    val.check_dicom(rep, dcm_dir, hu, z, (px, px))
    if anomaly_labels:
        lab = anom.labels_to_volume(anomaly_labels, ph.shape)
        # nearest-neighbour resample of labels onto the CT grid
        from scipy import ndimage
        iz = z / ph.spacing[0] + (ph.shape[0] - 1) / 2
        iy = xy / ph.spacing[1] + (ph.shape[1] - 1) / 2
        ix = xy / ph.spacing[2] + (ph.shape[2] - 1) / 2
        IZ, IY, IX = np.meshgrid(iz, iy, ix, indexing="ij")
        lab_ct = ndimage.map_coordinates(lab, [IZ, IY, IX], order=0, mode="constant").astype(np.uint8)
        write_nrrd_labels(os.path.join(out_dir, "anomaly_labels.nrrd"), lab_ct, dres["origin_lps"], dres["spacing_xyz"])
        for l in anomaly_labels:
            sel = lab_ct == l["index"]
            if sel.sum():
                rep.info(f"anomaly.{l['index']}.{l['spec'].get('label', '')}",
                         f"{int(sel.sum())} CT voxels; mean HU recon {hu[sel].mean():.0f} vs ground truth {gt[sel].mean():.0f}")
            else:
                rep.check(f"anomaly.{l['index']}", False, "anomaly not inside the reconstructed volume")
    if not skip_slicer:
        val.check_slicer(rep, dcm_dir, hu, dres["origin_lps"], dres["spacing_xyz"], slicer_exe)
    save_preview(os.path.join(out_dir, "preview.png"), hu, gt, z, f"{cfg['name']} / {case}", label=f"{engine} recon")

    # ---- metadata
    md = {"case": case, "anatomy": cfg["name"], "created": datetime.datetime.now().isoformat(timespec="seconds"),
          "runtime_s": round(time.time() - t_start, 1), "quick_mode": quick,
          "synthetic_notice": f"Simulated CT from a computational phantom ({engine}). Not a clinical acquisition.",
          "backend": backend,
          "phantom_json": os.path.relpath(phantom_json, ROOT), "baseline_json": os.path.relpath(baseline_json, ROOT),
          "phantom_provenance": ph.provenance, "anomalies": spec,
          "xcist_cfg_files": [os.path.relpath(c, ROOT) for c in cfg_files], "xcist_overrides": overrides,
          "scan": scan, "scanner_info": info, "calibration": {k: v for k, v in calib.items() if k != "key"},
          "effective_energy_keV": e_eff, "material_mu_at_Eeff_per_mm": mu_mat,
          "volume": {"shape_zyx": list(hu.shape), "pixel_mm": px, "slice_interval_mm": scan["slice_interval_mm"],
                     "z_first_last_mm": [float(z[0]), float(z[-1])]},
          "dicom": {k: v for k, v in dres.items() if k != "files"},
          "hu_by_class": [dict(zip(("class", "ground_truth", "recon", "bias", "noise_sd", "n"), r)) for r in hu_rows],
          "environment": {"python": platform.python_version(),
                          "gecatsim": _gecatsim_version() if backend == "xcist" else None,
                          "numpy": np.__version__}}
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(md, f, indent=1, default=float)
    with open(os.path.join(out_dir, "validation_report.json"), "w") as f:
        json.dump({"passed": rep.passed, "checks": rep.items}, f, indent=1)
    log(f"[done] {case}: validation {'PASSED' if rep.passed else 'FAILED'}; total {time.time()-t_start:.0f}s")
    return rep.passed, out_dir


def _gecatsim_version():
    try:
        from importlib.metadata import version
        return version("gecatsim")
    except Exception:
        return "unknown"
