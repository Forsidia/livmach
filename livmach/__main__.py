"""LivMach command line.

    python -m livmach fetch                 download the Z-Anatomy FBX models (SHA-256 checked)
    python -m livmach extract               Blender (headless): pull the catalogue's organs out of the FBX files
    python -m livmach build                 watertight organ solids -> model/ (+ 2 mm whole-body atlas)
    python -m livmach all                   fetch + extract + build
    python -m livmach view                  interactive 3D viewer with X-ray preview
    python -m livmach xray [--view LAT]     save an X-ray preview PNG
    python -m livmach export-ctsim --name chest --around lung_left,lung_right [--contrast arterial]
    python -m livmach scan output/ctsim/chest/ctsim_config.json [--quick] [--backend fast|xcist]
    python -m livmach info                  organs, volumes, triangle counts
    python -m livmach dental                gingiva: generate, validate, render, export OBJ (output/dental/)
"""
import argparse
import os
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="livmach", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    p = sub.add_parser("extract"); p.add_argument("--organs", help="comma-separated organ keys (default: all)")
    p = sub.add_parser("build"); p.add_argument("--organs", help="comma-separated organ keys (default: all)")
    p.add_argument("--atlas-mm", type=float, default=2.0)
    p = sub.add_parser("all"); p.add_argument("--atlas-mm", type=float, default=2.0)
    sub.add_parser("view")
    p = sub.add_parser("xray"); p.add_argument("--view", default="AP", choices=["AP", "LAT"])
    p.add_argument("--out", default=None)
    sub.add_parser("info")
    p = sub.add_parser("export-ctsim", help="voxelise a region as an XCIST phantom + ctsim config")
    p.add_argument("--name", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--around", help="comma-separated organ keys: region encloses them")
    g.add_argument("--center", type=float, nargs=3, metavar=("X", "Y", "Z"), help="region centre, mm (model frame)")
    p.add_argument("--z-size", type=float, help="region length along z, mm (with --center; rounded to 32 mm segments)")
    p.add_argument("--voxel", type=float, default=1.0, help="voxel size, mm (default 1.0)")
    p.add_argument("--supersample", type=int, default=2)
    p.add_argument("--out", default=None, help="output folder (default output/ctsim/<name>)")
    p.add_argument("--contrast", default="none", choices=["none", "arterial", "portal_venous"],
                   help="iodinated contrast phase (default none)")
    p.add_argument("--contrast-dose", type=float, default=1.0, help="scale of the contrast iodine amounts (default 1)")
    p.add_argument("--arms", default="up", choices=["up", "down"],
                   help="arms raised out of the field (default, clinical position) or at the sides")
    p.add_argument("--no-detail", action="store_true",
                   help="plain organ solids (no cavity fat, bowel gas, kidney structure, trabecular bone)")
    p = sub.add_parser("scan", help="simulated CT of an exported phantom (bundled ctsim, fast backend by default)")
    p.add_argument("config", help="ctsim_config.json written by export-ctsim")
    p.add_argument("--quick", action="store_true", help="one 32 mm segment, 492 views")
    p.add_argument("--backend", choices=["fast", "xcist"], default=None,
                   help="fast: GPU/CPU, seconds (default); xcist: XCIST/gecatsim, CPU, minutes to hours")
    p.add_argument("--seed", type=int, default=None, help="noise seed")
    p = sub.add_parser("circulation", help="run the 0D circulation model; Wiggers diagram, CSV, summary")
    p.add_argument("--seconds", type=float, default=15.0)
    p.add_argument("--hr", type=float, default=72.0, help="heart rate, bpm (default 72)")
    p.add_argument("--out", default=None, help="output folder (default output/circulation/hr<HR>)")
    p = sub.add_parser("dental", help="generate, validate and render the gingiva (output/dental/<name>/)")
    p.add_argument("--name", default="gingiva")
    p.add_argument("--h", type=float, default=0.125, help="grid spacing, mm (default 0.125)")
    p.add_argument("--arch", choices=["upper", "lower", "both"], default="both")
    p.add_argument("--set", action="append", default=[], metavar="PARAM=VALUE",
                   help="anatomical parameter (livmach.dental.GingivaParams), e.g. --set thickness_scale=1.3")
    p.add_argument("--no-render", action="store_true")
    a = ap.parse_args(argv)

    keys = set(a.organs.split(",")) if getattr(a, "organs", None) else None
    if a.cmd in ("fetch", "all"):
        from .fetch import fetch
        fetch()
    if a.cmd in ("extract", "all"):
        from .extract import extract
        extract(keys)
    if a.cmd in ("build", "all"):
        from .build import build
        from .voxel import build_atlas
        build(keys)
        build_atlas(h=a.atlas_mm)
    if a.cmd == "circulation":
        from .circulation import Circulation, CirculationParams, write_report
        res = Circulation(CirculationParams(hr_bpm=a.hr)).run(a.seconds, every=2)
        out = a.out or os.path.join("output", "circulation", f"hr{a.hr:.0f}")
        png, csv, js, s = write_report(res, out)
        for k, v in s.items():
            print(f"  {k:10s} {v:9.2f}")
        print(f"[circulation] {png}\n[circulation] {csv}\n[circulation] {js}")
        return
    if a.cmd == "dental":
        from .dental import GingivaParams
        from .dental_report import run as run_dental
        kw = {}
        for kv in a.set:
            k, v = kv.split("=", 1)
            cur = getattr(GingivaParams(), k)
            kw[k] = (v.lower() in ("1", "true", "yes")) if isinstance(cur, bool) else type(cur)(v)
        run_dental(os.path.join("output", "dental", a.name), h=a.h, params=GingivaParams(**kw),
                   arches=("upper", "lower") if a.arch == "both" else (a.arch,), renders=not a.no_render)
        return 0
    if a.cmd == "view":
        from .viewer import run
        run()
    if a.cmd == "xray":
        from . import MODEL_DIR
        from .viewer import save_xray
        out = a.out or os.path.join(MODEL_DIR, f"xray_{a.view}.png")
        save_xray(out, a.view)
        print(out)
    if a.cmd == "info":
        from .voxel import Model
        m = Model()
        print(f"{'organ':22s} {'system':12s} {'tissue':14s} {'volume ml':>10s} {'ct tris':>9s} {'view tris':>9s}")
        for o in m.meta["organs"]:
            b = o["build"]
            print(f"{o['key']:22s} {o['system']:12s} {o['tissue']:14s} {b['volume_ml']:10.1f} {b['ct_tris']:9d} {b['view_tris']:9d}")
    if a.cmd == "export-ctsim":
        from .export_ctsim import export, region_around
        from .voxel import Model
        m = Model()
        if a.around:
            center, zs = region_around(m, a.around.split(","))
            zs = a.z_size or zs
        else:
            if not a.z_size:
                ap.error("--center needs --z-size")
            center, zs = a.center, a.z_size
        export(a.name, center, zs, voxel_mm=a.voxel, supersample=a.supersample, out_dir=a.out, model=m,
               contrast=a.contrast, contrast_dose=a.contrast_dose, detail=not a.no_detail, arms=a.arms)
    if a.cmd == "scan":
        from .ctscan import scan
        ok, _ = scan(a.config, quick=a.quick, backend=a.backend, seed=a.seed)
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
