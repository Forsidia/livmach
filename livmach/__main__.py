"""livmach-body command line.

    python -m livmach fetch                 download the Z-Anatomy FBX models (SHA-256 checked)
    python -m livmach extract               Blender (headless): pull the catalogue's organs out of the FBX files
    python -m livmach build                 watertight organ solids -> model/ (+ 2 mm whole-body atlas)
    python -m livmach all                   fetch + extract + build
    python -m livmach view                  interactive 3D viewer with X-ray preview
    python -m livmach xray [--view LAT]     save an X-ray preview PNG
    python -m livmach export-ctsim --name chest --around lung_left,lung_right [--contrast arterial]
    python -m livmach info                  organs, volumes, triangle counts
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
               contrast=a.contrast, contrast_dose=a.contrast_dose)
    return 0


if __name__ == "__main__":
    sys.exit(main())
