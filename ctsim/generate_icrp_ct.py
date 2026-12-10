#!/usr/bin/env python3
"""
Generate a synthetic CT DICOM series of an ICRP 145 phantom region (fast backend, or XCIST with --backend xcist).

    python generate_icrp_ct.py                       # full baseline scan
    python generate_icrp_ct.py --quick               # one axial segment, fewer views (smoke test)
    python generate_icrp_ct.py --anomalies configs/anomalies/<case>.json
    python generate_icrp_ct.py --help

Output: output/icrp_jaw/<case>/DICOM/*.dcm  (+ metadata.json, validation_report.json, preview.png,
        anomaly_labels.nrrd for anomaly cases).  Load the DICOM folder in 3D Slicer via
        "Add DICOM Data" > Import.  THE IMAGES ARE SIMULATED, NOT CLINICAL.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ctsim.pipeline import run  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "configs", "icrp_jaw.json"))
    ap.add_argument("--anomalies", help="anomaly spec JSON (see configs/anomalies/)")
    ap.add_argument("--case-name", help="output case folder name (default: baseline or spec case_name)")
    ap.add_argument("--quick", action="store_true", help="single segment, 492 views: fast smoke test")
    ap.add_argument("--seed", type=int, default=None, help="noise seed (reproducible noise realisation)")
    ap.add_argument("--keep-raw", action="store_true", help="keep XCIST air/offset/scan/prep files")
    ap.add_argument("--slicer", default=os.path.expanduser("~/Slicer/Slicer"),
                    help="3D Slicer executable for the headless load test")
    ap.add_argument("--backend", choices=["fast", "xcist"], default=None,
                    help="scan backend: fast (GPU/CPU, default) or xcist (XCIST/gecatsim, slow)")
    ap.add_argument("--skip-slicer", action="store_true", help="skip the headless 3D Slicer load test")
    a = ap.parse_args()
    ok, out = run(a.config, anomalies_path=a.anomalies, case_name=a.case_name, quick=a.quick,
                  keep_raw=a.keep_raw, seed=a.seed, slicer_exe=a.slicer, skip_slicer=a.skip_slicer,
                  backend=a.backend)
    print(f"\nDICOM series: {os.path.join(out, 'DICOM')}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
