#!/usr/bin/env python3
"""
Download the public anatomical source data used to build the baseline phantoms.

Standard library only.  Each dataset goes into its own directory under
phantom/downloads/.  Downloads are treated as untrusted *data*: they are only
parsed (numpy / pydicom), never executed.

thorax : XCIST official voxelized phantom "Adult_Male_50percentile_Chest_Phantom_1700x1050x900"
         (XCAT-derived, 0.25 mm isotropic, 12 NCAT materials, int8 binary maps)
         https://github.com/xcist/phantoms-voxelized  (BSD-3-Clause, GE HealthCare)
         ~69 MB zip -> ~6.5 GB unzipped.
         If you already have it locally, skip this and set baseline.source in configs/thorax.json.

dental : 3D Slicer sample dataset "CBCTDentalSurgery / PreDentalSurgery" (cone-beam CT of the
         maxillofacial region, 360x360x330 @ 0.5 mm isotropic, GIPL format), served from
         https://github.com/Slicer/SlicerTestingData releases (SHA256-addressed).
         Distributed by the 3D Slicer project for tutorials/testing; check the Slicer project's
         terms before redistributing.  ~20 MB.

Usage:
    python phantom/fetch_source_data.py thorax|dental|all
"""
import argparse
import hashlib
import os
import time
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
DL = os.path.join(HERE, "downloads")

THORAX_ZIP_URL = ("https://github.com/xcist/phantoms-voxelized/raw/HEAD/"
                  "Adult_Male_50percentile_Chest_Phantom_1700x1050x900.zip")
THORAX_DIR = os.path.join(DL, "xcist_chest_male")

DENTAL_SHA256 = "7bfa16945629c319a439f414cfb7edddd2a97ba97753e12eede3b56a0eb09968"
DENTAL_URL = "https://github.com/Slicer/SlicerTestingData/releases/download/SHA256/" + DENTAL_SHA256
DENTAL_FILE = os.path.join(DL, "slicer_predental", "PreDentalSurgery.gipl.gz")


def _get(url, dest, retries=5):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, dest)
            return
        except OSError as e:          # URLError / timeouts / DNS hiccups
            if attempt == retries:
                raise
            print(f"  retry {attempt}/{retries} for {url}: {e}")
            time.sleep(2 * attempt)


def fetch_thorax():
    js = os.path.join(THORAX_DIR, "Adult_Male_50percentile_Chest_Phantom_1700x1050x900",
                      "adult_male_50percentile_chest.json")
    if os.path.exists(js):
        print("[thorax] already present:", js)
        return
    zpath = os.path.join(THORAX_DIR, "chest.zip")
    print("[thorax] downloading", THORAX_ZIP_URL)
    _get(THORAX_ZIP_URL, zpath)
    print("[thorax] extracting (~6.5 GB) ...")
    with zipfile.ZipFile(zpath) as z:
        for m in z.namelist():                       # refuse path traversal
            if m.startswith("/") or ".." in m.split("/"):
                raise RuntimeError("unsafe path in zip: " + m)
        z.extractall(THORAX_DIR)
    os.remove(zpath)
    print("[thorax] done:", js)
    print("[thorax] set baseline.source in configs/thorax.json to this path")


def fetch_dental():
    if not os.path.exists(DENTAL_FILE):
        print("[dental] downloading", DENTAL_URL)
        _get(DENTAL_URL, DENTAL_FILE)
    h = hashlib.sha256(open(DENTAL_FILE, "rb").read()).hexdigest()
    if h != DENTAL_SHA256:
        raise RuntimeError(f"SHA256 mismatch for {DENTAL_FILE}: {h}")
    print("[dental] ok (sha256 verified):", DENTAL_FILE)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=["thorax", "dental", "all"])
    a = ap.parse_args()
    if a.which in ("thorax", "all"):
        fetch_thorax()
    if a.which in ("dental", "all"):
        fetch_dental()
