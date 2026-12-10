#!/usr/bin/env python3
"""Regenerate ctsim/data/xray_tables.npz + xcist_materials.json for the fast CT backend (needs gecatsim).

The fast backend (ctsim.fastct) does not need XCIST at run time. It uses these tables, taken from
XCIST / gecatsim (BSD 3-Clause, Copyright 2024 GE Precision HealthCare; cross sections from NIST):
  * mass attenuation coefficients (cm^2/g) of elements Z = 1..92 at 1..150 keV (1 keV steps)
  * x-ray tube spectra tungsten_tar7.0_<kVp>_filt.dat, 70..140 kVp, rebinned to 1 keV
  * bowtie filter profiles (small / medium / large)
  * the definitions (density + composition) of XCIST's material library

    ~/xcist-venv/bin/python ctsim/tools/make_fastct_tables.py
"""
import glob
import json
import os
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "ctsim", "data")


def read_material(path):
    vals = []
    for line in open(path):
        line = line.split("#")[0].strip()
        if line:
            vals.append(line.split())
    n = int(vals[0][0])
    rho = float(vals[1][0])
    comp = {int(v[0]): float(v[1]) for v in vals[2:2 + n]}
    return rho, comp


def main():
    import gecatsim
    from gecatsim.pyfiles.GetMu import GetMu
    G = os.path.dirname(gecatsim.__file__)
    os.makedirs(OUT, exist_ok=True)
    E = np.arange(1, 151, dtype=np.float32)
    tmp = tempfile.mkdtemp()
    mac = np.zeros((93, len(E)), np.float32)
    for z in range(1, 93):
        p = os.path.join(tmp, f"Z{z}")
        with open(p, "w") as f:
            f.write(f"# Z{z}\n\n# Number of elements:\n1\n\n# Density:\n1.0\n\n# Atomic:\n{z} 1.0\n")
        mac[z] = GetMu(p, E)
    spectra = {}
    for kv in range(70, 141, 10):
        a = np.loadtxt(os.path.join(G, "spectrum", f"tungsten_tar7.0_{kv}_filt.dat"), delimiter=",", skiprows=1)
        s = np.zeros(len(E))
        np.add.at(s, np.clip(np.round(a[:, 0]).astype(int) - 1, 0, len(E) - 1), a[:, 1])   # 0.5 keV -> 1 keV bins
        spectra[f"spectrum_{kv}"] = s.astype(np.float32)
    bowties = {}
    for f in glob.glob(os.path.join(G, "bowtie", "*.txt")):
        b = np.loadtxt(f, comments="#")
        bowties[f"bowtie_{os.path.basename(f)[:-4]}"] = b.astype(np.float32)   # angle (rad), al/graphite/cu/ti (cm)
    np.savez_compressed(os.path.join(OUT, "xray_tables.npz"), energy_keV=E, mass_atten_cm2_g=mac,
                        **spectra, **bowties)
    mats = {}
    for f in sorted(os.listdir(os.path.join(G, "material"))):
        p = os.path.join(G, "material", f)
        if os.path.isfile(p) and os.path.getsize(p) < 20000:
            try:
                rho, comp = read_material(p)
                mats[f] = [rho, {str(z): w for z, w in comp.items()}]
            except Exception:
                pass
    with open(os.path.join(OUT, "xcist_materials.json"), "w") as f:
        json.dump(mats, f, indent=0)
    print(f"{OUT}: {len(mats)} materials, spectra {sorted(spectra)}, bowties {sorted(bowties)}")


if __name__ == "__main__":
    main()
