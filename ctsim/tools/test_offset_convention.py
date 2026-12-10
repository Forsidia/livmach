#!/usr/bin/env python3
"""
Regression test for issue #1 (fixed 2026-12-06, see devlog/2026-12-06.md): check XCIST's per-material-map bounding-box
offset convention.  Two bone spheres are stored as *cropped* maps at known off-centre
positions; after simulation + FDK their reconstructed centroids must match.

    python tools/test_offset_convention.py
Expected output: blob centroids (z,y,x mm) ~ (+4,+10,+40) and (-5,-35,-20).
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    from scipy import ndimage
    from ctsim.phantom import VoxelPhantom
    from ctsim.xcist_sim import run_axial_series
    work = os.path.join(ROOT, "output", "_tests", "offset_convention")
    ph = VoxelPhantom((40, 160, 160), (1.0, 1.0, 1.0), "offset convention test")
    z = ph.axis_coords(0)[:, None, None]; y = ph.axis_coords(1)[None, :, None]; x = ph.axis_coords(2)[None, None, :]
    water = ((x ** 2 + y ** 2) < 60 ** 2) & (np.abs(z) < 18)
    m1 = ((x - 40) ** 2 + (y - 10) ** 2 + (z - 4) ** 2) < 6 ** 2
    m2 = ((x + 20) ** 2 + (y + 35) ** 2 + (z + 5) ** 2) < 4 ** 2
    ph.add_map("water", (water & ~m1 & ~m2).astype(np.float32), crop=False)
    ph.add_map("ICRU_skeleton_cortical_bone_adult", m1.astype(np.float32), crop=True)
    ph.add_map("ICRU_skeleton_cortical_bone_adult", m2.astype(np.float32), crop=True)
    pj = ph.save_xcist(os.path.join(work, "phantom"), "offs")
    ov = {"protocol.viewsPerRotation": 360, "protocol.viewCount": 360, "protocol.stopViewId": 359,
          "physics.enableQuantumNoise": 0, "physics.enableElectronicNoise": 0,
          "recon.fov": 200.0, "recon.imageSize": 200}
    cfgs = [os.path.join(ROOT, "configs", c) for c in
            ("Scanner_thorax.cfg", "Protocol_thorax.cfg", "Physics_thorax.cfg", "Recon_thorax.cfg")]
    vol, zz, _ = run_axial_series(pj, cfgs, os.path.join(work, "run"), -12, 12, 24, 1.0, overrides=ov)
    b = vol > 0.035
    lab, n = ndimage.label(b)
    found = []
    for i in range(1, n + 1):
        c = ndimage.center_of_mass(b, lab, i)
        p = (zz[0] + c[0], c[1] - 99.5, c[2] - 99.5)
        found.append(p)
        print("blob centroid z,y,x (mm):", *(round(v, 1) for v in p), "voxels", int((lab == i).sum()))
    ok = n == 2
    for exp in ((4, 10, 40), (-5, -35, -20)):
        ok &= any(max(abs(a - e) for a, e in zip(p, exp)) < 1.0 for p in found)
    print("PASS" if ok else "FAIL: centroids do not match the phantom")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
