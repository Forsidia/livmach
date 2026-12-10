"""
Validation of a generated synthetic CT case.

1. volume      : dimensions, finite values, HU range, air level
2. hu_accuracy : reconstructed HU vs ground-truth HU computed from the phantom
                 (sum of material fractions * mu_material(E_eff), E_eff chosen so
                 that mu_water(E_eff) equals the calibrated water value), in
                 locally uniform regions, per tissue class
3. geometry    : correlation recon <-> ground truth, and proof that no axis is
                 flipped (the un-flipped ground truth must correlate best)
4. dicom       : read the written series back with pydicom and check UIDs,
                 ordering, IOP/IPP/spacing consistency, rescale and round-trip
                 pixel values, required CT tags
5. slicer      : (optional) load the series with 3D Slicer's own DICOM importer
                 in a headless Slicer and compare dimensions / spacing / origin
"""
import glob
import json
import os
import subprocess
import tempfile

import numpy as np
from scipy import ndimage, optimize


class Report:
    def __init__(self):
        self.items = []

    def check(self, name, ok, detail=""):
        self.items.append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        return ok

    def info(self, name, detail):
        self.items.append({"check": name, "ok": None, "detail": detail})
        print(f"  [INFO] {name}: {detail}")

    @property
    def passed(self):
        return all(i["ok"] is not False for i in self.items)


# ---------------------------------------------------------------- ground truth
def effective_energy(mu_water_per_mm):
    from .xray import mu_per_mm
    f = lambda e: float(mu_per_mm("water", E=e)[0]) - mu_water_per_mm
    return float(optimize.brentq(f, 30.0, 140.0))


def ground_truth_hu(ph, e_eff, recon_xy_mm, z_mm, chunk=16, search_paths=()):
    """Ground-truth HU sampled at the recon voxel centres (trilinear).
    Attenuation from ctsim.xray (the XCIST / NIST tables, no gecatsim needed)."""
    from .xray import mu_per_mm
    mu = {m: float(mu_per_mm(m, search_paths, E=e_eff)[0]) for m in set(ph.materials())}
    mu_w = float(mu_per_mm("water", E=e_eff)[0])
    gt_mu = ph.mu_volume(mu)
    out = np.zeros((len(z_mm), len(recon_xy_mm), len(recon_xy_mm)), np.float32)
    iy = recon_xy_mm / ph.spacing[1] + (ph.shape[1] - 1) / 2
    ix = recon_xy_mm / ph.spacing[2] + (ph.shape[2] - 1) / 2
    IY, IX = np.meshgrid(iy, ix, indexing="ij")
    for k0 in range(0, len(z_mm), chunk):
        zz = np.asarray(z_mm[k0:k0 + chunk])
        iz = zz / ph.spacing[0] + (ph.shape[0] - 1) / 2
        IZ = np.broadcast_to(iz[:, None, None], (len(zz),) + IY.shape)
        coords = np.stack([IZ, np.broadcast_to(IY, IZ.shape), np.broadcast_to(IX, IZ.shape)])
        out[k0:k0 + len(zz)] = ndimage.map_coordinates(gt_mu, coords, order=1, mode="constant", cval=0.0)
    return 1000.0 * (out / mu_w - 1.0), mu, mu_w


# ---------------------------------------------------------------- checks
def check_volume(rep, hu, expected_shape):
    rep.check("volume.shape", tuple(hu.shape) == tuple(expected_shape), f"{hu.shape} expected {expected_shape}")
    bad = int((~np.isfinite(hu)).sum())
    rep.check("volume.finite", bad == 0, "no NaN/Inf" if bad == 0 else f"{bad} NaN/Inf voxels")
    p = np.percentile(hu, [0.01, 1, 50, 99, 99.99])
    rep.check("volume.hu_range_plausible", p[0] > -1500 and p[-1] < 32000,
              f"p0.01={p[0]:.0f} p1={p[1]:.0f} p50={p[2]:.0f} p99={p[3]:.0f} p99.99={p[4]:.0f} HU")


def check_hu_accuracy(rep, hu, gt, classes, body_air_margin=8):
    # air outside the object
    outside = ndimage.binary_erosion(gt < -990, iterations=body_air_margin)
    if outside.sum() > 1000:
        m = float(hu[outside].mean())
        rep.check("hu.air", abs(m + 1000) < 30, f"mean {m:.1f} HU (target -1000 +/- 30), n={int(outside.sum())}")
    # local uniformity of the ground truth (3x3x3 range)
    rng = ndimage.maximum_filter(gt, 3) - ndimage.minimum_filter(gt, 3)
    rows = []
    for name, (lo, hi, tol, max_range) in classes.items():
        sel = (gt >= lo) & (gt < hi) & (rng < max_range)
        sel = ndimage.binary_erosion(sel, iterations=1)
        n = int(sel.sum())
        if n < 200:
            rep.info(f"hu.{name}", f"too few uniform voxels ({n})")
            continue
        g, r = float(gt[sel].mean()), float(hu[sel].mean())
        sd = float(hu[sel].std())
        rows.append((name, g, r, r - g, sd, n))
        rep.check(f"hu.{name}", abs(r - g) <= tol,
                  f"recon {r:.0f} vs ground truth {g:.0f} HU (bias {r-g:+.0f}, tol {tol}); noise SD {sd:.0f} HU; n={n}")
    return rows


def check_geometry(rep, hu, gt):
    sl = np.s_[2:-2]       # ignore first/last slices (cone-beam edge)
    def corr(a, b):
        a, b = a[sl].ravel(), b[sl].ravel()
        a, b = a - a.mean(), b - b.mean()
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
    h = np.clip(hu, -1000, 2000)
    g = np.clip(gt, -1000, 2000)
    c0 = corr(h, g)
    rep.check("geometry.correlation", c0 > 0.9, f"Pearson r(recon, ground truth) = {c0:.4f}")
    for ax, nm in ((2, "x(L-R)"), (1, "y(A-P)"), (0, "z(S-I)")):
        cf = corr(h, np.flip(g, axis=ax))
        rep.check(f"geometry.no_flip_{nm}", c0 > cf + 0.01, f"r={c0:.4f} vs flipped {cf:.4f}")
    # sub-voxel shift estimate via centre of mass of body masks (same threshold on both: lung at about
    # -750 HU must fall on the same side in recon and ground truth)
    cm_r = np.array(ndimage.center_of_mass(hu > -500))
    cm_g = np.array(ndimage.center_of_mass(gt > -500))
    rep.check("geometry.centroid_shift", np.all(np.abs(cm_r - cm_g) < 1.0),
              f"body centroid difference [z,y,x] voxels = {np.round(cm_r - cm_g, 3).tolist()}")
    return c0


def check_dicom(rep, folder, hu_expected, z_expected, spacing_xy, required_uids=None):
    import pydicom
    files = sorted(glob.glob(os.path.join(folder, "*.dcm")))
    rep.check("dicom.count", len(files) == hu_expected.shape[0], f"{len(files)} files, expected {hu_expected.shape[0]}")
    ds = [pydicom.dcmread(f) for f in files]
    for d in ds[:1]:
        rep.check("dicom.file_meta", d.file_meta.TransferSyntaxUID == pydicom.uid.ExplicitVRLittleEndian
                  and d.file_meta.MediaStorageSOPClassUID == pydicom.uid.CTImageStorage,
                  f"TS={d.file_meta.TransferSyntaxUID}, SOPClass=CT Image Storage")
    req = ["PatientName", "PatientID", "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "SOPClassUID",
           "FrameOfReferenceUID", "Modality", "ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing",
           "SliceThickness", "Rows", "Columns", "RescaleIntercept", "RescaleSlope", "InstanceNumber",
           "KVP", "ConvolutionKernel", "ImageType", "BitsAllocated", "PixelRepresentation"]
    missing = sorted({t for d in ds for t in req if t not in d})
    rep.check("dicom.required_tags", not missing, f"missing: {missing}" if missing else f"{len(req)} tags present")
    rep.check("dicom.single_study_series_for",
              len({d.StudyInstanceUID for d in ds}) == 1 and len({d.SeriesInstanceUID for d in ds}) == 1
              and len({d.FrameOfReferenceUID for d in ds}) == 1, "one Study/Series/FrameOfReference UID")
    sops = [d.SOPInstanceUID for d in ds]
    rep.check("dicom.unique_sop_uids", len(set(sops)) == len(sops), f"{len(set(sops))} unique")
    rep.check("dicom.uid_syntax", all(pydicom.uid.UID(u).is_valid for u in sops + [ds[0].StudyInstanceUID,
                                                                                 ds[0].SeriesInstanceUID]),
              "UIDs valid per PS3.5")
    rep.check("dicom.modality_synthetic_flags", all(d.Modality == "CT" and "DERIVED" in d.ImageType
                                                    and "SYNTHETIC" in d.ImageComments for d in ds),
              "Modality CT, ImageType DERIVED, ImageComments marks synthetic")
    iop = np.array([[float(v) for v in d.ImageOrientationPatient] for d in ds])
    rep.check("dicom.orientation", np.allclose(iop, [1, 0, 0, 0, 1, 0]), "IOP = [1,0,0,0,1,0] (axial, LPS)")
    normal = np.cross(iop[0, :3], iop[0, 3:])
    ipp = np.array([[float(v) for v in d.ImagePositionPatient] for d in ds])
    order = np.argsort(ipp @ normal)
    inst = np.array([int(d.InstanceNumber) for d in ds])
    rep.check("dicom.instance_order_matches_geometry", np.array_equal(inst[order], np.arange(1, len(ds) + 1)),
              "InstanceNumber increases with position along slice normal")
    proj = np.sort(ipp @ normal)
    dz = np.diff(proj)
    rep.check("dicom.uniform_spacing", np.allclose(dz, dz[0], atol=1e-3)
              and abs(dz[0] - float(ds[0].SpacingBetweenSlices)) < 1e-3
              and abs(dz[0] - float(ds[0].SliceThickness)) < 1e-3,
              f"slice spacing {dz.min():.4f}..{dz.max():.4f} mm; SpacingBetweenSlices={ds[0].SpacingBetweenSlices}")
    rep.check("dicom.ipp_inplane_constant", np.allclose(ipp[:, :2], ipp[0, :2]), "same x,y origin for all slices")
    rep.check("dicom.z_positions", np.allclose(proj, z_expected, atol=1e-3),
              f"z {proj[0]:.3f} .. {proj[-1]:.3f} mm")
    ps = [float(v) for v in ds[0].PixelSpacing]
    rep.check("dicom.pixel_spacing", np.allclose(ps, [spacing_xy[1], spacing_xy[0]], atol=1e-6),
              f"PixelSpacing {ps}")
    vol = np.stack([ds[i].pixel_array.astype(np.float32) * float(ds[i].RescaleSlope)
                    + float(ds[i].RescaleIntercept) for i in order])
    err = float(np.abs(vol - np.round(hu_expected)).max())
    rep.check("dicom.pixel_roundtrip", err <= 0.5, f"max |decoded HU - volume HU| = {err}")
    return ds[0]


SLICER_SCRIPT = r'''
import json, sys, slicer
from DICOMLib import DICOMUtils
src, out = sys.argv[-2], sys.argv[-1]
res = {}
try:
    with DICOMUtils.TemporaryDICOMDatabase() as db:
        DICOMUtils.importDicom(src, db)
        pats = db.patients()
        ids = DICOMUtils.loadPatientByUID(pats[0])
        vols = [slicer.mrmlScene.GetNodeByID(i) for i in ids]
        vols = [v for v in vols if v and v.IsA("vtkMRMLScalarVolumeNode")]
        v = vols[0]
        import numpy as np
        a = slicer.util.arrayFromVolume(v)
        m = __import__("vtk").vtkMatrix4x4(); v.GetIJKToRASDirectionMatrix(m)
        res = {"n_volumes": len(vols), "dims_zyx": list(a.shape), "spacing": list(v.GetSpacing()),
               "origin_ras": list(v.GetOrigin()), "min": float(a.min()), "max": float(a.max()),
               "mean": float(a.mean()),
               "direction": [[m.GetElement(r, c) for c in range(3)] for r in range(3)]}
except Exception as e:
    res = {"error": repr(e)}
json.dump(res, open(out, "w"))
slicer.app.exit(0)
'''


def check_slicer(rep, folder, hu_expected, origin_lps, spacing_xyz, slicer_exe):
    if not slicer_exe or not os.path.exists(slicer_exe):
        rep.info("slicer.load", f"3D Slicer not found ({slicer_exe}); skipped")
        return None
    with tempfile.TemporaryDirectory() as td:
        sp, op = os.path.join(td, "load.py"), os.path.join(td, "res.json")
        open(sp, "w").write(SLICER_SCRIPT)
        env = dict(os.environ)
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            subprocess.run([slicer_exe, "--no-splash", "--no-main-window",
                            "--python-script", sp, os.path.abspath(folder), op],
                           env=env, timeout=900, capture_output=True)
        except subprocess.TimeoutExpired:
            rep.check("slicer.load", False, "timeout")
            return None
        if not os.path.exists(op):
            rep.check("slicer.load", False, "Slicer produced no result (headless start failed?)")
            return None
        res = json.load(open(op))
    if "error" in res:
        rep.check("slicer.load", False, res["error"])
        return res
    rep.check("slicer.load", res["n_volumes"] == 1, f"{res['n_volumes']} scalar volume loaded by Slicer DICOM module")
    rep.check("slicer.dimensions", res["dims_zyx"] == list(hu_expected.shape), f"{res['dims_zyx']}")
    rep.check("slicer.spacing", np.allclose(res["spacing"], spacing_xyz, atol=1e-4), f"{np.round(res['spacing'], 5).tolist()}")
    exp_ras = [-origin_lps[0], -origin_lps[1], origin_lps[2]]
    rep.check("slicer.origin_ras", np.allclose(res["origin_ras"], exp_ras, atol=1e-3),
              f"{np.round(res['origin_ras'], 3).tolist()} expected {np.round(exp_ras, 3).tolist()}")
    rep.check("slicer.direction", np.allclose(res["direction"], [[-1, 0, 0], [0, -1, 0], [0, 0, 1]]),
              "IJK->RAS direction = LPS identity")
    rep.check("slicer.hu_values", abs(res["mean"] - float(np.round(hu_expected).mean())) < 0.5,
              f"mean {res['mean']:.2f} HU (expected {float(np.round(hu_expected).mean()):.2f})")
    return res
