"""
Run XCIST projection simulation + XCIST FDK reconstruction as a series of
step-and-shoot axial segments and stack the result into one volume.

Why step-and-shoot axial instead of helical?
  gecatsim's helical reconstruction (helical_equiAngle.py) rebins and filters
  the sinogram with pure-Python triple loops (O(views*cols*rows) interpreted
  operations), which is impractically slow for a full-length scan.  The axial
  FDK path (fdk_equiAngle.py + fdk_equiAngle.so) does the backprojection in C.

Geometry conventions (measured with an asymmetric marker phantom, see
LEARNING.md "Orientation calibration"):
  * phantom array [z,y,x] with x/y as written by VoxelPhantom.save_xcist
    reconstructs to XCIST's raw image volume [slice,row,col] with
    row == +y and col == +x (no in-plane flip, pixel j centred at
    (j-(M-1)/2)*fov/M);
  * raw slice s is centred at z = ((K-1)/2 - s)*sliceThickness, i.e. slice 0 is
    the most +z slice  -> we flip the slice axis;
  * phantom.centerOffset[2] = +d moves the phantom content by +d mm in z, so to
    image phantom position z_c at the isocentre we use centerOffset = [0,0,-z_c].
"""
import multiprocessing as mp
import os
import time

import numpy as np

from .phantom import worker_count


def plan_segments(z_min, z_max, slices_per_segment, slice_interval):
    """Tile [z_min, z_max] with axial segments that give a uniform slice grid."""
    K, t = int(slices_per_segment), float(slice_interval)
    length = z_max - z_min
    n_seg = max(1, int(np.ceil(length / (K * t) - 1e-6)))
    n_tot = n_seg * K
    centre = 0.5 * (z_min + z_max)
    z0 = centre - (n_tot - 1) / 2.0 * t
    seg_centres = [z0 + (i * K + (K - 1) / 2.0) * t for i in range(n_seg)]
    z_slices = z0 + np.arange(n_tot) * t
    return seg_centres, z_slices


def _segment_worker(job):
    """Runs in a fresh process: XCIST's C library keeps global phantom state."""
    import gecatsim as xc
    import gecatsim.reconstruction.pyfiles.recon as recon
    from gecatsim.pyfiles.CommonTools import my_path

    for p in job.get("search_paths", []):
        my_path.add_search_path(p)
    ct = xc.CatSim(*job["cfg_files"])
    ct.resultsName = job["results_name"]
    ct.phantom.filename = job["phantom_json"]
    ct.phantom.centerOffset = [0.0, 0.0, -float(job["z_centre"])]
    ct.phantom.projectorNumThreads = job.get("threads", worker_count())
    for k, v in job.get("overrides", {}).items():
        sect, key = k.split(".", 1)
        setattr(getattr(ct, sect), key, v)
    if "seed" in job:
        np.random.seed(job["seed"])
    t0 = time.time()
    ct.run_all()
    t1 = time.time()
    ct.recon.sliceCount = int(job["slices"])
    ct.recon.unit = "/mm"
    ct.do_Recon = 1
    recon.recon(ct)
    t2 = time.time()
    fn = "%s_%dx%dx%d.raw" % (ct.resultsName, ct.recon.imageSize, ct.recon.imageSize, ct.recon.sliceCount)
    img = xc.rawread(fn, [ct.recon.sliceCount, ct.recon.imageSize, ct.recon.imageSize], "float")
    np.save(job["results_name"] + "_mu.npy", img[::-1].astype(np.float32))   # flip -> increasing z
    if not job.get("keep_raw", False):
        for ext in (".air", ".offset", ".scan", ".prep", "_%dx%dx%d.raw" % (
                ct.recon.imageSize, ct.recon.imageSize, ct.recon.sliceCount)):
            try:
                os.remove(ct.resultsName + ext)
            except FileNotFoundError:
                pass
    return {"sim_s": t1 - t0, "recon_s": t2 - t1, "fov": ct.recon.fov, "size": ct.recon.imageSize,
            "kvp_spectrum": ct.protocol.spectrumFilename, "mA": ct.protocol.mA,
            "views": ct.protocol.viewCount, "rows": ct.scanner.detectorRowCount,
            "cols": ct.scanner.detectorColCount, "kernel": ct.recon.kernelType}


def run_axial_series(phantom_json, cfg_files, work_dir, z_min, z_max, slices_per_segment,
                     slice_interval, overrides=None, search_paths=(), keep_raw=False, seed=None,
                     log=print):
    """Simulate + reconstruct; returns (mu volume [z,y,x] in 1/mm, z positions (mm), info dict)."""
    os.makedirs(work_dir, exist_ok=True)
    seg_centres, z_slices = plan_segments(z_min, z_max, slices_per_segment, slice_interval)
    overrides = dict(overrides or {})
    overrides["recon.sliceThickness"] = float(slice_interval)
    log(f"[xcist] {len(seg_centres)} axial segment(s) x {slices_per_segment} slices @ {slice_interval} mm, "
        f"z {z_slices[0]:.2f} .. {z_slices[-1]:.2f} mm")
    ctx = mp.get_context("spawn")
    vols, info = [], None
    for i, zc in enumerate(seg_centres):
        job = dict(cfg_files=[os.path.abspath(c) for c in cfg_files],
                   results_name=os.path.abspath(os.path.join(work_dir, f"seg{i:02d}")),
                   phantom_json=os.path.abspath(phantom_json), z_centre=zc,
                   slices=slices_per_segment, overrides=overrides,
                   search_paths=[os.path.abspath(p) for p in search_paths], keep_raw=keep_raw)
        if seed is not None:
            job["seed"] = int(seed) + i
        t = time.time()
        with ctx.Pool(1) as pool:
            info = pool.apply(_segment_worker, (job,))
        log(f"[xcist] segment {i+1}/{len(seg_centres)} centre z={zc:+.2f} mm: "
            f"sim {info['sim_s']:.0f}s, recon {info['recon_s']:.0f}s (total {time.time()-t:.0f}s)")
        vols.append(np.load(job["results_name"] + "_mu.npy"))
        if not keep_raw:
            os.remove(job["results_name"] + "_mu.npy")
    vol = np.concatenate(vols, axis=0)
    info = dict(info, n_segments=len(seg_centres), segment_centres_mm=[float(z) for z in seg_centres])
    return vol, z_slices, info
