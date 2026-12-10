"""
Build an XCIST voxel phantom for a user-chosen region of the ICRP Publication 145
mesh phantom (adult male / female, head to toe).

Only the requested region is voxelised, so fine voxels stay cheap:
  * z (scan range) is cropped to the region;
  * in-plane, the phantom keeps the **whole body cross-section** of those slices,
    because x-rays pass through all of it. The region's x/y centre becomes the scanner
    isocentre, and the region's x/y size is what the reconstruction FOV should cover.

Steps
  1. load the tetrahedral mesh (ctsim.icrp_mesh), select tetrahedra overlapping the region
  2. rasterise: label every fine voxel centre (voxel/supersample) with the organ id of
     the tetrahedron containing it (barycentric test, vectorised in numpy)
  3. group organs with identical composition + density into XCIST materials and write
     one XCIST material file each (<out_dir>/materials/icrp_*)
  4. block-average the fine labels per material -> partial-volume fraction maps
     (fraction 1 = the tissue at its ICRP density) -> VoxelPhantom.save_xcist

The ICRP frame is already DICOM LPS (+x Left, +y Posterior, +z Superior, mm after
conversion), verified from organ centroids (liver x<0, spine y>0, brain z high).
"""
import json
import os
import re
import time

import numpy as np

from .icrp_mesh import load_materials, load_mesh
from .phantom import VoxelPhantom, worker_count

ELEMENT_NAMES = {1: "hydrogen", 6: "carbon", 7: "nitrogen", 8: "oxygen", 11: "sodium", 12: "magnesium",
                 15: "phosphorus", 16: "sulfur", 17: "chlorine", 19: "potassium", 20: "calcium",
                 26: "iron", 53: "iodine"}


# ---------------------------------------------------------------------------- rasterisation
_SHARED = {}     # mesh handed to forked workers (copy-on-write, no pickling)


def _slab_worker(task):
    k0, k1 = task
    g = _SHARED
    o = g["origin"].copy()
    o[2] += k0 * g["h"]
    lab = _rasterize_serial(g["nodes"], g["tets"], g["organ"], o, g["h"],
                            (k1 - k0, g["shape"][1], g["shape"][2]), log=None, max_pts=g["max_pts"])
    return k0, lab


def rasterize(nodes, tets, organ, origin_xyz, h, shape_zyx, log=print, workers=None, max_pts=12_000_000):
    """Organ-id label volume [z,y,x] (uint16) sampled at voxel centres origin + i*h.
    Parallel over z-slabs with forked worker processes (workers=None -> all cores minus 2)."""
    import multiprocessing as mp
    workers = int(workers or worker_count())
    nz = shape_zyx[0]
    if workers <= 1 or nz < 2 * workers:
        return _rasterize_serial(nodes, tets, organ, origin_xyz, h, shape_zyx, log=log, max_pts=max_pts)
    origin = np.asarray(origin_xyz, np.float64)
    # pre-select tetrahedra overlapping the whole grid once, so each slab scans fewer
    n_xyz = np.array([shape_zyx[2], shape_zyx[1], nz])
    lo_box, hi_box = origin - h / 2, origin + (n_xyz - 0.5) * h
    keep = []
    for s in range(0, len(tets), 2_000_000):
        V = nodes[tets[s:s + 2_000_000]]
        keep.append(np.nonzero(np.all(V.max(1) >= lo_box, 1) & np.all(V.min(1) <= hi_box, 1))[0] + s)
    keep = np.concatenate(keep)
    _SHARED.update(nodes=nodes, tets=tets[keep], organ=organ[keep], origin=origin, h=h,
                   shape=shape_zyx, max_pts=max_pts)
    nslab = min(nz, workers * 4)
    edges = np.linspace(0, nz, nslab + 1).astype(int)
    tasks = [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    if log:
        log(f"[icrp] rasterising {len(keep):,} tetrahedra into {shape_zyx[2]}x{shape_zyx[1]}x{nz} samples "
            f"@ {h:.3f} mm on {workers} processes ({len(tasks)} slabs)")
    lab = np.zeros(shape_zyx, np.uint16)
    with mp.get_context("fork").Pool(workers) as pool:
        for i, (k0, part) in enumerate(pool.imap_unordered(_slab_worker, tasks), 1):
            lab[k0:k0 + part.shape[0]] = part
            if log and (i % max(1, len(tasks) // 10) == 0 or i == len(tasks)):
                log(f"[icrp]   slabs {i}/{len(tasks)}")
    _SHARED.clear()
    return lab


def _rasterize_serial(nodes, tets, organ, origin_xyz, h, shape_zyx, log=print, max_pts=6_000_000):
    """Single-process rasteriser (one slab or small grids)."""
    nz, ny, nx = shape_zyx
    n_xyz = np.array([nx, ny, nz])
    lab = np.zeros(shape_zyx, np.uint16)
    origin = np.asarray(origin_xyz, np.float64)
    lo_box = origin - h / 2
    hi_box = origin + (n_xyz - 0.5) * h

    # select tetrahedra whose bounding box overlaps the grid (chunked to bound memory)
    sel = []
    for s in range(0, len(tets), 2_000_000):
        V = nodes[tets[s:s + 2_000_000]]
        ok = np.all(V.max(1) >= lo_box, 1) & np.all(V.min(1) <= hi_box, 1)
        sel.append(np.nonzero(ok)[0] + s)
    sel = np.concatenate(sel)
    V = nodes[tets[sel]].astype(np.float64)                       # (k,4,3)
    org = organ[sel]
    i0 = np.ceil((V.min(1) - origin) / h - 1e-9).astype(np.int64)
    i1 = np.floor((V.max(1) - origin) / h + 1e-9).astype(np.int64)
    i0 = np.maximum(i0, 0)
    i1 = np.minimum(i1, n_xyz - 1)
    span = i1 - i0 + 1
    keep = np.all(span > 0, 1)
    V, org, i0, span = V[keep], org[keep], i0[keep], span[keep]
    T = np.stack([V[:, 1] - V[:, 0], V[:, 2] - V[:, 0], V[:, 3] - V[:, 0]], axis=2)   # columns
    det = np.linalg.det(T)
    good = np.abs(det) > 1e-12
    V, org, i0, span, T = V[good], org[good], i0[good], span[good], T[good]
    Tinv = np.linalg.inv(T).astype(np.float32)
    v0 = V[:, 0].astype(np.float32)
    if log:
        log(f"[icrp] rasterising {len(org):,} tetrahedra into {nx}x{ny}x{nz} samples @ {h:.3f} mm")

    # bucket by per-axis power-of-two span, so a candidate block is at most 2x the bbox per axis
    kexp = np.ceil(np.log2(np.maximum(span, 1))).astype(np.int64)            # (k,3)
    key = kexp[:, 0] * 10000 + kexp[:, 1] * 100 + kexp[:, 2]
    eps = 1e-5
    TinvT = np.ascontiguousarray(Tinv.transpose(0, 2, 1))                     # lam = d @ Tinv^T
    order = np.argsort(key, kind="stable")
    ukeys, starts = np.unique(key[order], return_index=True)
    bounds = list(starts) + [len(order)]
    for b, kk in enumerate(ukeys):
        idx = order[bounds[b]:bounds[b + 1]]
        Kx, Ky, Kz = (1 << int(kk // 10000)), (1 << int(kk // 100 % 100)), (1 << int(kk % 100))
        g = np.stack(np.meshgrid(np.arange(Kx), np.arange(Ky), np.arange(Kz), indexing="ij"), -1).reshape(-1, 3)
        chunk = max(1, max_pts // len(g))
        for s in range(0, len(idx), chunk):
            j = idx[s:s + chunk]
            P = i0[j, None, :] + g[None]                                       # (c,G,3) int, x/y/z
            d = (origin + P * h).astype(np.float32) - v0[j, None, :]
            lam = np.matmul(d, TinvT[j])                                       # (c,G,3)
            l0, l1, l2 = lam[..., 0], lam[..., 1], lam[..., 2]
            sp = span[j]
            inside = ((g[None, :, 0] < sp[:, None, 0]) & (g[None, :, 1] < sp[:, None, 1]) &
                      (g[None, :, 2] < sp[:, None, 2]) &
                      (l0 >= -eps) & (l1 >= -eps) & (l2 >= -eps) & (l0 + l1 + l2 <= 1 + eps))
            c, k = np.nonzero(inside)
            p = P[c, k]
            lab[p[:, 2], p[:, 1], p[:, 0]] = org[j][c]
    return lab


# ---------------------------------------------------------------------------- materials
def _slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def group_materials(organ_mats, organ_ids, phantom):
    """Group organ ids with identical (density, composition) -> {material_name: [organ ids]}."""
    groups = {}
    for oid in sorted(organ_ids):
        m = organ_mats[int(oid)]
        key = (round(m["density"], 4),
               tuple(sorted((z, round(f, 4)) for z, f in m["elements"].items())))
        groups.setdefault(key, []).append(int(oid))
    out = {}
    for key, ids in groups.items():
        base = f"icrp_{phantom.lower()}_{_slug(organ_mats[ids[0]]['name'])}"
        name, n = base, 2
        while name in out:
            name, n = f"{base}_{n}", n + 1
        out[name] = ids
    return out


def write_xcist_material(path, name, organ_names, density, elements):
    tot = sum(elements.values())
    lines = ["# ctsim material generated from ICRP Publication 145 (MRCP) media data",
             "# Material name:", f"# {name}",
             "#", "# Organs/tissues using this composition:"]
    lines += [f"#   {n}" for n in organ_names]
    lines += ["", "# Number of elements:", str(len(elements)), "", "# Density:", f"{density}", "",
              "# Atomic number(s) and corresponding mass fraction(s):"]
    for z, f in sorted(elements.items()):
        lines.append(f"{z:<4} {f / tot:.6f}    # {ELEMENT_NAMES.get(z, 'Z=%d' % z)}")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------- builder
def build_icrp_phantom(root, out_dir, basename, center_mm, z_size_mm, voxel_mm=0.5, supersample=2,
                       phantom="AM", inplane="body", box_xy_mm=None, margin_mm=4.0, exclude_organs=(),
                       log=print):
    """center_mm: region centre (x,y,z) in the ICRP/LPS frame (mm); z_size_mm: scan length.
    inplane="body": keep the full body cross-section (physically correct);
    inplane="box": crop x/y to box_xy_mm (faster, but truncates the object)."""
    t0 = time.time()
    nodes, tets, organ = load_mesh(root, phantom)
    mats = load_materials(root, phantom)
    cx, cy, cz = (float(v) for v in center_mm)
    z0, z1 = cz - z_size_mm / 2, cz + z_size_mm / 2

    # in-plane extent: body cross-section within [z0, z1] (symmetric around cx, cy)
    V = nodes[tets]
    inz = np.all(V[:, :, 2].max(1, keepdims=True) >= z0, 1) & np.all(V[:, :, 2].min(1, keepdims=True) <= z1, 1)
    if exclude_organs:
        inz &= ~np.isin(organ, list(exclude_organs))
    pts = V[inz].reshape(-1, 3)
    del V
    if inplane == "box":
        hx, hy = box_xy_mm[0] / 2, box_xy_mm[1] / 2
    else:
        hx = max(cx - pts[:, 0].min(), pts[:, 0].max() - cx) + margin_mm
        hy = max(cy - pts[:, 1].min(), pts[:, 1].max() - cy) + margin_mm
    nx = int(np.ceil(2 * hx / voxel_mm)); ny = int(np.ceil(2 * hy / voxel_mm))
    nz = int(np.ceil(z_size_mm / voxel_mm))
    ss = int(supersample)
    h = voxel_mm / ss
    shape_f = (nz * ss, ny * ss, nx * ss)
    origin = np.array([cx - nx * voxel_mm / 2 + h / 2, cy - ny * voxel_mm / 2 + h / 2,
                       cz - nz * voxel_mm / 2 + h / 2])
    log(f"[icrp] {phantom} region centre ({cx:.1f},{cy:.1f},{cz:.1f}) mm, grid {nx}x{ny}x{nz} @ {voxel_mm} mm "
        f"({nx*voxel_mm:.0f} x {ny*voxel_mm:.0f} x {nz*voxel_mm:.0f} mm), supersample {ss}")
    keep_t = inz if exclude_organs else np.ones(len(tets), bool)
    lab = rasterize(nodes, tets[keep_t], organ[keep_t], origin, h, shape_f, log=log)
    log(f"[icrp] rasterised in {time.time()-t0:.0f} s")

    present = [int(v) for v in np.unique(lab) if v]
    groups = group_materials(mats, present, phantom)
    mat_dir = os.path.join(out_dir, "materials")
    os.makedirs(mat_dir, exist_ok=True)
    lut = np.zeros(int(lab.max()) + 1, np.uint8)
    for i, (name, ids) in enumerate(groups.items(), start=1):
        m = mats[ids[0]]
        write_xcist_material(os.path.join(mat_dir, name), name, [mats[o]["name"] for o in ids],
                             m["density"], m["elements"])
        lut[ids] = i
    mlab = lut[lab]
    del lab

    ph = VoxelPhantom((nz, ny, nx), (voxel_mm,) * 3,
                      description=f"ICRP Publication 145 MRCP-{phantom} region, voxelised by ctsim")
    ph.provenance = {"source": "ICRP Publication 145 adult mesh-type reference computational phantom",
                     "phantom": phantom, "region_center_lps_mm": [cx, cy, cz], "z_size_mm": z_size_mm,
                     "inplane": inplane, "voxel_mm": voxel_mm, "supersample": ss,
                     "grid_center_lps_mm": [cx, cy, cz],
                     "materials": {n: [mats[o]["name"] for o in ids] for n, ids in groups.items()}}
    for i, name in enumerate(groups, start=1):
        frac = (mlab == i).reshape(nz, ss, ny, ss, nx, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        mm = ph.add_map(name, frac, crop=True)
        if mm is not None:
            log(f"[icrp]   {name:45s} {float(frac.sum()) * voxel_mm**3 / 1000:9.2f} cm^3")
    path = ph.save_xcist(out_dir, basename)
    with open(os.path.join(out_dir, basename + "_organs.json"), "w") as f:
        json.dump({"organ_names": {o: mats[o]["name"] for o in present}}, f, indent=1)
    log(f"[icrp] phantom written: {path} ({len(groups)} materials, {time.time()-t0:.0f} s)")
    return path
