"""Build the body model from the extracted Z-Anatomy meshes.

For every organ in the catalogue:
  1. cap open boundary loops (vessel ends, small holes) of each source object
  2. turn the surface into a filled voxel solid at the organ's voxel_mm (per object, or the union of all)
  3. marching cubes -> smooth, closed, outward-oriented surface
  4. quadric decimation -> "ct" mesh (keeps detail, must stay watertight) and "view" mesh (triangle budget)

Output (model/):
  body_model.json   organs, systems, tissues, provenance and attribution
  meshes_ct.npz     <key>_v float32 (n,3) mm, <key>_f int32 (m,3): watertight solids used for scanning
  meshes_view.npz   same keys, lighter meshes for the viewer
  part_labels.npz   source structure of every viewer triangle (hover labels, livmach.labels)
"""
import json
import multiprocessing as mp
import os
import time

import numpy as np

from . import EXTRACT_DIR, MODEL_DIR, geometry as G, tissues
from .catalog import ORGANS, SOURCE_FILES, SYSTEMS
from .labels import build_labels

CT_KEEP = 0.2           # ct mesh keeps ~20 % of the marching-cubes triangles (still sub-voxel accurate)
MIN_PART_TRIS = 4


def workers():
    return max(1, int(os.environ.get("LIVMACH_WORKERS", (os.cpu_count() or 2) - 2)))


def _load(key):
    d = np.load(os.path.join(EXTRACT_DIR, key + ".npz"))
    return d["verts"], d["faces"], d["part"], json.loads(str(d["parts"]))


def _split(verts, faces, part):
    """Per source object: (verts, faces) with compact vertex indices."""
    out = []
    for p in np.unique(part):
        f = faces[part == p]
        if len(f) < MIN_PART_TRIS:
            continue
        u, inv = np.unique(f, return_inverse=True)
        out.append((verts[u], inv.reshape(-1, 3).astype(np.int32)))
    return out


def _solid_mesh(verts, faces, h, close_mm, trim=None):
    mask, origin = G.solidify(verts, faces, h, close_mm)
    if trim:
        from .dental import crest_trim
        idx = np.nonzero(mask)
        cut = crest_trim(np.stack(idx[::-1], 1) * h + origin, trim.split(":")[1])
        mask[tuple(a[cut] for a in idx)] = False
    v, f = G.mask_to_mesh(mask, origin, h)
    return v, f, float(mask.sum()) * h ** 3


def build_procedural(organ, log=print):
    """Organs generated from other organs' source meshes (livmach.dental gingiva). The labelled surface is saved
    as the organ's source (<EXTRACT_DIR>/<key>.npz, same format as an extraction) for the hover labels."""
    t0 = time.time()
    kind, arg = organ["procedural"].split(":")
    if kind != "gingiva":
        raise ValueError(f"unknown procedural organ {organ['procedural']}")
    from . import dental
    res = dental.build_arch(*dental.load_arch(arg), arch=arg, log=log)
    V, F = res.verts, res.faces
    np.savez(os.path.join(EXTRACT_DIR, organ["key"] + ".npz"), verts=V, faces=F, part=res.face_part.astype(np.int32),
             parts=json.dumps([[n, int((res.face_part == i).sum()), 0] for i, n in enumerate(res.parts)]))
    Vc, Fc = G.decimate(V, F, organ.get("ct_tris") or max(organ["view_tris"], int(len(F) * CT_KEEP)))
    if not G.is_watertight(Fc) or G.signed_volume(Vc, Fc) <= 0:
        Vc, Fc = V, F
    Vv, Fv = G.decimate(Vc, Fc, organ["view_tris"])
    info = dict(source_objects=res.parts, source_tris=int(len(F)), mc_tris=int(len(F)), ct_tris=int(len(Fc)),
                view_tris=int(len(Fv)), ct_watertight=bool(G.is_watertight(Fc)),
                volume_ml=round(G.signed_volume(Vc, Fc) / 1000.0, 2),
                bbox_mm=[np.round(Vc.min(0), 1).tolist(), np.round(Vc.max(0), 1).tolist()],
                build_s=round(time.time() - t0, 1), generator=res.stats, params=res.params.as_dict())
    return organ["key"], (Vc, Fc), (Vv, Fv), info


def build_organ(organ, log=print):
    if organ.get("procedural"):
        return build_procedural(organ, log)
    t0 = time.time()
    verts, faces, part, parts = _load(organ["key"])
    h, close = organ["voxel_mm"], organ["close_mm"]
    pieces = [G.cap_holes(v, f) for v, f in _split(verts, faces, part)]
    extra = {}
    if organ["key"] == "body":                          # envelope + detailed face (livmach.face)
        from . import face
        V = np.concatenate([p[0] for p in pieces])
        off = np.cumsum([0] + [len(p[0]) for p in pieces[:-1]])
        F = np.concatenate([p[1] + o for p, o in zip(pieces, off)])
        boxes = {}
        for i, p in enumerate(parts):
            sel = faces[part == i]
            if len(sel):
                P = verts[np.unique(sel)]
                boxes[p[0]] = (P.min(0), P.max(0))
        v, f, vol, extra = face.build_body(V, F, h, close, EXTRACT_DIR, boxes, log)
        solids = [(v, f, vol)]
    elif organ["fill"] == "union":
        V = np.concatenate([p[0] for p in pieces])
        off = np.cumsum([0] + [len(p[0]) for p in pieces[:-1]])
        F = np.concatenate([p[1] + o for p, o in zip(pieces, off)])
        solids = [_solid_mesh(V, F, h, close, organ.get("trim"))]
    else:
        solids = [_solid_mesh(v, f, h, close, organ.get("trim")) for v, f in pieces]
    solids = [s for s in solids if len(s[1])]
    off = np.cumsum([0] + [len(s[0]) for s in solids[:-1]])
    V = np.concatenate([s[0] for s in solids])
    F = np.concatenate([s[1] + o for s, o in zip(solids, off)])
    mc_tris = len(F)
    vol_ml = sum(s[2] for s in solids) / 1000.0         # sum over parts (overlaps counted twice)

    Vc, Fc = G.decimate(V, F, organ.get("ct_tris") or max(organ["view_tris"], int(len(F) * CT_KEEP)))
    if not G.is_watertight(Fc) or G.signed_volume(Vc, Fc) <= 0:
        Vc, Fc = V, F                                    # decimation opened the surface: keep marching cubes
    Vv, Fv = G.decimate(Vc, Fc, organ["view_tris"])
    info = dict(source_objects=[p[0] for p in parts], source_tris=int(len(faces)),
                mc_tris=int(mc_tris), ct_tris=int(len(Fc)), view_tris=int(len(Fv)),
                ct_watertight=bool(G.is_watertight(Fc)), volume_ml=round(vol_ml, 2),
                bbox_mm=[np.round(Vc.min(0), 1).tolist(), np.round(Vc.max(0), 1).tolist()],
                build_s=round(time.time() - t0, 1))
    if organ["key"] == "mandible":
        info["condyles"] = condyles(Vc)
    info.update(extra)
    return organ["key"], (Vc, Fc), (Vv, Fv), info


def condyles(V):
    """Tops of the two mandibular condyles (mm): the highest points of the posterior 15 mm of each ramus. The jaw
    hinges about the line through them (livmach.motion)."""
    out = []
    for side in (V[:, 0] < 0, V[:, 0] > 0):
        P = V[side]
        P = P[P[:, 1] > P[:, 1].max() - 15.0]
        out.append(np.round(P[P[:, 2] > P[:, 2].max() - 2.0].mean(0), 2).tolist())
    return out


def _job(organ):
    return build_organ(organ, log=None)


def build(keys=None, log=print):
    os.makedirs(MODEL_DIR, exist_ok=True)
    organs = [o for o in ORGANS if keys is None or o["key"] in keys]
    t0 = time.time()
    ct_path, view_path = os.path.join(MODEL_DIR, "meshes_ct.npz"), os.path.join(MODEL_DIR, "meshes_view.npz")
    meta_path = os.path.join(MODEL_DIR, "body_model.json")
    # keep organs not rebuilt this time
    ct = dict(np.load(ct_path)) if keys and os.path.exists(ct_path) else {}
    view = dict(np.load(view_path)) if keys and os.path.exists(view_path) else {}
    old = json.load(open(meta_path))["organs"] if keys and os.path.exists(meta_path) else []
    infos = {o["key"]: o.get("build", {}) for o in old}

    # biggest jobs first so the pool stays busy
    def cost(o):
        if o.get("procedural"):
            return 1e12                                  # gingiva: the longest jobs, start them first
        return os.path.getsize(os.path.join(EXTRACT_DIR, o["key"] + ".npz")) / o["voxel_mm"] ** 2
    organs_sorted = sorted(organs, key=lambda o: -cost(o))
    with mp.get_context("fork").Pool(min(workers(), len(organs))) as pool:
        for key, (Vc, Fc), (Vv, Fv), info in pool.imap_unordered(_job, organs_sorted):
            ct[key + "_v"], ct[key + "_f"] = Vc, Fc
            view[key + "_v"], view[key + "_f"] = Vv, Fv
            infos[key] = info
            if log:
                log(f"[build] {key:22s} {len(info['source_objects']):4d} obj  {info['source_tris']:8d} -> "
                    f"ct {info['ct_tris']:7d} ({'closed' if info['ct_watertight'] else 'OPEN'})  "
                    f"view {info['view_tris']:6d}  {info['volume_ml']:9.1f} ml  {info['build_s']:5.1f} s")
    np.savez_compressed(ct_path, **ct)
    np.savez_compressed(view_path, **view)
    build_labels(view, [o["key"] for o in organs], log)
    meta = {
        "name": "livmach",
        "description": "Simplified digital twin of an adult human body: major organs, main circulation, skeleton "
                       "and body envelope, as watertight solids with tissue materials for X-ray / CT simulation.",
        "frame": "mm, DICOM LPS: +x patient Left, +y Posterior, +z Superior; z = 0 at the soles",
        "source": {"dataset": "Z-Anatomy (FBX system models)", "files": {k: v[0] for k, v in SOURCE_FILES.items()},
                   "repository": "https://github.com/LluisV/Z-Anatomy"},
        "attribution": ["Z-Anatomy - The open source atlas of anatomy - CC-BY-SA 4.0",
                        "BodyParts3D - The Database Center for Life Science - CC-BY-SA 2.1 Japan"],
        "license": "CC-BY-SA 4.0 (derived from Z-Anatomy / BodyParts3D)",
        "systems": {k: {"name": v[0], "opacity": v[1]} for k, v in SYSTEMS.items()},
        "tissues": {n: {"label": tissues.LABEL[n], "density_g_cm3": tissues.density(n), "hu_nominal": tissues.hu(n),
                        "composition_mass_fraction": {str(z): round(f, 5) for z, f in tissues.composition(n).items()}}
                    for n in tissues.NAMES},
        "organs": [{**{k: o[k] for k in ("key", "name", "system", "tissue", "color", "order", "shell_mm",
                                         "voxel_mm", "fill", "procedural")}, "build": infos.get(o["key"], {})}
                   for o in ORGANS if o["key"] in infos],
        "built": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1)
    if log:
        n_ct = sum(len(v) for k, v in ct.items() if k.endswith("_f"))
        n_view = sum(len(v) for k, v in view.items() if k.endswith("_f"))
        log(f"[build] {len(meta['organs'])} organs, ct {n_ct:,} tris ({os.path.getsize(ct_path)/1e6:.1f} MB), "
            f"view {n_view:,} tris ({os.path.getsize(view_path)/1e6:.1f} MB), {time.time()-t0:.0f} s")
    return meta_path
