"""Gingiva inspection, validation and export: `python -m livmach dental`.

Generates the gingiva of both arches from the extracted teeth and jaws (livmach.dental), validates it and
writes to output/dental/<name>/:
  gingiva_<arch>.obj        surface with one OBJ group per semantic part ("Free gingiva, tooth 11", ...),
                            and the gingival margin and mucogingival junction as line groups
  gingiva_<arch>.npz        verts, faces, face_part, parts (+ landmarks), reloadable with load_npz
  report.json               parameters, mesh counts and timings, validation, anatomical measurements
  *.png                     renders (arch, occlusal, regions, gingiva only, teeth only, close-ups) and
                            bucco-lingual cross-sections through selected teeth
"""
import json
import os
import time

import numpy as np
from scipy import ndimage

from . import geometry as G
from . import dental as D

SECTION_TEETH = {"upper": (11, 13, 14, 16), "lower": (31, 33, 34, 36)}
SECTION_COLORS = {0: (0.12, 0.13, 0.16), D.LAB_TOOTH: (0.96, 0.94, 0.86), D.LAB_BONE: (0.80, 0.70, 0.52),
                  D.LAB_EXCESS: (0.95, 0.60, 0.20), D.LAB_SULCUS: (0.25, 0.55, 0.95)}
for r, n in D.REGIONS.items():
    SECTION_COLORS[D.LAB_GINGIVA + r] = D.REGION_COLORS[n]


# ---------------------------------------------------------------------------------------------- mesh io
def write_obj(path, V, F, face_part, parts, lines=None):
    """OBJ with a group per part (faces sorted by part) and optional line groups {name: (k,2,3) segments}."""
    with open(path, "w") as f:
        f.write("# LivMach procedural gingiva (synthetic anatomy, CC-BY-SA 4.0 derived from Z-Anatomy)\n")
        f.write("# frame: mm, DICOM LPS\n")
        np.savetxt(f, V, fmt="v %.4f %.4f %.4f")
        o = np.argsort(face_part, kind="stable")
        Fs, ps = F[o] + 1, face_part[o]
        cuts = np.flatnonzero(np.diff(ps)) + 1
        for blk in np.split(np.arange(len(Fs)), cuts):
            if len(blk):
                f.write(f"g {parts[ps[blk[0]]].replace(' ', '_')}\n")
                np.savetxt(f, Fs[blk], fmt="f %d %d %d")
        n = len(V)
        for name, seg in (lines or {}).items():
            if len(seg) == 0:
                continue
            f.write(f"g {name}\n")
            np.savetxt(f, seg.reshape(-1, 3), fmt="v %.4f %.4f %.4f")
            idx = n + 1 + np.arange(2 * len(seg)).reshape(-1, 2)
            np.savetxt(f, idx, fmt="l %d %d")
            n += 2 * len(seg)


def read_obj(path):
    """(V, F, face_part, parts, lines) from write_obj's format (group names with underscores restored)."""
    V, F, fp, parts, lines, cur, line_v = [], [], [], [], {}, None, {}
    for ln in open(path):
        if ln.startswith("v "):
            V.append([float(x) for x in ln.split()[1:4]])
        elif ln.startswith("g "):
            cur = ln[2:].strip().replace("_", " ")
        elif ln.startswith("f "):
            if cur not in parts:
                parts.append(cur)
            F.append([int(x.split("/")[0]) - 1 for x in ln.split()[1:4]])
            fp.append(parts.index(cur))
        elif ln.startswith("l "):
            lines.setdefault(cur, []).append([int(x) - 1 for x in ln.split()[1:3]])
    V = np.array(V, np.float32)
    lines = {k: V[np.array(v)] for k, v in lines.items()}
    used = np.unique(np.array(F)) if F else np.zeros(0, int)
    remap = np.full(len(V), -1)
    remap[used] = np.arange(len(used))
    return V[used], remap[np.array(F)].astype(np.int32), np.array(fp, np.uint16), parts, lines


def save_npz(path, res):
    fr = {str(k): dict(centre=f.centre.tolist(), axis=f.axis.tolist(), buccal=f.buccal.tolist(),
                       mesial=f.mesial.tolist(), s_tip=f.s_tip, s_cej=f.s_cej) for k, f in res.frames.items()}
    np.savez_compressed(path, verts=res.verts, faces=res.faces, face_part=res.face_part,
                        parts=json.dumps(res.parts), frames=json.dumps(fr),
                        margin=res.lines["margin"], mgj=res.lines["mgj"], params=json.dumps(res.params.as_dict()))


def load_npz(path):
    d = np.load(path)
    return d["verts"], d["faces"], d["face_part"], json.loads(str(d["parts"]))


# ---------------------------------------------------------------------------------------------- validation
def edge_stats(F):
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key = np.sort(e, 1)
    _, cnt = np.unique(key, axis=0, return_counts=True)
    _, dcnt = np.unique(e, axis=0, return_counts=True)
    return dict(edges=int(len(cnt)), boundary_edges=int((cnt == 1).sum()), nonmanifold_edges=int((cnt > 2).sum()),
                duplicate_directed_edges=int((dcnt > 1).sum()))


def winding_extremes(V, F, h=0.1):
    """(min, max) winding number of the mesh on a grid: a closed, oriented, self-intersection-free surface has
    only 0 and 1. Folds or self-overlaps show as 2 or -1 (volumetric self-intersection test)."""
    lo = V.min(0) - 2 * h
    shape = tuple((np.ceil((V.max(0) + 2 * h - lo) / h).astype(int) + 1)[::-1])
    w = G.winding_raster(V, F, lo, h, shape, counts=True)
    return int(w.min()), int(w.max())


def overlap_mm3(V, F, others, h=0.1):
    """Volume (mm3) of the solid (V, F) inside the union of closed meshes `others` [(V, F)]."""
    lo = V.min(0) - 2 * h
    shape = tuple((np.ceil((V.max(0) + 2 * h - lo) / h).astype(int) + 1)[::-1])
    a = G.winding_raster(V, F, lo, h, shape)
    b = np.zeros(shape, bool)
    for v, f in others:
        v, f = D._oriented(v, f)
        b |= G.winding_raster(v, f, lo, h, shape)
    return float((a & b).sum() * h ** 3)


def measure(res, teeth):
    """Anatomical measurements per tooth on the generated surface (along the buccal / lingual midlines) and per
    papilla, to compare with the parameters and with the literature."""
    from scipy.spatial import cKDTree
    V = res.verts.astype(np.float64)
    p = res.params
    cls = np.array([D.face_class(n) for n in res.parts])[res.face_part]
    vcls_sulc = np.zeros(len(V), bool)
    vcls_sulc[res.faces[cls == "sulcular"].ravel()] = True
    out = {}
    tooth_pts = {}
    for t in teeth:
        v, f = D._oriented(t.verts, t.faces)
        tooth_pts[t.fdi] = cKDTree(D._surface_points(v, f, 0.15))
    for k, fr in res.frames.items():
        s, phi = fr.local(V)
        dt, _ = tooth_pts[k].query(V, distance_upper_bound=5.0)
        rec = {}
        for side, ph0 in (("buccal", 0.0), ("lingual", np.pi)):
            wedge = np.abs(np.angle(np.exp(1j * (phi - ph0)))) < np.radians(8)
            near = wedge & (dt < 0.8)
            if not near.any():
                continue
            top = float(s[near].max())
            margin_target = float(fr.margin(np.array(ph0), p))
            sul = wedge & vcls_sulc & (dt < 0.6)
            ring = wedge & (s < top - 2.0) & (s > top - 3.0)
            rec[side] = dict(margin_above_cej=round(top - fr.s_cej, 2),
                             margin_error=round(top - margin_target, 2),
                             sulcus_gap=round(float(np.median(dt[sul])), 2) if sul.any() else None,
                             sulcus_depth=round(float(top - s[sul].min()), 2) if sul.any() else None,
                             thickness_2_3mm=round(float(dt[ring].max()), 2) if ring.any() else None)
        out[str(k)] = rec
    return out


def validate(res, teeth, bone, h=0.1):
    t0 = time.time()
    V, F = res.verts, res.faces
    comp = G.components(F, len(V))
    _, csize = np.unique(comp, return_counts=True)
    v = dict(**edge_stats(F), watertight=G.is_watertight(F), volume_mm3=round(G.signed_volume(V, F), 1),
             components=int(len(csize)), component_faces=sorted(csize.tolist(), reverse=True)[:5])
    v["winding_min"], v["winding_max"] = winding_extremes(V, F, h)
    v["self_intersection_free"] = v["winding_min"] >= 0 and v["winding_max"] <= 1
    v["tooth_overlap_mm3"] = round(overlap_mm3(V, F, [(t.verts, t.faces) for t in teeth], h), 2)
    v["bone_overlap_mm3"] = round(overlap_mm3(V, F, bone, h), 1)
    v["supracrestal_bone_mm3"] = res.stats["supracrestal_bone_mm3"]
    e = V[F] - np.roll(V[F], 1, axis=1)
    el = np.linalg.norm(e, axis=2)
    v["edge_mm"] = dict(mean=round(float(el.mean()), 3), max=round(float(el.max()), 3))
    v["time_s"] = round(time.time() - t0, 1)
    return v


# ---------------------------------------------------------------------------------------------- renders
def _poly(V, F):
    import pyvista as pv
    return pv.PolyData(np.asarray(V, np.float32), np.hstack([np.full((len(F), 1), 3), F]).ravel())


def render(results, teeth, bones, out, size=(1200, 900)):
    import pyvista as pv
    pv.OFF_SCREEN = True
    files = []
    tp = {a: _poly(*_merge([D._oriented(t.verts, t.faces) for t in teeth[a]])) for a in teeth}
    bp = {a: _poly(*_merge([D._oriented(v, f) for v, f in bones[a]])) for a in bones}
    gp = {}
    for a, r in results.items():
        g = _poly(r.verts, r.faces)
        cls = np.array([D.face_class(n) for n in r.parts])[r.face_part]
        names = list(D.REGION_COLORS)
        g.cell_data["cls"] = np.array([names.index(c) for c in cls])
        gp[a] = g
    allv = np.concatenate([r.verts for r in results.values()])
    c = allv.mean(0)
    lut = pv.LookupTable()
    lut.SetNumberOfTableValues(len(D.REGION_COLORS))
    for i, col in enumerate(D.REGION_COLORS.values()):
        lut.SetTableValue(i, *col, 1.0)
    lut.SetTableRange(0, len(D.REGION_COLORS) - 1)

    def shot(name, items, pos, up, zoom=1.0, focus=None):
        p = pv.Plotter(window_size=size, off_screen=True)
        p.set_background("#1d2027")
        for poly, kw in items:
            p.add_mesh(poly, smooth_shading=True, specular=0.25, **kw)
        f = c if focus is None else focus
        p.camera_position = [tuple(f + np.array(pos)), tuple(f), up]
        p.camera.view_angle = 30
        p.reset_camera_clipping_range()
        p.camera.zoom(zoom)
        fn = os.path.join(out, name + ".png")
        p.screenshot(fn)
        p.close()
        files.append(fn)

    gum, tooth, bone_c = dict(color=(0.90, 0.50, 0.55)), dict(color=(0.96, 0.94, 0.86)), dict(color=(0.80, 0.70, 0.52))
    reg = dict(scalars="cls", cmap=lut, show_scalar_bar=False, clim=(0, len(D.REGION_COLORS) - 1),
               interpolate_before_map=False)
    arches = list(results)
    T = [(tp[a], tooth) for a in arches]
    Gm = [(gp[a], gum) for a in arches]
    B = [(bp[a], bone_c) for a in arches]
    front, side = (0, -160, 0), (-150, -60, 0)
    shot("arch_front", T + Gm, front, (0, 0, 1))
    shot("arch_side", T + Gm, side, (0, 0, 1))
    shot("arch_front_bone", T + Gm + B, front, (0, 0, 1), zoom=0.8)
    shot("regions_front", T + [(gp[a], reg) for a in arches], front, (0, 0, 1))
    shot("regions_side", T + [(gp[a], reg) for a in arches], side, (0, 0, 1))
    shot("gingiva_only", Gm, front, (0, 0, 1))
    shot("teeth_only", T, front, (0, 0, 1))
    for a in arches:
        n = results[a].curve["n"]
        fc = results[a].verts.mean(0)
        shot(f"occlusal_{a}", [(tp[a], tooth), (gp[a], gum)], tuple(n * 140), (0, -1, 0), focus=fc)
        shot(f"occlusal_{a}_regions", [(tp[a], tooth), (gp[a], reg)], tuple(n * 140), (0, -1, 0), focus=fc)
        fr = results[a].frames[SECTION_TEETH[a][0]]
        foc = fr.centre + fr.axis * fr.s_cej
        shot(f"closeup_{a}_incisors", [(tp[a], tooth), (gp[a], gum)], tuple(fr.buccal * 45 + fr.axis * 8),
             tuple(-fr.axis if a == "upper" else fr.axis), focus=foc)
        shot(f"closeup_{a}_incisors_regions", [(tp[a], tooth), (gp[a], reg)], tuple(fr.buccal * 45 + fr.axis * 8),
             tuple(-fr.axis if a == "upper" else fr.axis), focus=foc)
        fr = results[a].frames[SECTION_TEETH[a][3]]
        foc = fr.centre + fr.axis * fr.s_cej
        shot(f"closeup_{a}_molars", [(tp[a], tooth), (gp[a], gum)], tuple(fr.buccal * 45 + fr.axis * 8),
             tuple(-fr.axis if a == "upper" else fr.axis), focus=foc)
    files.append(sections(results, out))
    return files


def _merge(parts):
    off = np.cumsum([0] + [len(v) for v, _ in parts[:-1]])
    return np.concatenate([v for v, _ in parts]), np.concatenate([f + o for (_, f), o in zip(parts, off)])


def section_image(res, k, half=9.0, step=0.05):
    """Bucco-lingual section through tooth k's axis: labels image (rows: along the axis, occlusal up)."""
    fr = res.frames[k]
    u = np.arange(-half, half + step, step)                         # buccal (+) to lingual (-)
    s = np.arange(fr.s_cej - 10.0, fr.s_cej + 7.0, step)
    P = (fr.centre[None, None] + s[:, None, None] * fr.axis + u[None, :, None] * fr.buccal)
    idx = (P - res.origin) / res.h
    img = ndimage.map_coordinates(res.labels, [idx[..., 2], idx[..., 1], idx[..., 0]], order=0, mode="constant")
    return img[::-1], u, s[::-1] - fr.s_cej


def sections(results, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    keys = [(a, k) for a in results for k in SECTION_TEETH[a] if k in results[a].frames]
    fig, axs = plt.subplots(2, max(1, (len(keys) + 1) // 2), figsize=(4.2 * ((len(keys) + 1) // 2), 9.5))
    axs = np.atleast_1d(axs).ravel()
    lut = np.zeros((256, 3))
    for v, col in SECTION_COLORS.items():
        lut[v] = col
    for ax, (a, k) in zip(axs, keys):
        img, u, s = section_image(results[a], k)
        if a == "upper":
            img, s = img[::-1], s[::-1]                              # crown down for the maxilla
        ax.imshow(lut[img], extent=[u[0], u[-1], s[-1], s[0]] if a != "upper" else [u[0], u[-1], s[0], s[-1]],
                  interpolation="nearest", origin="upper" if a != "upper" else "lower")
        fr, p = results[a].frames[k], results[a].params
        ax.axhline(0, color="w", lw=0.6, ls=":")
        ax.axhline(p.margin_above_cej_mm, color="#ffd400", lw=0.6, ls="--")
        ax.set_title(f"{D.tooth_label(k)}\nbuccal ← → {'palatal' if a == 'upper' else 'lingual'}", fontsize=9)
        ax.set_xlabel("mm from axis (+ buccal)")
        ax.set_ylabel("mm from buccal CEJ (dotted); margin target dashed")
        ax.invert_xaxis()
    for ax in axs[len(keys):]:
        ax.axis("off")
    names = {0: "outside", D.LAB_TOOTH: "tooth", D.LAB_BONE: "alveolar bone",
             D.LAB_EXCESS: "source bone above healthy crest (→ soft tissue)", D.LAB_SULCUS: "gingival sulcus"}
    names.update({D.LAB_GINGIVA + r: n.replace("_", " ") for r, n in D.REGIONS.items()})
    fig.legend(handles=[Patch(color=SECTION_COLORS[v], label=n) for v, n in names.items()], loc="lower center",
               ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fn = os.path.join(out, "sections.png")
    fig.savefig(fn, dpi=110)
    plt.close(fig)
    return fn


# ---------------------------------------------------------------------------------------------- CLI
def run(out_dir, h=0.125, params=None, arches=("upper", "lower"), renders=True, log=print):
    os.makedirs(out_dir, exist_ok=True)
    p = params or D.GingivaParams()
    results, teeth, bones, report = {}, {}, {}, {"params": p.as_dict(), "h_mm": h, "arches": {}}
    for a in arches:
        teeth[a], bones[a] = D.load_arch(a)
        r = D.build_arch(teeth[a], bones[a], p, h=h, arch=a, log=log)
        results[a] = r
        write_obj(os.path.join(out_dir, f"gingiva_{a}.obj"), r.verts, r.faces, r.face_part, r.parts,
                  {"Gingival margin": r.lines["margin"], "Mucogingival junction": r.lines["mgj"]})
        save_npz(os.path.join(out_dir, f"gingiva_{a}.npz"), r)
        val = validate(r, teeth[a], bones[a])
        log(f"[dental] {a}: validation {json.dumps(val)}")
        report["arches"][a] = dict(stats=r.stats, validation=val, papillae=r.papillae,
                                   measurements=measure(r, teeth[a]),
                                   parts={n: int((r.face_part == i).sum()) for i, n in enumerate(r.parts)})
    if renders:
        report["renders"] = [os.path.basename(f) for f in render(results, teeth, bones, out_dir)]
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    log(f"[dental] {out_dir}")
    return results, report
