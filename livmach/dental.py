"""Dental anatomy: tooth identity (FDI), tooth landmarks and the procedural gingiva (roadmap D1, D2, G1-G4).

Teeth and jaws come from Z-Anatomy (28 teeth, no third molars; maxillae and mandible). Z-Anatomy also has a
"Gingiva" object, but it is a denture-like block: a straight, unscalloped margin that covers half of the
lower crowns and encloses roots and alveolar bone. It is not used. The gingiva here is *derived* from the
teeth and the jaw bone with healthy-adult rules, so it follows every tooth:

Landmarks per tooth (`tooth_frames`)
  axis        principal axis of the tooth solid, pointing to the occlusal / incisal end
  CEJ         cemento-enamel junction: Wheeler crown height below the incisal edge / cusp tip at the buccal and
              lingual midlines, rising by the cervical-line curvature (Wheeler) towards mesial and distal.
              The crown is NOT taken from the mesh (the source teeth have no crown / root split). Checks on the
              Z-Anatomy teeth: crown widths match Wheeler to ~1 mm, the incisors' labio-lingual maximum sits
              at the derived CEJ, and the maxillary alveolar crest lies 1.3-1.8 mm apical to it (healthy).
  frame       buccal and mesial directions from a smooth arch curve through the cervical centres; azimuth
              phi = 0 buccal, +90 mesial, 180 lingual / palatal, -90 distal
  contacts    where adjacent crowns touch: lowest point, bucco-lingual breadth, or the gap if they do not

Gingiva (`build_arch`), on a fine voxel grid of one arch, then marching cubes (geometry.mask_to_mesh)
  margin      gingival margin = CEJ + margin_above_cej at the buccal / lingual zeniths, rising into the
              interdental papillae: the papilla tip is the lower of (just below the contact) and
              (alveolar crest + papilla_max_mm, Tarnow 1992); a col dips under broad (posterior) contacts
  free        knife-edge collar: thickness grows from margin_tissue_mm at the margin to the full gingival
              thickness over free_length_mm; separated from the tooth by the gingival sulcus
  sulcus      a real gap of sulcus_width_mm between tooth and free gingiva from the margin down to
              sulcus_depth_mm; below it the gingiva attaches to the tooth (junctional epithelium /
              connective tissue attachment) down to the alveolar crest
  attached    covers the alveolar process with regional thickness (buccal, lingual, palatal tables) to the
              mucogingival junction (MGJ) at the attached-gingiva width (regional table) + sulcus depth
              apical to the margin; palatally there is no MGJ (the palatal mucosa is masticatory mucosa)
  mucosa      alveolar mucosa: a thinner band apical to the MGJ; the model ends there (cut faces labelled)
  crest       healthy alveolar crest = CEJ - crest_below_cej_mm. Source bone above it (the Z-Anatomy lower
              crest is 0-2.5 mm coronal to the CEJ) counts as supracrestal soft tissue: the gingiva fills it
              and wins over the bone by paint order in the phantom (the bone mesh itself is left to D3)
  smoothness  distances to teeth and bone are combined with a smooth minimum (blend_mm), so the gingiva fills
              the concave corners (papillae, tooth-bone angle) instead of creasing

Everything is deterministic: no random numbers; the same meshes and parameters give the same arrays.
"""
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field, replace

import numpy as np
from scipy import ndimage

from . import EXTRACT_DIR, geometry as G, raster

# ---------------------------------------------------------------------------------------------- tooth identity
TYPES = {"medial incisor": 1, "central incisor": 1, "lateral incisor": 2, "canine": 3, "first premolar": 4,
         "second premolar": 5, "first molar tooth": 6, "second molar tooth": 7, "third molar tooth": 8}
TYPE_NAMES = {1: "central incisor", 2: "lateral incisor", 3: "canine", 4: "first premolar",
              5: "second premolar", 6: "first molar", 7: "second molar", 8: "third molar"}
_NAME = re.compile(r"(Upper|Lower) (.+?)\.([lr])(?:\.\d{3})?")


def fdi(name):
    """FDI two-digit tooth number of a Z-Anatomy tooth object ('Upper first molar tooth.r' -> 16), else None.
    Quadrants: 1 upper right, 2 upper left, 3 lower left, 4 lower right (patient's sides)."""
    m = _NAME.fullmatch(name)
    if not m or m[2] not in TYPES:
        return None
    upper, right = m[1] == "Upper", m[3] == "r"
    q = (1 if right else 2) if upper else (4 if right else 3)
    return 10 * q + TYPES[m[2]]


def is_upper(n):
    return n // 10 in (1, 2)


def tooth_name(n):
    """16 -> 'upper right first molar'"""
    q, t = divmod(n, 10)
    return f"{'upper' if q in (1, 2) else 'lower'} {'right' if q in (1, 4) else 'left'} {TYPE_NAMES[t]}"


def tooth_label(n):
    return f"Tooth {n} ({tooth_name(n)})"


def arch_order(numbers):
    """Teeth of one arch from the patient's right distal end to the left distal end (17..11 21..27)."""
    right = sorted([n for n in numbers if n // 10 in (1, 4)], key=lambda n: -(n % 10))
    left = sorted([n for n in numbers if n // 10 in (2, 3)], key=lambda n: n % 10)
    return right + left


# Wheeler's Dental Anatomy (Nelson & Ash), table of tooth measurements, mm:
# crown length (incisal edge / buccal cusp tip to the cervical line), root length, curvature of the cervical
# line mesial / distal (how far the CEJ rises towards the contact areas)
WHEELER = {
    # (upper, tooth): (crown, root, cervical curvature mesial, distal)
    (True, 1): (10.5, 13.0, 3.5, 2.5), (True, 2): (9.0, 13.0, 3.0, 2.0), (True, 3): (10.0, 17.0, 2.5, 1.5),
    (True, 4): (8.5, 14.0, 1.0, 0.0), (True, 5): (8.5, 14.0, 1.0, 0.0), (True, 6): (7.5, 12.5, 1.0, 0.0),
    (True, 7): (7.0, 11.5, 1.0, 0.0), (True, 8): (6.5, 11.0, 1.0, 0.0),
    (False, 1): (9.0, 12.5, 3.0, 2.0), (False, 2): (9.5, 14.0, 3.0, 2.0), (False, 3): (11.0, 16.0, 2.5, 1.0),
    (False, 4): (8.5, 14.0, 1.0, 0.0), (False, 5): (8.0, 14.5, 1.0, 0.0), (False, 6): (7.5, 14.0, 1.0, 0.0),
    (False, 7): (7.0, 13.0, 1.0, 0.0), (False, 8): (7.0, 11.0, 1.0, 0.0),
}

# Regional anatomy of healthy adult gingiva, mm, by tooth type (1 central incisor .. 8 third molar).
# Attached gingiva width (keratinised width minus sulcus depth): widest at the incisors, narrowest at the
# first premolars (Bowers 1963; Ainamo & Talari 1976; Voigt et al. 1978 for the mandibular lingual side).
AGW_UPPER_BUCCAL = {1: 4.5, 2: 4.0, 3: 3.0, 4: 1.9, 5: 2.2, 6: 2.8, 7: 3.0, 8: 3.0}
AGW_LOWER_BUCCAL = {1: 3.6, 2: 3.6, 3: 2.6, 4: 1.8, 5: 2.0, 6: 2.6, 7: 3.0, 8: 3.0}
AGW_LOWER_LINGUAL = {1: 2.0, 2: 2.2, 3: 2.6, 4: 3.0, 5: 3.4, 6: 4.0, 7: 4.5, 8: 4.5}
# Gingival / masticatory mucosa thickness: buccal ~1 mm, thinnest over the canine eminence, thicker towards
# the molars; palatal 2.5-3.5 mm (Müller et al. 2000; Eger et al. 1996)
THICK_BUCCAL = {1: 1.0, 2: 1.0, 3: 0.9, 4: 1.1, 5: 1.2, 6: 1.4, 7: 1.5, 8: 1.5}
THICK_LINGUAL = {1: 1.0, 2: 1.0, 3: 1.1, 4: 1.2, 5: 1.3, 6: 1.5, 7: 1.6, 8: 1.6}
THICK_PALATAL = {1: 2.0, 2: 2.2, 3: 2.5, 4: 2.8, 5: 2.9, 6: 3.0, 7: 3.2, 8: 3.2}


@dataclass(frozen=True)
class GingivaParams:
    """Anatomical parameters of healthy adult gingiva (mm). Defaults are adult means from the literature."""
    margin_above_cej_mm: float = 1.0      # buccal / lingual gingival margin coronal to the CEJ (0.5-2)
    sulcus_depth_mm: float = 0.7          # histological sulcus depth (Gargiulo et al. 1961: 0.69)
    sulcus_width_mm: float = 0.2          # gap between tooth and free gingiva (a potential space, ~0.15 mm,
                                          # kept just resolvable at the default 0.125 mm grid)
    crest_below_cej_mm: float = 1.7       # healthy alveolar crest apical to the CEJ (1-2; supracrestal
                                          # attachment 2.04 = junctional epithelium 0.97 + connective 1.07)
    margin_tissue_mm: float = 0.3         # free gingiva thickness at the margin (knife edge, rounded)
    free_length_mm: float = 1.5           # distance below the margin over which the collar reaches full thickness
    thickness_scale: float = 1.0          # multiplies the regional thickness tables
    agw_scale: float = 1.0                # multiplies the attached-gingiva width tables
    papilla_max_mm: float = 5.0           # papilla tip at most this far above the interdental crest (Tarnow)
    papilla_gap_mm: float = 0.2           # papilla tip stops this far below the contact
    papilla_scale: float = 1.0            # scales the papilla rise above the margin (1 = fills the embrasure)
    papilla_spread_deg: float = 15.0      # papilla base extends this far around the tooth beyond its proximal face
    col_depth_mm: float = 0.8             # col depth under a broad contact
    col_ref_breadth_mm: float = 4.0       # contact breadth at which the col reaches col_depth_mm
    scallop_scale: float = 1.0            # scales the CEJ (and so the margin) scallop: 0 = flat, 1 = Wheeler
    cej_shape: float = 2.0                # exponent of the scallop profile |sin(phi)|^k (higher = flatter, sharper)
    blend_mm: float = 0.6                 # smooth-minimum radius: how much concave corners are filled
    mucosa_band_mm: float = 3.0           # alveolar mucosa modelled apical to the MGJ
    mucosa_thickness_mm: float = 0.8      # alveolar mucosa thickness
    palatal_extent_mm: float = 10.0       # palatal gingiva / masticatory mucosa modelled from the cervical line
    distal_extent_mm: float = 4.0         # gingiva modelled distal to the last tooth of the arch
    trim_bone_to_crest: bool = True       # source bone above the healthy crest becomes supracrestal soft tissue
    agw_upper_buccal: dict = field(default_factory=lambda: dict(AGW_UPPER_BUCCAL))
    agw_lower_buccal: dict = field(default_factory=lambda: dict(AGW_LOWER_BUCCAL))
    agw_lower_lingual: dict = field(default_factory=lambda: dict(AGW_LOWER_LINGUAL))
    thick_buccal: dict = field(default_factory=lambda: dict(THICK_BUCCAL))
    thick_lingual: dict = field(default_factory=lambda: dict(THICK_LINGUAL))
    thick_palatal: dict = field(default_factory=lambda: dict(THICK_PALATAL))

    def with_(self, **kw):
        return replace(self, **kw)

    def as_dict(self):
        return {k: (dict(v) if isinstance(v, dict) else v) for k, v in asdict(self).items()}


# region classes of gingiva voxels and of mesh faces (stable ids, used in labels, colours and exports)
REGIONS = {1: "free_gingiva", 2: "attached_gingiva", 3: "interdental_gingiva", 4: "alveolar_mucosa"}
SURFACES = {0: "oral", 1: "sulcular", 2: "tooth_attachment", 3: "bone_interface", 4: "model_cut"}
REGION_COLORS = {  # viewer / render colours by face class
    "free_gingiva": (0.95, 0.55, 0.60), "attached_gingiva": (0.86, 0.45, 0.52),
    "interdental_gingiva": (0.98, 0.72, 0.30), "alveolar_mucosa": (0.70, 0.25, 0.40),
    "sulcular": (0.25, 0.55, 0.95), "tooth_attachment": (0.30, 0.85, 0.75), "bone_interface": (0.55, 0.50, 0.45),
    "model_cut": (0.45, 0.45, 0.45),
}


def face_class(name):
    """Region / surface class of a gingiva part name (see GingivaResult.parts)."""
    n = name.lower()
    if "sulcus" in n:
        return "sulcular"
    if "attachment" in n:
        return "tooth_attachment"
    if "on alveolar bone" in n:
        return "bone_interface"
    if "model boundary" in n:
        return "model_cut"
    if "papilla" in n:
        return "interdental_gingiva"
    if "free gingiva" in n:
        return "free_gingiva"
    if "mucosa" in n:
        return "alveolar_mucosa"
    return "attached_gingiva"


# ---------------------------------------------------------------------------------------------- inputs
@dataclass
class Tooth:
    fdi: int
    verts: np.ndarray
    faces: np.ndarray
    name: str = ""


def _oriented(V, F):
    """Closed, outward-oriented copy (mirrored source objects, e.g. Maxilla.l, have inverted winding)."""
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    V, F = G.cap_holes(V, F)
    if G.signed_volume(V, F) < 0:
        F = F[:, ::-1]
    return V, np.ascontiguousarray(F)


def _parts(npz):
    d = np.load(npz)
    parts = json.loads(str(d["parts"]))
    for i, p in enumerate(parts):
        f = d["faces"][d["part"] == i]
        u, inv = np.unique(f, return_inverse=True)
        yield p[0], d["verts"][u], inv.reshape(-1, 3)


def load_arch(arch, extract_dir=EXTRACT_DIR):
    """(teeth, bone parts) of 'upper' or 'lower' from the Blender extraction (organs teeth_<arch>, maxilla /
    mandible). Bone parts are a list of (V, F), one per source object."""
    teeth = [Tooth(fdi(n), v, f, n) for n, v, f in _parts(os.path.join(extract_dir, f"teeth_{arch}.npz"))
             if fdi(n)]
    bone_key = "maxilla" if arch == "upper" else "mandible"
    bone = [(v, f) for _, v, f in _parts(os.path.join(extract_dir, bone_key + ".npz"))]
    return teeth, bone


# ---------------------------------------------------------------------------------------------- landmarks
def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


@dataclass
class ToothFrame:
    fdi: int
    centre: np.ndarray        # centroid of the tooth solid
    axis: np.ndarray          # unit, towards the occlusal / incisal end
    buccal: np.ndarray        # unit, perpendicular to axis
    mesial: np.ndarray        # unit, perpendicular to axis and buccal, towards the midline
    s_tip: float              # incisal edge / highest cusp along the axis, from the centre
    s_cej: float              # CEJ at the buccal midline along the axis
    rise_m: float             # CEJ rise towards mesial (mm) and distal
    rise_d: float
    half_md: float            # half mesio-distal and bucco-lingual width at the cervix
    half_bl: float
    r_buccal: float           # radial distance of the tooth surface at the buccal / lingual CEJ
    r_lingual: float
    u: float = 0.0            # arch position (arc length) of the cervical centre
    sites: list = field(default_factory=list)   # papilla bumps: (phi, amplitude, width, col, col width)

    def local(self, P):
        """(s along the axis, azimuth phi in radians) of points P (n,3)."""
        d = P - self.centre
        s = d @ self.axis
        return s, np.arctan2(d @ self.mesial, d @ self.buccal)

    def cej(self, phi, p):
        sn = np.sin(phi)
        rise = np.where(sn > 0, self.rise_m, self.rise_d) * np.abs(sn) ** p.cej_shape * p.scallop_scale
        return self.s_cej + rise

    def margin(self, phi, p):
        """Gingival margin along the axis at azimuth phi: CEJ + margin_above_cej + papilla bumps - cols."""
        m = self.cej(phi, p) + p.margin_above_cej_mm
        for ph, amp, wid, col, cw in self.sites:
            dphi = np.angle(np.exp(1j * (phi - ph)))
            k = np.where(np.abs(dphi) < wid, np.cos(np.pi * dphi / (2 * wid)) ** 2, 0.0)
            m = m + amp * k
            if col > 0:
                kc = np.where(np.abs(dphi) < cw, np.cos(np.pi * dphi / (2 * cw)) ** 2, 0.0)
                m = m - col * kc
        return m

    def crest(self, phi, p):
        return self.cej(phi, p) - p.crest_below_cej_mm


def _raster_local(V, F, h, pad=1.0):
    lo = np.floor((V.min(0) - pad) / h) * h
    shape = tuple((np.ceil((V.max(0) + pad - lo) / h).astype(int) + 1)[::-1])
    return raster.winding_raster(V.astype(np.float32), F.astype(np.int32), lo, h, shape), lo


def tooth_frames(teeth, h=0.25):
    """ToothFrame per tooth (dict by FDI) and the arch curve {'C','T','N','arc','n','u_mid'} (same arch)."""
    frames, pts = {}, {}
    for t in teeth:
        V, F = _oriented(t.verts, t.faces)
        m, lo = _raster_local(V, F, h)
        P = np.argwhere(m)[:, ::-1] * h + lo
        c = P.mean(0)
        w, U = np.linalg.eigh(np.cov((P - c).T))
        a = U[:, 2]
        if (a[2] > 0) == is_upper(t.fdi):          # occlusal end: down for upper teeth, up for lower teeth
            a = -a
        s = (P - c) @ a
        crown, root, rm, rd = WHEELER[(is_upper(t.fdi), t.fdi % 10)]
        s_tip = float(s.max() + h / 2)
        s_cej = s_tip - crown
        frames[t.fdi] = dict(centre=c, axis=a, s_tip=s_tip, s_cej=s_cej, rise_m=rm, rise_d=rd)
        pts[t.fdi] = P[np.abs(s - s_cej) < 1.0]
    order = arch_order(list(frames))
    q = np.array([pts[n].mean(0) for n in order])
    # occlusal plane through the cervical centres, normal towards the occlusal side
    g = q.mean(0)
    n = np.linalg.svd(q - g)[2][2]
    if n @ np.mean([frames[k]["axis"] for k in order], 0) < 0:
        n = -n
    curve = _arch_curve(q, n, g)
    for k, qi in zip(order, q):
        f = frames[k]
        i = int(np.argmin(np.linalg.norm(curve["C"] - (qi - ((qi - g) @ n) * n), axis=1)))
        a = f["axis"]
        b = _unit(curve["N"][i] - (curve["N"][i] @ a) * a)
        u = float(curve["arc"][i])
        mes = curve["T"][i] * (1.0 if curve["u_mid"] > u else -1.0)
        mes = _unit(mes - (mes @ a) * a - (mes @ b) * b)
        P = pts[k] - f["centre"]
        x, y = P @ b, P @ mes
        r = np.hypot(x, y)
        phi = np.arctan2(y, x)
        rb = float(np.median(r[np.abs(phi) < 0.25])) if np.any(np.abs(phi) < 0.25) else float(np.ptp(x) / 2)
        rl = float(np.median(r[np.abs(phi) > np.pi - 0.25])) if np.any(np.abs(phi) > np.pi - 0.25) else rb
        frames[k] = ToothFrame(fdi=k, centre=f["centre"], axis=a, buccal=b, mesial=mes, s_tip=f["s_tip"],
                               s_cej=f["s_cej"], rise_m=f["rise_m"], rise_d=f["rise_d"],
                               half_md=float(np.ptp(y) / 2), half_bl=float(np.ptp(x) / 2),
                               r_buccal=rb, r_lingual=rl, u=u)
    return frames, curve


def _arch_curve(q, n, g, step=0.2, extend=20.0):
    """Smooth arch curve through the cervical centres q (arch order), in the occlusal plane."""
    from scipy.interpolate import splev, splprep
    p = q - np.outer((q - g) @ n, n)                    # project onto the plane
    tck, _ = splprep(p.T, s=len(p) * 0.5 ** 2, k=3)
    t = np.linspace(0, 1, 2000)
    C = np.array(splev(t, tck)).T
    seg = np.linalg.norm(np.diff(C, axis=0), axis=1)
    arc = np.concatenate([[0], np.cumsum(seg)])
    L = arc[-1]
    s = np.arange(-extend, L + extend + step, step)
    Cs = np.array([np.interp(np.clip(s, 0, L), arc, C[:, j]) for j in range(3)]).T
    T0, T1 = _unit(C[1] - C[0]), _unit(C[-1] - C[-2])
    Cs[s < 0] = C[0] + np.outer(s[s < 0], T0)
    Cs[s > L] = C[-1] + np.outer(s[s > L] - L, T1)
    T = _unit(np.gradient(Cs, axis=0))
    N = _unit(np.cross(T, n))
    if np.mean(np.einsum("ij,ij->i", N, Cs - p.mean(0))) < 0:   # outward = away from the arch centroid
        N = -N
    i11 = len(q) // 2                                            # midline between the two central incisors
    # arc position of every cervical centre
    from scipy.spatial import cKDTree
    _, iq = cKDTree(Cs).query(p)
    u_q = s[iq]
    u_mid = float((u_q[i11 - 1] + u_q[i11]) / 2) if len(q) % 2 == 0 else float(u_q[i11])
    return dict(C=Cs, T=T, N=N, arc=s, n=n, g=g, u_q=u_q, u_mid=u_mid)


def contacts(teeth, frames, h=0.15, tol=0.15, open_gap=1.0):
    """Interproximal contact of every adjacent pair (arch order): dict (a, b) -> {'points', 'gap', 'open',
    'centre', 'breadth', 'below_cej'}. The contact area is where the two crowns come within `tol` mm of their
    closest approach; 'open' when that is more than open_gap mm (a diastema)."""
    from scipy.spatial import cKDTree
    surf = {}
    for t in teeth:
        V, F = _oriented(t.verts, t.faces)
        m, lo = _raster_local(V, F, h, pad=0.5)
        b = m & ~ndimage.binary_erosion(m)
        surf[t.fdi] = np.argwhere(b)[:, ::-1] * h + lo
    order = arch_order(list(frames))
    out = {}
    for a, b in zip(order[:-1], order[1:]):
        dist, _ = cKDTree(surf[b]).query(surf[a], distance_upper_bound=8.0)
        fa = frames[a]
        s, _phi = fa.local(surf[a])
        crown = s > fa.s_cej - 3.0                       # contacts of crowns / necks, not of root apices
        gap = float(dist[crown].min())
        close = crown & (dist <= gap + tol + h)
        P = surf[a][close]
        bs = _unit(frames[a].buccal + frames[b].buccal)
        out[(a, b)] = dict(points=P, gap=gap, open=gap > open_gap, centre=P.mean(0),
                           breadth=float(np.ptp(P @ bs)) + h, below_cej=bool(s[close].min() < fa.s_cej))
    return out


def papilla_sites(frames, cts, p):
    """Fill ToothFrame.sites from the contacts: the papilla of (a, b) peaks under the contact, at
    min(contact - papilla_gap, crest + papilla_max), with a col under broad contacts."""
    for f in frames.values():
        f.sites = []
    info = {}
    for (a, b), c in cts.items():
        rec = {}
        for k in (a, b):
            f = frames[k]
            s, phi = f.local(c["points"])
            ph = float(np.angle(np.mean(np.exp(1j * phi))))
            low = float(s.min())
            crest = float(f.crest(np.array(ph), p))
            tip = min(low - p.papilla_gap_mm, crest + p.papilla_max_mm)
            base = float(f.cej(np.array(ph), p) + p.margin_above_cej_mm)
            # follows the contact down too (crowded source teeth), but never below the CEJ-level margin
            rise = base - (f.s_cej + p.margin_above_cej_mm)
            amp = max(-rise, tip - base) * p.papilla_scale
            corner = np.arctan2(f.half_bl, f.half_md)        # proximal face spans +-corner around phi
            wid = corner + np.radians(p.papilla_spread_deg)
            sc, _ = f.local(c["centre"][None])
            r = float(np.linalg.norm((c["centre"] - f.centre) - sc[0] * f.axis))
            col = 0.0 if c["open"] else p.col_depth_mm * min(1.0, c["breadth"] / p.col_ref_breadth_mm)
            col = min(col, max(amp + rise, 0.0))
            cw = max(np.arctan2(c["breadth"] / 2, max(r, 1.0)), np.radians(5))
            f.sites.append((ph, amp, float(wid), col, float(cw)))
            rec[k] = dict(phi_deg=round(np.degrees(ph), 1), tip_above_cej_b=round(base + amp - col - f.s_cej, 2),
                          tip_above_zenith=round(base + amp - (f.s_cej + p.margin_above_cej_mm), 2),
                          contact_low_above_cej_b=round(low - f.s_cej, 2), col=round(col, 2),
                          crest_above_cej_b=round(crest - f.s_cej, 2))
        info[f"{a}|{b}"] = dict(teeth=rec, gap=round(c["gap"], 2), open=c["open"], breadth=round(c["breadth"], 2),
                                no_interdental_space=c["below_cej"])
    return info


# ---------------------------------------------------------------------------------------------- crest
CREST_RADIUS_MM = 4.0      # bone within this distance of a tooth is alveolar (its crest follows the CEJ)


def supracrestal(P, nearest, frames, p):
    """Which points P (n,3) lie above the healthy alveolar crest of their nearest tooth (index into `frames`,
    255 = none): crest = CEJ - crest_below_cej_mm, following the CEJ scallop."""
    out = np.zeros(len(P), bool)
    for ti, f in enumerate(frames):
        sel = nearest == ti
        if sel.any():
            s, phi = f.local(P[sel])
            out[sel] = s > f.crest(phi, p)
    return out


def crest_trim(P, arch, p=None, extract_dir=EXTRACT_DIR):
    """Bone points P (n,3) of the maxilla / mandible that are above the healthy crest (within CREST_RADIUS_MM of a
    tooth): the jaw build removes them, the gingiva fills them (same rule as build_arch)."""
    from scipy.spatial import cKDTree
    p = p or GingivaParams()
    teeth = load_arch(arch, extract_dir)[0]
    teeth = sorted(teeth, key=lambda t: arch_order([x.fdi for x in teeth]).index(t.fdi))
    frames, _ = tooth_frames(teeth)
    F_list = [frames[t.fdi] for t in teeth]
    pts, lab = [], []
    for ti, t in enumerate(teeth):
        v, f = _oriented(t.verts, t.faces)
        q = _surface_points(v, f)
        pts.append(q)
        lab.append(np.full(len(q), ti))
    d, j = cKDTree(np.concatenate(pts)).query(P, distance_upper_bound=CREST_RADIUS_MM, workers=-1)
    near = np.where(np.isfinite(d), np.concatenate(lab + [[255]])[np.minimum(j, len(np.concatenate(lab)))], 255)
    return supracrestal(P, near, F_list, p)


def _surface_points(V, F, step=0.2):
    T = V[F]
    L = np.max(np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2), 1)
    n_sub = np.maximum(1, np.ceil(L / step)).astype(int)
    pts = [V]
    for n in np.unique(n_sub):
        sel = T[n_sub == n]
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        ok = i + j <= n
        w = np.stack([i[ok], j[ok]], 1) / n
        pts.append((sel[:, None, 0] + w[None, :, :1] * (sel[:, None, 1] - sel[:, None, 0])
                    + w[None, :, 1:] * (sel[:, None, 2] - sel[:, None, 0])).reshape(-1, 3))
    return np.concatenate(pts)


# ---------------------------------------------------------------------------------------------- gingiva
@dataclass
class GingivaResult:
    arch: str
    verts: np.ndarray            # float32 (n,3) mm, watertight outward-oriented surface
    faces: np.ndarray            # int32 (m,3)
    face_part: np.ndarray        # uint16 (m,): index into parts
    parts: list                  # part names ("Free gingiva, tooth 11", "Interdental papilla 11|21", ...)
    labels: np.ndarray           # uint8 voxel grid [z,y,x]: 0 none, 1 tooth, 2 bone, 3 supracrestal bone
                                 # (became soft tissue), 10 + region id gingiva, 20 sulcus
    origin: np.ndarray
    h: float
    frames: dict
    curve: dict
    papillae: dict
    params: GingivaParams
    lines: dict                  # 'margin', 'mgj': (k,2,3) line segments on the surface
    stats: dict


LAB_TOOTH, LAB_BONE, LAB_EXCESS, LAB_GINGIVA, LAB_SULCUS = 1, 2, 3, 10, 20
BONE_CLOSE_MM = 0.75       # morphological closing of the jaw bone parts before use
FIELD_SIGMA_VOX = 0.6      # light smoothing of the constraint field (EDT quantisation), voxels
PALATAL_HEIGHT_MM = 12.0   # palatal tissue modelled up to this far apical of the palatal margin (vault walls)


def _interp_u(u, frames, table):
    """Regional value at arch position u, linear between the teeth (FDI tooth type -> value)."""
    us = np.array([f.u for f in frames])
    vs = np.array([table[f.fdi % 10] for f in frames], float)
    o = np.argsort(us)
    return np.interp(u, us[o], vs[o])


def build_arch(teeth, bone, p=GingivaParams(), h=0.125, arch=None, log=print):
    """Gingiva of one dental arch. teeth: [Tooth]; bone: [(V, F)] parts of the maxilla or mandible."""
    t0 = time.time()
    arch = arch or ("upper" if is_upper(teeth[0].fdi) else "lower")
    upper = arch == "upper"
    teeth = sorted(teeth, key=lambda t: arch_order([x.fdi for x in teeth]).index(t.fdi))
    frames, curve = tooth_frames(teeth)
    cts = contacts(teeth, frames)
    pap = papilla_sites(frames, cts, p)
    order = [t.fdi for t in teeth]
    F_list = [frames[k] for k in order]
    n = curve["n"]
    t_land = time.time() - t0

    # ---- grid: the cervical zone of the arch (+ palatal / mucosa extent)
    ends = []
    for f in F_list:
        r = f.half_bl + (p.palatal_extent_mm if upper else 3.0) + 2.0
        for s in (f.s_cej - 11.0, f.s_cej + 6.0):
            c = f.centre + s * f.axis
            ends += [c - [r, r, 3.0], c + [r, r, 3.0]]
    ends = np.array(ends)
    lo = np.floor((ends.min(0) - 2.0) / h) * h
    hi = ends.max(0) + 2.0
    shape = tuple((np.ceil((hi - lo) / h).astype(int) + 1)[::-1])
    nz, ny, nx = shape
    log and log(f"[gingiva] {arch}: {len(teeth)} teeth, grid {nx}x{ny}x{nz} @ {h} mm "
                f"({nx * ny * nz / 1e6:.0f} M voxels)")

    # ---- teeth: per-tooth exterior distance on a crop, running nearest two and smooth-min sum
    R = 6.0
    tooth_id = np.zeros(shape, np.uint8)
    d1 = np.full(shape, R, np.float32)
    d2 = np.full(shape, R, np.float32)
    i1 = np.full(shape, 255, np.uint8)
    i2 = np.full(shape, 255, np.uint8)
    S = np.zeros(shape, np.float32)
    k = p.blend_mm
    for ti, t in enumerate(teeth):
        V, F = _oriented(t.verts, t.faces)
        a0 = np.clip(np.floor((V.min(0) - R - lo) / h).astype(int), 0, [nx, ny, nz])
        a1 = np.clip(np.ceil((V.max(0) + R - lo) / h).astype(int) + 1, 0, [nx, ny, nz])
        sl = (slice(a0[2], a1[2]), slice(a0[1], a1[1]), slice(a0[0], a1[0]))
        sub = raster.winding_raster(V.astype(np.float32), F.astype(np.int32), lo + a0 * h, h,
                                    (a1[2] - a0[2], a1[1] - a0[1], a1[0] - a0[0]))
        if not sub.any():
            continue
        tooth_id[sl][sub] = ti + 1
        d = np.maximum(raster.edt(~sub, h) - h / 2, 0.0)
        d[sub] = 0.0
        D1, D2, I1, I2 = d1[sl], d2[sl], i1[sl], i2[sl]
        closer = d < D1
        second = ~closer & (d < D2)
        D2[closer], I2[closer] = D1[closer], I1[closer]
        D1[closer], I1[closer] = d[closer], ti
        D2[second], I2[second] = d[second], ti
        S[sl] += np.exp(-d / k)
    teeth_m = tooth_id > 0
    t_teeth = time.time() - t0

    # ---- bone, minus the part above the healthy crest (supracrestal soft tissue, same rule as the jaw build)
    bone_raw = np.zeros(shape, bool)
    for V, F in bone:
        V, F = _oriented(V, F)
        if np.any(V.max(0) < lo) or np.any(V.min(0) > hi):
            continue
        bone_raw |= raster.winding_raster(V.astype(np.float32), F.astype(np.int32), lo, h, shape)
    # fuse the source parts (the two maxillae leave a slit at the intermaxillary suture, small holes elsewhere)
    r_close = BONE_CLOSE_MM
    dil = raster.edt(~bone_raw, h) <= r_close
    bone_raw = (raster.edt(dil, h) > r_close) | bone_raw
    del dil
    bone_raw &= ~teeth_m
    excess = np.zeros(shape, bool)
    if p.trim_bone_to_crest:
        idx = np.nonzero(bone_raw & (d1 < CREST_RADIUS_MM))
        P = np.stack(idx[::-1], 1) * h + lo
        excess[tuple(a[supracrestal(P, i1[idx], F_list, p)] for a in idx)] = True
    support = bone_raw & ~excess
    dB = np.maximum(raster.edt(~support, h) - h / 2, 0.0)
    D = -k * np.log(np.maximum(S + np.exp(-dB / k), 1e-30))      # smooth minimum of teeth and bone distances
    del S
    t_max = max(max(p.thick_palatal.values()), max(p.thick_buccal.values()),
                max(p.thick_lingual.values())) * p.thickness_scale + 0.5
    cand = ~teeth_m & ~support & (D <= t_max)
    if upper:
        # palatal tissue only on the oral side: no bone between the voxel and the occlusal plane (otherwise
        # the thin palate gets "gingiva" on its nasal side and on the sinus walls). Grid axis nearest to n.
        ax = int(np.argmax(np.abs(n)))
        zax = 2 - ax                                                  # numpy axis of the grid (z, y, x)
        flip = n[ax] > 0                                              # occlusal side at high index
        roots = np.zeros(shape, bool)                                 # roots block too (not crowns: cingulum)
        tix = np.nonzero(teeth_m)
        tid = tooth_id[tix].astype(int) - 1
        tP = np.stack(tix[::-1], 1) * h + lo
        for ti, f in enumerate(F_list):
            sel = tid == ti
            if sel.any():
                roots[tuple(a[sel] for a in tix)] = f.local(tP[sel])[0] < f.s_cej - 2.0
        del tix, tid, tP
        sup = support | roots
        sup = np.flip(sup, zax) if flip else sup
        blocked = np.logical_or.accumulate(sup, axis=zax)
        oral = ~(np.flip(blocked, zax) if flip else blocked)
        del sup, blocked
    idx = np.nonzero(cand)
    P = np.stack(idx[::-1], 1).astype(np.float64) * h + lo
    log and log(f"[gingiva] {arch}: {len(P) / 1e6:.1f} M candidate voxels, supracrestal bone "
                f"{excess.sum() * h ** 3:.0f} mm3")

    # ---- per candidate: blended height below the margin of the two nearest teeth
    c_d1, c_d2, c_i1, c_i2 = d1[idx], d2[idx], i1[idx], i2[idx]
    y_parts, w_parts, crest_rel = [], [], np.zeros(len(P))
    for which, (ii, dd) in enumerate(((c_i1, c_d1), (c_i2, c_d2))):
        y = np.zeros(len(P))
        for ti, k_ in enumerate(order):
            sel = ii == ti
            if sel.any():
                s, phi = frames[k_].local(P[sel])
                y[sel] = frames[k_].margin(phi, p) - s
                if which == 0:
                    crest_rel[sel] = s - frames[k_].crest(phi, p)
        w = np.where(ii < 255, np.exp(-dd / 0.5), 0.0)
        y_parts.append(y)
        w_parts.append(w)
    y = (y_parts[0] * w_parts[0] + y_parts[1] * w_parts[1]) / np.maximum(w_parts[0] + w_parts[1], 1e-12)
    del y_parts, w_parts

    # ---- arch coordinates: position u along the arch, lateral offset w (+ buccal), apical height
    from scipy.spatial import cKDTree
    pp = P - np.outer((P - curve["g"]) @ n, n)
    _, ic = cKDTree(curve["C"]).query(pp, workers=-1)
    u = curve["arc"][ic]
    w = np.einsum("ij,ij->i", pp - curve["C"][ic], curve["N"][ic])
    height = P @ n                                                  # towards the occlusal plane
    del pp, ic

    def zen(phi0, radius):
        return np.array([(f.centre + f.margin(np.array(phi0), p) * f.axis
                          + radius(f) * np.cos(phi0) * f.buccal) @ n for f in F_list])
    us = np.array([f.u for f in F_list])
    o = np.argsort(us)
    ref_b = np.interp(u, us[o], zen(0.0, lambda f: f.r_buccal)[o])
    ref_l = np.interp(u, us[o], zen(np.pi, lambda f: f.r_lingual)[o])
    y_b, y_l = ref_b - height, ref_l - height                       # apical distance from the margin zenith line
    wb = np.interp(u, us[o], np.array([f.r_buccal for f in F_list])[o])
    wl = np.interp(u, us[o], np.array([f.r_lingual for f in F_list])[o])
    buccal = w >= 0

    agw_b = _interp_u(u, F_list, p.agw_upper_buccal if upper else p.agw_lower_buccal) * p.agw_scale
    kgw_b = agw_b + p.sulcus_depth_mm
    if upper:
        kgw_l = np.full(len(P), np.inf)
    else:
        kgw_l = _interp_u(u, F_list, p.agw_lower_lingual) * p.agw_scale + p.sulcus_depth_mm
    y_side = np.where(buccal, y_b, y_l)
    kgw = np.where(buccal, kgw_b, kgw_l)

    # ---- local thickness: buccal / lingual (palatal) tables, blended across the crest; thinner mucosa
    tb = _interp_u(u, F_list, p.thick_buccal)
    tl = _interp_u(u, F_list, p.thick_palatal if upper else p.thick_lingual)
    sb = _smoothstep((w + 1.5) / 3.0)
    thick = (sb * tb + (1 - sb) * tl) * p.thickness_scale
    beta = np.where(np.isfinite(kgw), _smoothstep((y_side - kgw + 0.5) / 1.0), 0.0)
    thick = thick * (1 - beta) + p.mucosa_thickness_mm * beta
    # knife-edge collar near the margin
    tm = p.sulcus_width_mm + p.margin_tissue_mm
    T = tm + (np.maximum(thick, tm) - tm) * _smoothstep(y / p.free_length_mm)
    Dc = D[idx]
    del D

    # ---- constraint field: tissue where every constraint is <= 0; the surface is the zero level of the max,
    # so it lands between voxels (no terraces) and creases only where two constraints meet (margin, sulcus)
    g_shape = np.maximum(Dc - T, -y)                                # thickness / knife edge, below the margin
    g_sulcus = np.minimum(p.sulcus_width_mm - c_d1, p.sulcus_depth_mm - y)   # > 0 inside the sulcus gap
    g_apical = np.where(buccal | (not upper), y_side - (kgw + p.mucosa_band_mm), -1.0)
    g_palatal = np.where(buccal | (not upper), -1.0,
                         np.maximum(-w - (wl + p.palatal_extent_mm), y_l - PALATAL_HEIGHT_MM))
    g_distal = np.maximum(us.min() - p.distal_extent_mm - u, u - us.max() - p.distal_extent_mm)
    g_extent = np.maximum.reduce([g_apical, g_palatal, g_distal])
    if upper:
        o_ok = oral[idx] | buccal
        g_extent = np.where(o_ok, g_extent, np.maximum(g_extent, h / 2))
        del oral
    g = np.maximum.reduce([g_shape, g_sulcus, g_extent, -c_d1, -dB[idx]])
    tissue = g < 0
    sulcus = (g_sulcus > 0) & (y >= 0) & (g_extent < 0) & (Dc <= T + h)
    near_cut = (np.maximum(g_shape, g_sulcus) < 0) & (g_extent >= 0)

    # ---- regions
    adj = {(order.index(a), order.index(b)) for a, b in cts} | {(order.index(b), order.index(a)) for a, b in cts}
    pair = np.array([(int(x), int(z)) in adj for x, z in zip(c_i1, c_i2)]) if len(P) else np.zeros(0, bool)
    inside_arch = (w <= wb) & (-w <= wl)
    interdental = pair & (c_d1 <= 2.5) & (c_d2 <= 2.5) & inside_arch & (crest_rel > -0.5)
    region = np.full(len(P), 2, np.uint8)
    region[y <= p.sulcus_depth_mm] = 1
    region[interdental] = 3
    region[np.isfinite(kgw) & (y_side > kgw) & ~interdental] = 4

    labels = np.zeros(shape, np.uint8)
    labels[support] = LAB_BONE
    labels[excess] = LAB_EXCESS
    labels[teeth_m] = LAB_TOOTH
    labels[tuple(a[tissue] for a in idx)] = LAB_GINGIVA + region[tissue]
    field_ = np.full(shape, np.float32(h), np.float32)              # outside the candidates: no tissue
    field_[idx] = np.maximum(g, -t_max).astype(np.float32)
    # keep the main tissue body (the rules can leave specks in odd corners); report what was dropped
    gm = labels >= LAB_GINGIVA
    lab_cc, ncc = ndimage.label(gm)
    dropped = 0
    if ncc > 1:
        sizes = ndimage.sum(gm, lab_cc, range(1, ncc + 1))
        keep = np.zeros(ncc + 1, bool)
        keep[1:] = sizes >= sizes.max() * 0.05
        drop = gm & ~keep[lab_cc]
        dropped = int(drop.sum())
        labels[drop] = 0
        field_[drop] = h
        gm = labels >= LAB_GINGIVA
    del lab_cc
    labels[tuple(a[sulcus] for a in idx)] = LAB_SULCUS
    t_field = time.time() - t0

    # ---- surface: zero level of the constraint field
    V, F = G.field_to_mesh(ndimage.gaussian_filter(field_, FIELD_SIGMA_VOX), lo, h)
    del field_
    V, F, _ = G.drop_small_components(V, F, 100)
    t_mesh = time.time() - t0
    # nearest-tooth / region / surface class per face
    fc = V[F].mean(1).astype(np.float64)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fn = _unit(fn.astype(np.float64) + 1e-12)

    def sample(grid, X):
        j = np.rint((X - lo) / h).astype(int)
        j = np.clip(j, 0, [nx - 1, ny - 1, nz - 1])
        return grid[j[:, 2], j[:, 1], j[:, 0]]
    ins = fc - 0.6 * h * fn
    reg = sample(labels, ins).astype(int) - LAB_GINGIVA
    bad = (reg < 1) | (reg > 4)
    if bad.any():                                                    # sample landed outside: nearest tissue voxel
        tv = np.argwhere(gm & ~ndimage.binary_erosion(gm))
        _, j = cKDTree(tv[:, ::-1] * h + lo).query(fc[bad], workers=-1)
        reg[bad] = labels[tuple(tv[j].T)] - LAB_GINGIVA
    out = fc + 0.6 * h * fn
    fd1, fdB, fi1 = sample(d1, fc), sample(dB, fc), sample(i1, fc)
    cut_m = np.zeros(shape, bool)
    cut_m[tuple(a[near_cut] for a in idx)] = True
    surf = np.zeros(len(F), np.uint8)
    beyond = sample(labels, out)
    surf[(beyond == LAB_SULCUS) | ((fd1 <= p.sulcus_width_mm + h) & (reg == 1))] = 1
    surf[(fd1 <= 0.75 * h) & (surf == 0)] = 2
    surf[(surf == 0) & (fdB <= 0.75 * h)] = 3
    surf[(surf == 0) & sample(cut_m, out)] = 4
    # tooth of each face (FDI) and papilla pair
    fi2 = sample(i2, fc)

    names, part = {}, np.zeros(len(F), np.uint16)
    side_name = ("maxillary" if upper else "mandibular")
    fcp = fc - np.outer((fc - curve["g"]) @ n, n)
    _, jc = cKDTree(curve["C"]).query(fcp, workers=-1)
    fw = np.einsum("ij,ij->i", fcp - curve["C"][jc], curve["N"][jc])
    tooth_of = np.array([order[i] if i < len(order) else 0 for i in range(256)])
    fdi1, fdi2 = tooth_of[fi1], tooth_of[fi2]
    far = fdi1 == 0
    if far.any():
        fu = curve["arc"][jc[far]]
        fdi1[far] = np.array(order)[np.argmin(np.abs(fu[:, None] - np.array([f.u for f in F_list])[None]), 1)]

    def nm(r, s, a, b, wj):
        side = "buccal" if wj >= 0 else ("palatal" if upper else "lingual")
        if s == 1:
            return f"Gingival sulcus (sulcular epithelium), tooth {a}"
        if s == 2:
            return f"Gingival attachment (junctional epithelium / connective tissue), tooth {a}"
        if s == 3:
            return f"Gingiva on alveolar bone ({side_name} {side})"
        if s == 4:
            return f"Model boundary ({side_name} {side} mucosa continues)"
        if r == 3 and b:
            x, z = sorted((a, b), key=order.index)
            return f"Interdental papilla {x}|{z}"
        if r == 1:
            return f"Free gingiva, tooth {a}"
        if r == 4:
            return f"Alveolar mucosa ({side_name} {side})"
        return f"Attached gingiva ({side_name} {side})"
    key = np.stack([reg, surf, fdi1, np.where(reg == 3, fdi2, 0), (fw >= 0).astype(int)], 1)
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    part_names = []
    for r, s, a, b, wpos in uk:
        nme = nm(int(r), int(s), int(a), int(b), 1 if wpos else -1)
        if nme not in names:
            names[nme] = len(part_names)
            part_names.append(nme)
    part = np.array([names[nm(int(r), int(s), int(a), int(b), 1 if wpos else -1)] for r, s, a, b, wpos in uk],
                    np.uint16)[inv.ravel()]

    # ---- lines: gingival margin (oral | sulcular faces) and mucogingival junction (attached | mucosa)
    cls = np.array([face_class(x) for x in part_names])[part]
    lines = {"margin": _class_edges(V, F, cls, {"free_gingiva", "interdental_gingiva"}, {"sulcular"}),
             "mgj": _class_edges(V, F, cls, {"attached_gingiva", "interdental_gingiva", "free_gingiva"},
                                 {"alveolar_mucosa"})}
    t_all = time.time() - t0
    stats = dict(grid=[int(nx), int(ny), int(nz)], h_mm=h, verts=int(len(V)), faces=int(len(F)),
                 volume_mm3=round(G.signed_volume(V, F), 1),
                 voxels={REGIONS[r]: int((labels == LAB_GINGIVA + r).sum()) for r in REGIONS},
                 sulcus_voxels=int((labels == LAB_SULCUS).sum()), dropped_speck_voxels=dropped,
                 supracrestal_bone_mm3=round(float(excess.sum() * h ** 3), 1),
                 time_s=dict(landmarks=round(t_land, 2), teeth=round(t_teeth - t_land, 2),
                             field=round(t_field - t_teeth, 2), mesh=round(t_mesh - t_field, 2),
                             labels=round(t_all - t_mesh, 2), total=round(t_all, 2)))
    log and log(f"[gingiva] {arch}: {len(V):,} verts {len(F):,} faces, {stats['volume_mm3'] / 1000:.2f} ml, "
                f"{t_all:.1f} s")
    return GingivaResult(arch=arch, verts=V, faces=F, face_part=part, parts=part_names, labels=labels,
                         origin=lo, h=h, frames=frames, curve=curve, papillae=pap, params=p, lines=lines,
                         stats=stats)


def _class_edges(V, F, cls, a_set, b_set):
    """Edges shared by a face of class in a_set and one in b_set, as (k, 2, 3) segments."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fi = np.tile(np.arange(len(F)), 3)
    key = np.sort(e, 1)
    o = np.lexsort(key.T[::-1])
    key, fi, e = key[o], fi[o], e[o]
    same = np.all(key[1:] == key[:-1], axis=1)
    ia, ib = fi[:-1][same], fi[1:][same]
    ca, cb = cls[ia], cls[ib]
    m = (np.isin(ca, list(a_set)) & np.isin(cb, list(b_set))) | (np.isin(cb, list(a_set)) & np.isin(ca, list(b_set)))
    return V[key[:-1][same][m]].astype(np.float32)
