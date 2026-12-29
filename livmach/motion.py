"""Breathing and heartbeat as smooth displacement fields on the body model.

A point p of organ k at time t moves to
    p + r(t) * B_k(p) + c(t) * H_k(p) + a(t) * P_k(p)
  r(t) respiratory phase   0 = end-exhale, 1 = end-inhale
  c(t) cardiac contraction 0 = end-diastole (relaxed), 1 = end-systole (contracted)
  a(t) arterial pulse      0 = diastolic, 1 = systolic pressure wave
  B, H, P: displacement fields (mm), evaluated once on the rest pose.

The fields depend only on the rest-pose point, so the viewer animates them on the GPU (vertex shader, three
uniforms per frame) and the exporter applies the same fields to the CT meshes for any frozen phase.

Breathing (quiet tidal breathing, amplitudes scaled by `breath_scale`):
  * diaphragm descent: lungs stretch downward (0 at the apex, full at the diaphragm); abdominal organs are
    pushed down, fading to 0 at the pelvic brim
  * chest wall moves forward and out (ribs and costal cartilage also rise a little); lungs follow; the belly
    moves forward
  * skull, spine, pelvis, limbs, brain, spinal cord and eyes stay still
Heartbeat: the heart contracts toward its centre (fading over the surrounding 50 %), arteries widen with
the pulse wave along their surface normals.
"""
import numpy as np

JAW = {"mandible", "teeth_lower", "gingiva_lower"}     # rotate with the jaw as one rigid body
JAW_SLIDE_MM = 8.0      # forward glide of the condyles at JAW_MAX_DEG (rotation + translation of real opening)
JAW_MAX_DEG = 30.0      # ~45-50 mm between the incisal edges

RIGID = {"skull", "spine", "shoulder_girdle", "arm_bones", "pelvis", "leg_bones", "brain", "spinal_cord",
         "eyeballs", "lenses", "irises", "optic_nerves", "maxilla", "mandible", "teeth_upper", "teeth_lower",
         "gingiva_upper", "gingiva_lower"}
WALL = {"body", "ribcage", "costal_cartilage"}
LUNGS = {"lung_right", "lung_left"}

DIAPHRAGM_MM = 15.0     # diaphragm descent
CHEST_AP_MM = 6.0       # anterior chest wall excursion
CHEST_LAT_MM = 3.0      # lateral chest expansion
BELLY_MM = 8.0          # anterior abdominal wall excursion
RIB_RISE_MM = 3.0       # rib elevation
HEART_CONTRACT = 0.10   # linear contraction toward the heart centre at end-systole (wall moves ~5 mm)
PULSE_MM = 0.4          # arterial wall excursion


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def vertex_normals(V, F):
    n = np.zeros_like(V, dtype=np.float64)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for i in range(3):
        np.add.at(n, F[:, i], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return n.astype(np.float32)


class Motion:
    def __init__(self, meta):
        by = {o["key"]: o["build"]["bbox_mm"] for o in meta["organs"]}
        self.systems = {o["key"]: o["system"] for o in meta["organs"]}
        L0 = np.minimum(by["lung_left"][0], by["lung_right"][0])
        L1 = np.maximum(by["lung_left"][1], by["lung_right"][1])
        self.z_top = float(L1[2])                                   # lung apices
        self.z_dia = float(by["liver"][1][2])                       # right diaphragm dome = top of the liver
        self.z_pel = float(by["pelvis"][1][2])                      # iliac crests
        self.x_c = float((L0[0] + L1[0]) / 2)
        self.half_w = float((L1[0] - L0[0]) / 2)                    # lung half-width
        self.y_back = float(L1[1])                                  # posterior lung surface
        self.y_front = float(L0[1]) - 25.0                          # ~ anterior chest wall
        # jaw: hinge through the condyles; the skin of the lower face follows with a smooth weight
        mand = next((o for o in meta["organs"] if o["key"] == "mandible"), None)
        self.jaw = None
        if mand and mand["build"].get("condyles") and "teeth_upper" in by and "teeth_lower" in by:
            c = np.array(mand["build"]["condyles"])
            m0, m1 = np.array(mand["build"]["bbox_mm"][0]), np.array(mand["build"]["bbox_mm"][1])
            body = next((o for o in meta["organs"] if o["key"] == "body"), {"build": {}})
            self.jaw = dict(pivot=c.mean(0), lip_z=(by["teeth_upper"][0][2] + by["teeth_lower"][1][2]) / 2,
                            lo=m0, hi=m1, y_back=float(c[:, 1].mean()), mouth=body["build"].get("mouth"))
        h0, h1 = np.array(by["heart"][0]), np.array(by["heart"][1])
        self.heart_c = (h0 + h1) / 2
        self.heart_r = float(np.max(h1 - h0) / 2)

    # ------------------------------------------------------------------ spatial weights
    def _chest(self, z):
        return _smoothstep((z - (self.z_dia - 60)) / 60) * _smoothstep((self.z_top + 30 - z) / 50)

    def _abdomen(self, z):
        return _smoothstep((z - self.z_pel) / 60) * _smoothstep((self.z_dia + 30 - z) / 50)

    def _torso_x(self, x):
        return _smoothstep((self.half_w + 60 - np.abs(x - self.x_c)) / 40)

    def _anterior(self, y):
        return np.clip((self.y_back - y) / (self.y_back - self.y_front), 0.0, 1.2)

    def _descent(self, z):
        above = np.clip((self.z_top - z) / (self.z_top - self.z_dia), 0, 1)
        below = np.clip((z - self.z_pel) / (self.z_dia - self.z_pel), 0, 1)
        return -DIAPHRAGM_MM * np.where(z >= self.z_dia, above, below)

    # ------------------------------------------------------------------ fields
    def fields(self, key, V, F=None):
        """(B, H, P) displacement fields (n,3) float32 at the rest-pose vertices V of organ `key`."""
        V = np.asarray(V, np.float64)
        x, y, z = V[:, 0], V[:, 1], V[:, 2]
        B = np.zeros_like(V)
        H = np.zeros_like(V)
        P = np.zeros_like(V)
        if key in RIGID:
            return B.astype(np.float32), H.astype(np.float32), P.astype(np.float32)
        wx = self._torso_x(x)
        wc, wa, ant = self._chest(z), self._abdomen(z), self._anterior(y)
        lat = np.clip((x - self.x_c) / self.half_w, -1.2, 1.2)
        if key in WALL:
            B[:, 1] = -(CHEST_AP_MM * wc + BELLY_MM * wa) * ant * wx
            B[:, 0] = CHEST_LAT_MM * wc * lat * wx
            if key != "body":
                B[:, 2] = RIB_RISE_MM * wc * ant * wx
        else:
            B[:, 2] = self._descent(z) * wx
            if key in LUNGS:
                B[:, 1] = -CHEST_AP_MM * wc * ant
                B[:, 0] = CHEST_LAT_MM * wc * lat
            # heartbeat: contraction toward the heart centre, fading out around it
            d = self.heart_c - V
            r = np.linalg.norm(d, axis=1)
            g = 1.0 - _smoothstep((r - 0.8 * self.heart_r) / (0.7 * self.heart_r))
            H = d * (HEART_CONTRACT * g)[:, None]
            if self.systems.get(key) == "arteries" and F is not None:
                P = vertex_normals(V.astype(np.float32), F).astype(np.float64) * PULSE_MM
        return B.astype(np.float32), H.astype(np.float32), P.astype(np.float32)

    # ------------------------------------------------------------------ jaw
    def jaw_weight(self, key, V):
        """How much each rest-pose vertex follows the jaw (0..1): 1 for the mandible, lower teeth and gums; the skin
        of the lower face, chin and under the jaw by a smooth weight (below the lip line, around the mandible)."""
        V = np.asarray(V, np.float64)
        if self.jaw is None:
            return np.zeros(len(V), np.float32)
        if key in JAW:
            return np.ones(len(V), np.float32)
        if key != "body":
            return np.zeros(len(V), np.float32)
        j = self.jaw
        x, y, z = V[:, 0], V[:, 1], V[:, 2]
        half = max(abs(j["lo"][0]), abs(j["hi"][0]))
        m = j["mouth"]
        if m:
            # split surface: the oral fissure at the front (livmach.face), the occlusal plane inside the mouth;
            # sharp across the lips and the vestibule, a broad blend over the cheeks
            ax = np.abs(x)
            zs = (m["z_f"] + m["curve"] * np.clip(ax / m["x_c"], 0, 1) ** 2
                  + m["slope"] * (np.clip(y, m["y_inc"], m["y_mol"]) - m["y_inc"]))
            T = 1.5 + 18.0 * _smoothstep((ax - m["x_c"]) / 12.0)
            split = _smoothstep((zs - z) / T + 0.5)
        else:
            split = _smoothstep((j["lip_z"] - z) / 4.0)
        # full weight down to 10 mm under the chin (the soft tissue around the symphysis goes with it), then a
        # 40 mm blend into the neck
        w = (split * _smoothstep((z - (j["lo"][2] - 50.0)) / 40.0)
             * _smoothstep((j["y_back"] - 5.0 - y) / 20.0) * _smoothstep((half + 12.0 - np.abs(x)) / 12.0))
        return w.astype(np.float32)

    def jaw_rotate(self, V, w, deg):
        """Vertices V opened by `deg` degrees about the hinge (x axis through the condyles), weighted by w, with the
        condyles gliding forward proportionally. Same formula as the viewer's vertex shader."""
        if self.jaw is None or deg == 0:
            return V
        a = np.radians(deg) * w
        q = np.asarray(V, np.float64) - self.jaw["pivot"]
        ca, sa = np.cos(a), np.sin(a)
        out = np.stack([q[:, 0], q[:, 1] * ca - q[:, 2] * sa, q[:, 1] * sa + q[:, 2] * ca], 1) + self.jaw["pivot"]
        out[:, 1] -= JAW_SLIDE_MM * deg / JAW_MAX_DEG * w
        return out.astype(np.float32)

    def jaw_unrotate(self, P, w, deg):
        """Inverse of jaw_rotate for points P (n,3) moved with weight w (scalar or (n,)): their rest positions."""
        P = np.asarray(P, np.float64)
        if self.jaw is None or deg == 0:
            return P
        w = np.broadcast_to(np.asarray(w, np.float64), (len(P),))
        q = P - self.jaw["pivot"]
        q[:, 1] += JAW_SLIDE_MM * deg / JAW_MAX_DEG * w
        a = np.radians(deg) * w
        ca, sa = np.cos(a), np.sin(a)
        return np.stack([q[:, 0], q[:, 1] * ca + q[:, 2] * sa, -q[:, 1] * sa + q[:, 2] * ca], 1) + self.jaw["pivot"]

    def deform(self, meshes, keys, r, c, a=None, breath_scale=1.0, jaw_deg=0.0):
        """Copy of `meshes` ({key_v, key_f}) moved to phases r (breathing), c (cardiac), a (pulse; default c), with
        the jaw opened by jaw_deg degrees."""
        a = c if a is None else a
        out = {}
        for k in keys:
            V, F = meshes[k + "_v"], meshes[k + "_f"]
            B, H, P = self.fields(k, V, F)
            V0 = self.jaw_rotate(V, self.jaw_weight(k, V), jaw_deg) if jaw_deg else V
            out[k + "_v"] = (V0 + breath_scale * r * B + c * H + a * P).astype(np.float32)
            out[k + "_f"] = F
        return out


# ---------------------------------------------------------------------------- waveforms
def respiratory_phase(t, rate_bpm=15.0, inhale_fraction=0.4):
    """0 (end-exhale) .. 1 (end-inhale); active inhale, slower passive exhale."""
    ph = (t * rate_bpm / 60.0) % 1.0
    if ph < inhale_fraction:
        return 0.5 * (1 - np.cos(np.pi * ph / inhale_fraction))
    return 0.5 * (1 + np.cos(np.pi * (ph - inhale_fraction) / (1 - inhale_fraction)))


def cardiac_phase(t, rate_bpm=72.0):
    """Ventricular contraction 0..1: systole (first 30 % of the cycle), rapid then slow filling."""
    ph = (t * rate_bpm / 60.0) % 1.0
    if ph < 0.30:
        return 0.5 * (1 - np.cos(np.pi * ph / 0.30))
    if ph < 0.55:
        return 0.5 * (1 + np.cos(np.pi * (ph - 0.30) / 0.25))
    return 0.0


def pulse_phase(t, rate_bpm=72.0, delay=0.08):
    """Arterial pressure wave 0..1: sharp upstroke, slower decay, slightly after ventricular systole."""
    ph = (t * rate_bpm / 60.0 - delay) % 1.0
    if ph < 0.15:
        return np.sin(0.5 * np.pi * ph / 0.15)
    return float(np.exp(-(ph - 0.15) / 0.18))
