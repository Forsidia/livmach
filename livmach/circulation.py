"""Lumped-parameter (0D) model of the circulation: a pumping heart and the systemic and pulmonary circuits.

Roadmap steps C1 / C1b. The model is at the same level of abstraction as the breathing model: a handful of
compartments, not a 3D flow field. Its outputs (ventricular volume, arterial pressure) drive the 3D heartbeat,
the arterial pulse and the body monitor (CirculationDriver, step C3).

Compartments (volume V in ml, pressure P in mmHg):
    LV, RV       ventricles, time-varying elastance  P = E(t) (V - V0),  E(t) = Emin + (Emax - Emin) e_v(t)
    LA, RA       atria, time-varying elastance with their own activation e_a(t)
    SA, SV       systemic arteries and veins          P = (V - V0) / C
    PA, PV       pulmonary arteries and veins         P = (V - V0) / C

Flows (ml/s), Q = dP / R. The four heart valves pass forward flow only (diodes with a small resistance); the
veins enter the atria through a small resistance with no valve, so atrial contraction pushes a little blood
back (the venous a wave):
    SA -> SV  systemic (TPR)     SV -> RA  venae cavae      RA -> RV  tricuspid    RV -> PA  pulmonic
    PA -> PV  pulmonary          PV -> LA  pulmonary veins  LA -> LV  mitral       LV -> SA  aortic

Timing: each beat starts at the R wave (as livmach.ecg). Ventricular activation starts after an
electromechanical delay, rises over the contraction time and falls over the relaxation time, both scaled
with sqrt(RR) so systole shortens less than diastole at high rates. Atrial activation starts `atrial_lead_s`
before the R wave (just after the P wave of livmach.ecg, PR interval fixed) and gives the late-diastolic
atrial kick.

Integration: classic RK4 with a fixed step (default 0.5 ms). Total volume is conserved exactly up to
rounding, because every flow leaves one compartment and enters another.

Default parameters give a resting adult: HR 72, SV ~70 ml, CO ~5 L/min, aortic ~120/75 mmHg,
LV EDV ~120 ml / ESV ~50 ml, pulmonary artery ~25/10 mmHg, right atrial pressure (CVP) a few mmHg.
"""
from dataclasses import dataclass, field, replace
import math

import numpy as np

COMPARTMENTS = ("LV", "SA", "SV", "RA", "RV", "PA", "PV", "LA")
FLOWS = ("mitral", "aortic", "systemic", "venae_cavae", "tricuspid", "pulmonic", "pulmonary", "pulmonary_veins")


@dataclass
class CirculationParams:
    hr_bpm: float = 72.0
    # ventricles and atria: elastance (mmHg/ml) and unstressed volume (ml)
    lv_emax: float = 2.8
    lv_emin: float = 0.07
    lv_v0: float = 10.0
    rv_emax: float = 0.55
    rv_emin: float = 0.04
    rv_v0: float = 10.0
    la_emax: float = 0.30
    la_emin: float = 0.15
    la_v0: float = 4.0
    ra_emax: float = 0.25
    ra_emin: float = 0.10
    ra_v0: float = 4.0
    # timing (s); ventricular times at 72 bpm, scaled by sqrt(RR / RR72)
    emd_s: float = 0.04             # R wave -> start of ventricular contraction (electromechanical delay)
    t_contract_s: float = 0.28      # ventricular activation rise
    t_relax_s: float = 0.16         # ventricular activation fall
    atrial_lead_s: float = 0.13     # start of atrial contraction before the R wave (P peak is 0.165 s before R)
    t_atrial_contract_s: float = 0.09
    t_atrial_relax_s: float = 0.10
    # vascular compliances (ml/mmHg) and unstressed volumes (ml)
    sa_c: float = 1.2
    sa_v0: float = 700.0
    sv_c: float = 110.0
    sv_v0: float = 2730.0
    pa_c: float = 3.0
    pa_v0: float = 90.0
    pv_c: float = 12.0
    pv_v0: float = 400.0
    # resistances (mmHg s/ml)
    r_mitral: float = 0.005
    r_aortic: float = 0.004
    r_systemic: float = 1.08
    r_venae_cavae: float = 0.01
    r_tricuspid: float = 0.004
    r_pulmonic: float = 0.004
    r_pulmonary: float = 0.08
    r_pulmonary_veins: float = 0.005
    blood_volume_ml: float = 5000.0

    @property
    def rr_s(self):
        return 60.0 / self.hr_bpm


def _pulse(s, tc, tr):
    if s < 0.0:
        return 0.0
    if s < tc:
        return 0.5 * (1.0 - math.cos(math.pi * s / tc))
    if s < tc + tr:
        return 0.5 * (1.0 + math.cos(math.pi * (s - tc) / tr))
    return 0.0


def activation(t_in_beat, p):
    """Normalised ventricular activation e_v in [0, 1] at time t_in_beat (s) after the R wave."""
    k = math.sqrt(p.rr_s / 0.8333)
    return _pulse(t_in_beat - p.emd_s, p.t_contract_s * k, p.t_relax_s * k)


def atrial_activation(t_in_beat, p):
    """Normalised atrial activation e_a in [0, 1]: starts atrial_lead_s before the next R wave, ends early in
    the following beat."""
    onset = p.rr_s - p.atrial_lead_s
    s = t_in_beat - onset if t_in_beat >= onset else t_in_beat + p.atrial_lead_s
    return _pulse(s, p.t_atrial_contract_s, p.t_atrial_relax_s)


def initial_state(p):
    """Volumes (ml) near the resting operating point, scaled so they add up to p.blood_volume_ml."""
    guess = {"LV": 120.0, "SA": p.sa_v0 + p.sa_c * 95.0, "SV": p.sv_v0 + p.sv_c * 4.0, "RA": 45.0,
             "RV": 120.0, "PA": p.pa_v0 + p.pa_c * 15.0, "PV": p.pv_v0 + p.pv_c * 6.0, "LA": 55.0}
    total = sum(guess.values())
    # put the difference into the (very compliant) systemic veins, where most blood sits
    guess["SV"] += p.blood_volume_ml - total
    return np.array([guess[c] for c in COMPARTMENTS])


def _pressures(V, e, p):
    lv, sa, sv, ra, rv, pa, pv, la = V
    ev, ea = e
    return ((p.lv_emin + (p.lv_emax - p.lv_emin) * ev) * (lv - p.lv_v0),
            (sa - p.sa_v0) / p.sa_c,
            (sv - p.sv_v0) / p.sv_c,
            (p.ra_emin + (p.ra_emax - p.ra_emin) * ea) * (ra - p.ra_v0),
            (p.rv_emin + (p.rv_emax - p.rv_emin) * ev) * (rv - p.rv_v0),
            (pa - p.pa_v0) / p.pa_c,
            (pv - p.pv_v0) / p.pv_c,
            (p.la_emin + (p.la_emax - p.la_emin) * ea) * (la - p.la_v0))


def _flows(P, p):
    plv, psa, psv, pra, prv, ppa, ppv, pla = P
    return (max(pla - plv, 0.0) / p.r_mitral,
            max(plv - psa, 0.0) / p.r_aortic,
            (psa - psv) / p.r_systemic,
            (psv - pra) / p.r_venae_cavae,
            max(pra - prv, 0.0) / p.r_tricuspid,
            max(prv - ppa, 0.0) / p.r_pulmonic,
            (ppa - ppv) / p.r_pulmonary,
            (ppv - pla) / p.r_pulmonary_veins)


def _deriv(V, e, p):
    qm, qa, qs, qvc, qt, qp, qpu, qpv = _flows(_pressures(V, e, p), p)
    return (qm - qa,        # LV
            qa - qs,        # SA
            qs - qvc,       # SV
            qvc - qt,       # RA
            qt - qp,        # RV
            qp - qpu,       # PA
            qpu - qpv,      # PV
            qpv - qm)       # LA


@dataclass
class Circulation:
    """The running model. step() advances it; run() returns time series."""
    params: CirculationParams = field(default_factory=CirculationParams)
    dt: float = 5e-4
    t: float = 0.0
    beat_t: float = 0.0              # time since the last R wave
    V: np.ndarray = None

    def __post_init__(self):
        if self.V is None:
            self.V = initial_state(self.params)
        self._v = [float(x) for x in self.V]

    def set_params(self, **kw):
        """Change parameters (e.g. hr_bpm) without resetting the state; HR takes effect at the next beat."""
        self._pending = replace(self.params, **kw)

    def _substep(self):
        p, h = self.params, self.dt
        bt = self.beat_t
        e0, e1, e2 = [(activation(x, p), atrial_activation(x, p)) for x in (bt, bt + h / 2, bt + h)]
        v = self._v
        k1 = _deriv(v, e0, p)
        k2 = _deriv([a + h / 2 * b for a, b in zip(v, k1)], e1, p)
        k3 = _deriv([a + h / 2 * b for a, b in zip(v, k2)], e1, p)
        k4 = _deriv([a + h * b for a, b in zip(v, k3)], e2, p)
        self._v = [a + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4) for a, b1, b2, b3, b4 in zip(v, k1, k2, k3, k4)]
        self.t += h
        self.beat_t += h
        if self.beat_t >= p.rr_s:                  # next R wave
            self.beat_t -= p.rr_s
            if getattr(self, "_pending", None) is not None:
                self.params, self._pending = self._pending, None
            return True
        return False

    def state(self):
        """Current pressures, volumes, flows and activation as a dict."""
        e = (activation(self.beat_t, self.params), atrial_activation(self.beat_t, self.params))
        P = _pressures(self._v, e, self.params)
        Q = _flows(P, self.params)
        out = {"t": self.t, "e": e[0], "e_a": e[1]}
        out.update({"V_" + c: v for c, v in zip(COMPARTMENTS, self._v)})
        out.update({"P_" + c: x for c, x in zip(COMPARTMENTS, P)})
        out.update({"Q_" + f: q for f, q in zip(FLOWS, Q)})
        return out

    def step(self, dt):
        """Advance by dt seconds (any length; internally in steps of self.dt). Returns the R-wave times passed."""
        n = max(1, int(round(dt / self.dt)))
        beats = []
        for _ in range(n):
            if self._substep():
                beats.append(self.t - self.beat_t)
        self.V = np.array(self._v)
        return beats

    def run(self, seconds, every=1):
        """Simulate `seconds`; returns {name: array} sampled every `every` internal steps, plus 'beats'."""
        n = int(round(seconds / self.dt))
        rows, beats = [], []
        for i in range(n):
            if i % every == 0:
                rows.append(self.state())
            if self._substep():
                beats.append(self.t - self.beat_t)
        self.V = np.array(self._v)
        res = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        res["beats"] = np.array(beats)
        return res


# ---------------------------------------------------------------------------- C3: live driver for the viewer
# Resting operating point of the default parameters (tests/test_circulation.py checks these). The 3D motion is
# normalised to it: c = 1 is a resting end-systole, a = 1 a resting systolic pressure, so a weaker heart moves less.
REF_EDV_ML, REF_ESV_ML = 122.5, 51.8
REF_SBP, REF_DBP = 118.3, 73.5


class CirculationDriver:
    """Runs the circulation on the viewer's simulation clock and keeps a short history for the body monitor.

    advance(t) every frame (t = simulation time in s; pauses and time scaling are the viewer's business);
    phases() -> (c, a) for the motion fields; sample(name, ts), since_r(ts) and vitals() for the monitor.
    A backward jump or a gap of more than `max_gap_s` re-anchors the clock without simulating the gap.
    """

    KEYS = ("V_LV", "P_SA", "P_LV", "P_RA", "P_LA")

    def __init__(self, params=None, history_s=15.0, fs=250.0, warmup_s=8.0, max_gap_s=2.0):
        self.base = params or CirculationParams()
        self.circ = Circulation(self.base)
        self.circ.step(warmup_s)                                  # start at steady state, at an R wave
        self.circ.step(self.base.rr_s - self.circ.beat_t)
        self.every = max(1, int(round(1.0 / (fs * self.circ.dt))))
        self.n_hist = int(history_s * fs)
        self.max_gap = max_gap_s
        self.offset = None                                        # sim time = circ.t + offset
        self.t_hist = []
        self.hist = {k: [] for k in self.KEYS}
        self.beats = []                                           # R-wave times, simulation clock
        self.scale = {"contractility": 1.0, "resistance": 1.0}
        self._k = 0

    # -------------------------------------------------------------- control
    def set(self, hr_bpm=None, contractility=None, resistance=None):
        """Change HR (bpm), contractility and systemic resistance (fractions of normal); applied at the next beat."""
        if contractility is not None:
            self.scale["contractility"] = float(contractility)
        if resistance is not None:
            self.scale["resistance"] = float(resistance)
        p = getattr(self.circ, "_pending", None) or self.circ.params
        b, k = self.base, self.scale
        self.circ.set_params(hr_bpm=float(hr_bpm) if hr_bpm is not None else p.hr_bpm,
                             lv_emax=b.lv_emax * k["contractility"], rv_emax=b.rv_emax * k["contractility"],
                             r_systemic=b.r_systemic * k["resistance"])

    @property
    def hr_bpm(self):
        return self.circ.params.hr_bpm

    # -------------------------------------------------------------- clock
    def _record(self):
        st = self.circ.state()
        self.t_hist.append(self.circ.t + self.offset)
        for k in self.KEYS:
            self.hist[k].append(st[k])
        if len(self.t_hist) > self.n_hist + 500:
            del self.t_hist[:500]
            for k in self.KEYS:
                del self.hist[k][:500]
        self.beats = [b for b in self.beats if b > self.t_hist[0] - 5.0]

    def advance(self, t):
        if self.offset is None or t < self.now - 1e-9 or t - self.now > self.max_gap:
            self.offset = t - self.circ.t                         # (re)anchor
            self._record()
            return
        n = int((t - self.now) / self.circ.dt)
        for _ in range(n):
            if self.circ._substep():
                self.beats.append(self.circ.t - self.circ.beat_t + self.offset)
            self._k += 1
            if self._k % self.every == 0:
                self._record()

    @property
    def now(self):
        return self.circ.t + (self.offset or 0.0)

    # -------------------------------------------------------------- outputs
    def state(self):
        return self.circ.state()

    def phases(self):
        """(c, a) for livmach.motion: ventricular contraction from LV volume, arterial pulse from aortic pressure."""
        st = self.circ.state()
        c = (REF_EDV_ML - st["V_LV"]) / (REF_EDV_ML - REF_ESV_ML)
        a = (st["P_SA"] - REF_DBP) / (REF_SBP - REF_DBP)
        return float(np.clip(c, -0.3, 1.5)), float(np.clip(a, -0.5, 2.0))

    def sample(self, key, ts):
        """History of `key` (one of KEYS) interpolated at simulation times ts."""
        return np.interp(ts, self.t_hist, self.hist[key])

    def since_r(self, ts):
        """Time since the last R wave (s) at simulation times ts; before the first recorded beat, extrapolated."""
        ts = np.asarray(ts, np.float64)
        rr = self.circ.params.rr_s
        b = np.asarray(self.beats if self.beats else [self.now - self.circ.beat_t])
        i = np.searchsorted(b, ts, side="right") - 1
        last = np.where(i >= 0, b[np.maximum(i, 0)], b[0] - rr * np.ceil((b[0] - ts) / rr))
        return ts - last

    def vitals(self):
        """SBP, DBP, MAP, HR, SV, CO over the last complete beat (None before one has been recorded)."""
        if len(self.beats) < 2 or self.beats[-2] < self.t_hist[0]:
            return None
        t0, t1 = self.beats[-2], self.beats[-1]
        t = np.asarray(self.t_hist)
        m = (t >= t0) & (t < t1)
        if m.sum() < 10:
            return None
        p, v = np.asarray(self.hist["P_SA"])[m], np.asarray(self.hist["V_LV"])[m]
        hr = 60.0 / (t1 - t0)
        sv = float(v.max() - v.min())
        return {"SBP": float(p.max()), "DBP": float(p.min()), "MAP": float(p.mean()), "HR": hr, "SV": sv,
                "CO": sv * hr / 1000.0, "EDV": float(v.max()), "ESV": float(v.min())}


def summary(res, beats=3):
    """Haemodynamics over the last `beats` complete beats of a run() result."""
    b = res["beats"]
    if len(b) < beats + 1:
        raise ValueError("run too short for the requested number of beats")
    t = res["t"]
    m = (t >= b[-beats - 1]) & (t < b[-1])
    dur = b[-1] - b[-beats - 1]
    dt = np.diff(t[m]).mean()
    hr = 60.0 * beats / dur
    lv = res["V_LV"][m]
    sv = res["Q_aortic"][m].sum() * dt / beats
    psa, ppa = res["P_SA"][m], res["P_PA"][m]
    return {
        "HR_bpm": hr,
        "SV_ml": sv,
        "CO_l_min": sv * hr / 1000.0,
        "EDV_ml": lv.max(), "ESV_ml": lv.min(), "EF": (lv.max() - lv.min()) / lv.max(),
        "SBP": psa.max(), "DBP": psa.min(), "MAP": psa.mean(),
        "PA_sys": ppa.max(), "PA_dia": ppa.min(),
        "CVP": res["P_RA"][m].mean(), "LA_mean": res["P_LA"][m].mean(),
        "atrial_fill_fraction": _atrial_fraction(res, m, b[-beats - 1]),
        "RV_SV_ml": res["Q_pulmonic"][m].sum() * dt / beats,
        "total_ml": float(sum(res["V_" + c][m][-1] for c in COMPARTMENTS)),
    }


def _atrial_fraction(res, m, t_start):
    """Share of LV filling that comes after atrial contraction starts (the atrial kick), last beat of the mask."""
    t, q, ea = res["t"][m], res["Q_mitral"][m], res["e_a"][m]
    rr = np.diff(res["beats"]).mean()
    last = t >= t[-1] - rr + 1e-9
    t, q, ea = t[last], q[last], ea[last]
    on = np.flatnonzero((ea > 1e-6) & (t > t[0] + 0.5 * rr))   # this beat's atrial contraction, not the previous
    if q.sum() <= 0 or len(on) == 0:
        return 0.0
    return float(q[on[0]:].sum() / q.sum())


# ---------------------------------------------------------------------------- C2: inspection output
def write_report(res, out_dir, beats=2):
    """Wiggers diagram PNG (last `beats` beats), full time series CSV and summary JSON. Returns the paths."""
    import json
    import os

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .ecg import lead_ii

    os.makedirs(out_dir, exist_ok=True)
    s = summary(res, beats=min(5, len(res["beats"]) - 1))
    b = res["beats"]
    t = res["t"]
    m = (t >= b[-beats - 1]) & (t < b[-1])
    tt = t[m] - b[-beats - 1]
    hr = s["HR_bpm"]

    fig, ax = plt.subplots(4, 1, figsize=(9, 9), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1.6, 1.6, 1]})
    ax[0].plot(tt, res["P_SA"][m], color="#c0392b", label="aortic (systemic arteries)")
    ax[0].plot(tt, res["P_LV"][m], color="#1f3a93", label="left ventricle")
    ax[0].plot(tt, res["P_LA"][m], color="#7f8c8d", ls="--", label="left atrium")
    ax[0].set_ylabel("pressure (mmHg)")
    ax[0].set_title(f"LivMach circulation: HR {hr:.0f}, {s['SBP']:.0f}/{s['DBP']:.0f} mmHg (MAP {s['MAP']:.0f}), "
                    f"SV {s['SV_ml']:.0f} ml, CO {s['CO_l_min']:.1f} L/min, EF {100 * s['EF']:.0f} %", fontsize=10)
    ax[0].legend(loc="upper right", fontsize=8)
    ax[1].plot(tt, res["P_PA"][m], color="#8e44ad", label="pulmonary artery")
    ax[1].plot(tt, res["P_RV"][m], color="#2980b9", label="right ventricle")
    ax[1].plot(tt, res["P_RA"][m], color="#7f8c8d", ls="--", label="right atrium (CVP)")
    ax[1].set_ylabel("mmHg")
    ax[1].legend(loc="upper right", fontsize=8)
    ax[2].plot(tt, res["V_LV"][m], color="#1f3a93", label="LV volume")
    ax[2].plot(tt, res["V_RV"][m], color="#2980b9", ls=":", label="RV volume")
    ax[2].set_ylabel("ml")
    ax[2].legend(loc="upper right", fontsize=8)
    ax[3].plot(tt, lead_ii(t[m], hr), color="#27ae60")
    ax[3].set_ylabel("ECG II (mV)")
    ax[3].set_xlabel("time (s), from an R wave")
    for a in ax:
        a.grid(alpha=0.3)
        for x in b[(b >= b[-beats - 1]) & (b < b[-1])] - b[-beats - 1]:
            a.axvline(x, color="k", lw=0.5, alpha=0.4)
    fig.tight_layout()
    png = os.path.join(out_dir, "wiggers.png")
    fig.savefig(png, dpi=120)
    plt.close(fig)

    cols = ["t", "e", "e_a"] + ["P_" + c for c in COMPARTMENTS] + ["V_" + c for c in COMPARTMENTS] + ["Q_" + f for f in FLOWS]
    csv = os.path.join(out_dir, "circulation.csv")
    np.savetxt(csv, np.column_stack([res[c] for c in cols]), delimiter=",", header=",".join(cols), comments="",
               fmt="%.5g")
    js = os.path.join(out_dir, "summary.json")
    with open(js, "w") as f:
        json.dump({k: round(float(v), 3) for k, v in s.items()}, f, indent=1)
    return png, csv, js, s
