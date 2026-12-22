"""Lumped-parameter (0D) model of the circulation: a pumping heart and the systemic and pulmonary circuits.

Roadmap step C1. The model is at the same level of abstraction as the breathing model: a handful of
compartments, not a 3D flow field. Its outputs (ventricular volume, arterial pressure) will drive the 3D
heartbeat, the arterial pulse and the body monitor (step C3).

Compartments (volume V in ml, pressure P in mmHg):
    LV, RV       ventricles, time-varying elastance  P = E(t) (V - V0),  E(t) = Emin + (Emax - Emin) e(t)
    SA, SV       systemic arteries and veins          P = (V - V0) / C
    PA, PV       pulmonary arteries and veins         P = (V - V0) / C
The atria are lumped into the veins here (step C1b gives them their own elastance).

Flows (ml/s), Q = dP / R, valves pass forward flow only (ideal diodes with a small resistance):
    PV -> LV  mitral      LV -> SA  aortic      SA -> SV  systemic resistance (TPR)
    SV -> RV  tricuspid   RV -> PA  pulmonic    PA -> PV  pulmonary resistance

Timing: each beat starts at the R wave (as livmach.ecg and livmach.motion.cardiac_phase). Ventricular
activation e(t) starts after an electromechanical delay, rises over the contraction time and falls back
over the relaxation time; both scale with sqrt(RR) so systole shortens less than diastole at high rates.

Integration: classic RK4 with a fixed step (default 0.5 ms). Total volume is conserved exactly up to
rounding, because every flow leaves one compartment and enters another.

Default parameters give a resting adult: HR 72, SV ~70 ml, CO ~5 L/min, aortic ~120/80 mmHg,
LV EDV ~120 ml / ESV ~50 ml, pulmonary artery ~25/10 mmHg, central venous pressure a few mmHg.
"""
from dataclasses import dataclass, field, replace
import math

import numpy as np

COMPARTMENTS = ("LV", "SA", "SV", "RV", "PA", "PV")
FLOWS = ("mitral", "aortic", "systemic", "tricuspid", "pulmonic", "pulmonary")


@dataclass
class CirculationParams:
    hr_bpm: float = 72.0
    # ventricles: elastance (mmHg/ml) and unstressed volume (ml)
    lv_emax: float = 2.8
    lv_emin: float = 0.07
    lv_v0: float = 10.0
    rv_emax: float = 0.55
    rv_emin: float = 0.04
    rv_v0: float = 10.0
    # timing at 72 bpm (s); scaled by sqrt(RR / RR72)
    emd_s: float = 0.04             # R wave -> start of contraction (electromechanical delay)
    t_contract_s: float = 0.28      # activation rise
    t_relax_s: float = 0.16         # activation fall
    # vascular compliances (ml/mmHg) and unstressed volumes (ml)
    sa_c: float = 1.2
    sa_v0: float = 700.0
    sv_c: float = 110.0
    sv_v0: float = 2850.0
    pa_c: float = 3.0
    pa_v0: float = 90.0
    pv_c: float = 12.0
    pv_v0: float = 400.0
    # resistances (mmHg s/ml)
    r_mitral: float = 0.005
    r_aortic: float = 0.004
    r_systemic: float = 1.08
    r_tricuspid: float = 0.004
    r_pulmonic: float = 0.004
    r_pulmonary: float = 0.08
    blood_volume_ml: float = 5000.0

    @property
    def rr_s(self):
        return 60.0 / self.hr_bpm


def activation(t_in_beat, p):
    """Normalised ventricular activation e in [0, 1] at time t_in_beat (s) after the R wave."""
    k = math.sqrt(p.rr_s / 0.8333)
    tc, tr = p.t_contract_s * k, p.t_relax_s * k
    s = t_in_beat - p.emd_s
    if s < 0.0:
        return 0.0
    if s < tc:
        return 0.5 * (1.0 - math.cos(math.pi * s / tc))
    if s < tc + tr:
        return 0.5 * (1.0 + math.cos(math.pi * (s - tc) / tr))
    return 0.0


def initial_state(p):
    """Volumes (ml) near the resting operating point, scaled so they add up to p.blood_volume_ml."""
    guess = {"LV": 120.0, "SA": p.sa_v0 + p.sa_c * 95.0, "SV": p.sv_v0 + p.sv_c * 4.0,
             "RV": 120.0, "PA": p.pa_v0 + p.pa_c * 15.0, "PV": p.pv_v0 + p.pv_c * 6.0}
    total = sum(guess.values())
    # put the difference into the (very compliant) systemic veins, where most blood sits
    guess["SV"] += p.blood_volume_ml - total
    return np.array([guess[c] for c in COMPARTMENTS])


def _pressures(V, e, p):
    lv, sa, sv, rv, pa, pv = V
    return ((p.lv_emin + (p.lv_emax - p.lv_emin) * e) * (lv - p.lv_v0),
            (sa - p.sa_v0) / p.sa_c,
            (sv - p.sv_v0) / p.sv_c,
            (p.rv_emin + (p.rv_emax - p.rv_emin) * e) * (rv - p.rv_v0),
            (pa - p.pa_v0) / p.pa_c,
            (pv - p.pv_v0) / p.pv_c)


def _flows(P, p):
    plv, psa, psv, prv, ppa, ppv = P
    return (max(ppv - plv, 0.0) / p.r_mitral,
            max(plv - psa, 0.0) / p.r_aortic,
            (psa - psv) / p.r_systemic,
            max(psv - prv, 0.0) / p.r_tricuspid,
            max(prv - ppa, 0.0) / p.r_pulmonic,
            (ppa - ppv) / p.r_pulmonary)


def _deriv(V, e, p):
    qm, qa, qs, qt, qp, qpu = _flows(_pressures(V, e, p), p)
    return (qm - qa,        # LV
            qa - qs,        # SA
            qs - qt,        # SV
            qt - qp,        # RV
            qp - qpu,       # PA
            qpu - qm)       # PV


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
        e0, e1, e2 = activation(bt, p), activation(bt + h / 2, p), activation(bt + h, p)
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
        e = activation(self.beat_t, self.params)
        P = _pressures(self._v, e, self.params)
        Q = _flows(P, self.params)
        out = {"t": self.t, "e": e}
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
        "CVP": res["P_SV"][m].mean(), "PV_mean": res["P_PV"][m].mean(),
        "RV_SV_ml": res["Q_pulmonic"][m].sum() * dt / beats,
        "total_ml": float(sum(res["V_" + c][m][-1] for c in COMPARTMENTS)),
    }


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
    ax[0].plot(tt, res["P_PV"][m], color="#7f8c8d", ls="--", label="pulmonary veins / left atrium")
    ax[0].set_ylabel("pressure (mmHg)")
    ax[0].set_title(f"LivMach circulation: HR {hr:.0f}, {s['SBP']:.0f}/{s['DBP']:.0f} mmHg (MAP {s['MAP']:.0f}), "
                    f"SV {s['SV_ml']:.0f} ml, CO {s['CO_l_min']:.1f} L/min, EF {100 * s['EF']:.0f} %", fontsize=10)
    ax[0].legend(loc="upper right", fontsize=8)
    ax[1].plot(tt, res["P_PA"][m], color="#8e44ad", label="pulmonary artery")
    ax[1].plot(tt, res["P_RV"][m], color="#2980b9", label="right ventricle")
    ax[1].plot(tt, res["P_SV"][m], color="#7f8c8d", ls="--", label="systemic veins (CVP)")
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

    cols = ["t", "e"] + ["P_" + c for c in COMPARTMENTS] + ["V_" + c for c in COMPARTMENTS] + ["Q_" + f for f in FLOWS]
    csv = os.path.join(out_dir, "circulation.csv")
    np.savetxt(csv, np.column_stack([res[c] for c in cols]), delimiter=",", header=",".join(cols), comments="",
               fmt="%.5g")
    js = os.path.join(out_dir, "summary.json")
    with open(js, "w") as f:
        json.dump({k: round(float(v), 3) for k, v in s.items()}, f, indent=1)
    return png, csv, js, s
