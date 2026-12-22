"""0D circulation (roadmap C1, C1b, C3): resting haemodynamics, atria, conservation, speed, HR changes, live driver."""
import time

import numpy as np
import pytest

from livmach import circulation as circ_mod
from livmach.circulation import (COMPARTMENTS, Circulation, CirculationDriver, CirculationParams, activation,
                                  atrial_activation, summary)
from livmach.ecg import WAVES


@pytest.fixture(scope="module")
def rest():
    return Circulation().run(12)


def test_resting_adult(rest):
    s = summary(rest, beats=5)
    assert 4.5 <= s["CO_l_min"] <= 5.5
    assert 110 <= s["SBP"] <= 130 and 70 <= s["DBP"] <= 90
    assert 100 <= s["EDV_ml"] <= 140 and 40 <= s["ESV_ml"] <= 60
    assert 0.5 <= s["EF"] <= 0.7
    assert 18 <= s["PA_sys"] <= 30 and 5 <= s["PA_dia"] <= 15
    assert 1 <= s["CVP"] <= 8
    assert abs(s["SV_ml"] - s["RV_SV_ml"]) < 0.5           # both ventricles eject the same volume at steady state


def test_volume_conserved(rest):
    total = sum(rest["V_" + c] for c in COMPARTMENTS)
    assert np.abs(total - 5000.0).max() < 5.0              # < 0.1 %


def test_valves_one_way(rest):
    for f in ("mitral", "aortic", "tricuspid", "pulmonic"):
        assert rest["Q_" + f].min() >= 0.0
    # no simultaneous mitral inflow and aortic outflow
    assert (np.minimum(rest["Q_mitral"], rest["Q_aortic"]) > 1.0).sum() == 0


def test_beats_follow_hr(rest):
    assert np.allclose(np.diff(rest["beats"]), 60 / 72, atol=1e-3)


def test_activation_timing():
    p = CirculationParams()
    assert activation(0.0, p) == 0.0                         # R wave, before the electromechanical delay
    assert activation(p.emd_s + p.t_contract_s, p) == pytest.approx(1.0)
    assert activation(0.7, p) == 0.0                         # diastole


def test_faster_than_real_time():
    c = Circulation()
    t0 = time.perf_counter()
    c.step(5.0)
    assert time.perf_counter() - t0 < 5.0


def test_hr_change_at_next_beat():
    c = Circulation()
    c.run(8)
    c.set_params(hr_bpm=100)
    res = c.run(10)
    s = summary(res, beats=5)
    assert s["HR_bpm"] == pytest.approx(100, abs=0.5)
    assert s["CO_l_min"] > 5.5                               # no baroreflex yet (C8): CO rises with HR


# ---------------------------------------------------------------- C1b: atria
def test_atrial_kick(rest):
    s = summary(rest, beats=5)
    assert 0.12 <= s["atrial_fill_fraction"] <= 0.30            # atria give ~15-25 % of LV filling at rest
    assert 4 <= s["LA_mean"] <= 12


def test_atria_contract_after_p_wave():
    p = CirculationParams()
    p_peak = WAVES["P"][0](p.rr_s)                               # P peak, s relative to R (negative)
    onset = -p.atrial_lead_s
    assert p_peak < onset < 0                                    # atrial contraction follows the P wave, before R
    assert atrial_activation(p.rr_s - p.atrial_lead_s - 0.01, p) == 0.0
    assert atrial_activation(p.rr_s - p.atrial_lead_s + p.t_atrial_contract_s, p) == pytest.approx(1.0)
    assert atrial_activation(0.3, p) == 0.0


# ---------------------------------------------------------------- C3: live driver
def test_reference_operating_point(rest):
    s = summary(rest, beats=5)
    assert s["EDV_ml"] == pytest.approx(circ_mod.REF_EDV_ML, abs=1.5)
    assert s["ESV_ml"] == pytest.approx(circ_mod.REF_ESV_ML, abs=1.5)
    assert s["SBP"] == pytest.approx(circ_mod.REF_SBP, abs=1.5)
    assert s["DBP"] == pytest.approx(circ_mod.REF_DBP, abs=1.5)


def _drive(d, t0, seconds, fps=60):
    t, out = t0, []
    for _ in range(int(seconds * fps)):
        t += 1 / fps
        d.advance(t)
        out.append(d.phases())
    return t, np.array(out)


def test_driver_phases_and_vitals():
    d = CirculationDriver()
    t, ph = _drive(d, 0.0, 6.0)
    assert ph[:, 0].min() == pytest.approx(0, abs=0.05) and ph[:, 0].max() == pytest.approx(1, abs=0.05)
    assert ph[:, 1].min() == pytest.approx(0, abs=0.05) and ph[:, 1].max() == pytest.approx(1, abs=0.05)
    v = d.vitals()
    assert v["HR"] == pytest.approx(72, abs=0.5) and 110 <= v["SBP"] <= 130
    # the R wave comes before the contraction: c is still ~0 just after each R wave
    b = d.beats[-1]
    assert d.since_r([b + 0.01])[0] == pytest.approx(0.01, abs=1e-6)
    assert d.sample("V_LV", [b + 0.02])[0] == pytest.approx(d.sample("V_LV", [b - 0.002])[0], abs=1.0)


def test_driver_controls():
    d = CirculationDriver()
    t, _ = _drive(d, 0.0, 4.0)
    rest = d.vitals()
    d.set(contractility=0.6)
    t, ph = _drive(d, t, 8.0)
    weak = d.vitals()
    assert weak["SV"] < rest["SV"] - 8 and weak["SBP"] < rest["SBP"] - 10
    assert ph[-60:, 0].max() < 0.9                               # the 3D heart contracts less
    d.set(contractility=1.0, resistance=1.5)
    t, _ = _drive(d, t, 10.0)
    assert d.vitals()["MAP"] > rest["MAP"] + 15
    d.set(hr_bpm=100)
    t, _ = _drive(d, t, 5.0)
    assert d.vitals()["HR"] == pytest.approx(100, abs=0.5)


def test_driver_clock_jumps():
    d = CirculationDriver()
    t, _ = _drive(d, 0.0, 2.0)
    n = d.circ.t
    d.advance(t + 30.0)                                          # long pause in the viewer: re-anchor, no catch-up
    assert d.circ.t == pytest.approx(n)
    d.advance(1.0)                                               # clock reset backwards
    t, _ = _drive(d, 1.0, 3.0)
    assert d.vitals() is not None
