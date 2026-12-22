"""0D circulation (roadmap C1): resting adult haemodynamics, volume conservation, speed, HR changes."""
import time

import numpy as np
import pytest

from livmach.circulation import COMPARTMENTS, Circulation, CirculationParams, activation, summary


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
