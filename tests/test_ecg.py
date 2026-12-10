"""Synthetic ECG: lead relations and DICOM waveform round trip."""
import numpy as np
import pydicom

from livmach import ecg


def test_einthoven_and_progression():
    t = np.arange(0, 60 / 72, 1e-3)
    L = ecg.leads(t, 72)
    assert np.allclose(L["II"], L["I"] + L["III"])
    assert np.allclose(L["aVR"] + L["aVL"] + L["aVF"], 0)
    assert L["II"].max() > 0.8                                   # upright R in II
    assert -L["V1"].min() > L["V1"].max()                        # rS in V1
    assert L["V6"].max() > -L["V6"].min()                        # qR in V6
    peak = t[np.argmax(L["II"])]
    assert peak < 0.02 or peak > 60 / 72 - 0.02                  # R peak at the cardiac cycle start


def test_dicom_roundtrip(tmp_path):
    p, kind = ecg.write_ecg_dicom(str(tmp_path / "ECG.dcm"), 5, hr_bpm=60, rr_bpm=12, fs=500)
    ds = pydicom.dcmread(p)
    assert kind == "12-lead ECG" and ds.Modality == "ECG"
    a = ds.waveform_array(0)
    assert a.shape == (2500, 12)
    beats = (np.diff((a[:, 1] > 0.6 * a[:, 1].max()).astype(int)) == 1).sum()
    assert 4 <= beats <= 6                                       # 60 bpm for 5 s
    p, kind = ecg.write_ecg_dicom(str(tmp_path / "long.dcm"), 30, lead_names=["II"])
    assert kind == "General ECG"
