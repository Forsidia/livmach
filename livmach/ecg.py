"""Synthetic ECG of the digital twin, in sync with the beating heart, and export as DICOM ECG waveform.

Model: the heart's electrical activity is a time-varying 3D dipole (vectorcardiogram). Each wave (P, Q, R,
S, T) is a Gaussian pulse in time with its own dipole direction; a lead is the projection of the dipole on
the lead axis. So the 12 leads are mutually consistent (II = I + III, aVR + aVL + aVF = 0) and show the
usual pattern (small r / deep S in V1 growing to a tall R in V5-V6, upright T in I, II, V4-V6).

Timing: the R peak is at the start of each cardiac cycle of livmach.motion.cardiac_phase (ventricular
contraction follows depolarisation). PR and QRS are fixed in seconds; QT scales with sqrt(RR) (Bazett).
Respiration adds a little baseline wander and changes the QRS amplitude slightly, as on real recordings.

Axes of the dipole: x = patient left, y = inferior (feet), z = anterior.
"""
import datetime
import os

import numpy as np

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

# wave: (time of peak relative to R in s, given RR in s), sigma (s), dipole (x, y, z) in mV
WAVES = {
    "P": (lambda rr: -0.165, 0.022, (0.10, 0.13, 0.03)),
    "Q": (lambda rr: -0.028, 0.009, (-0.12, 0.02, 0.30)),
    "R1": (lambda rr: -0.009, 0.009, (0.45, 0.55, 0.45)),      # QRS loop: left-anterior (R in V3-V4) ...
    "R2": (lambda rr: 0.006, 0.010, (0.65, 0.80, -0.30)),      # ... then left-posterior (R in V5-V6, S in V1-V2)
    "S": (lambda rr: 0.030, 0.011, (-0.15, -0.20, -0.70)),
    "T": (lambda rr: 0.29 * np.sqrt(rr), None, (0.22, 0.28, 0.06)),
}
T_SIGMA = lambda rr: 0.048 * np.sqrt(rr)                       # noqa: E731
PRECORDIAL_DEG = {"V1": 115, "V2": 90, "V3": 75, "V4": 60, "V5": 30, "V6": 0}   # horizontal plane, from left to anterior
PRECORDIAL_GAIN = 1.4

# SCP-ECG lead codes (DICOM CID 3001)
SCPECG = {"I": "5.6.3-9-1", "II": "5.6.3-9-2", "V1": "5.6.3-9-3", "V2": "5.6.3-9-4", "V3": "5.6.3-9-5",
          "V4": "5.6.3-9-6", "V5": "5.6.3-9-7", "V6": "5.6.3-9-8", "III": "5.6.3-9-61", "aVR": "5.6.3-9-62",
          "aVL": "5.6.3-9-63", "aVF": "5.6.3-9-64"}


def dipole(t, hr_bpm=72.0):
    """Heart vector (3, n) in mV at times t (s); R peaks at t * hr / 60 = integer (cycle start)."""
    t = np.asarray(t, np.float64)
    rr = 60.0 / hr_bpm
    tr = (t * hr_bpm / 60.0) % 1.0 * rr                       # time since the last R peak
    v = np.zeros((3,) + t.shape)
    for k in (0, 1, -1):                                       # this beat, the next (P before R), the previous (T)
        dt = tr - k * rr
        for name, (tc, sig, vec) in WAVES.items():
            s = T_SIGMA(rr) if sig is None else sig
            g = np.exp(-0.5 * ((dt - tc(rr)) / s) ** 2)
            v += np.asarray(vec).reshape((3,) + (1,) * t.ndim) * g
    return v


def leads(t, hr_bpm=72.0, resp=None, noise_uv=0.0, seed=None):
    """{lead: mV array}. resp: respiratory phase 0..1 at t (baseline wander + QRS modulation)."""
    v = dipole(t, hr_bpm)
    if resp is not None:
        v = v * (1.0 - 0.06 * np.asarray(resp))               # lungs inflate: slightly lower voltages
    x, y, z = v
    I = x
    III = -0.5 * x + 0.866 * y
    II = I + III
    out = {"I": I, "II": II, "III": III, "aVR": -(I + II) / 2, "aVL": (I - III) / 2, "aVF": (II + III) / 2}
    for name, deg in PRECORDIAL_DEG.items():
        a = np.radians(deg)
        out[name] = PRECORDIAL_GAIN * (x * np.cos(a) + z * np.sin(a))
    if resp is not None:
        wander = 0.04 * (np.asarray(resp) - 0.5)
        for k in out:
            out[k] = out[k] + wander
    if noise_uv:
        rng = np.random.default_rng(seed)
        for k in out:
            out[k] = out[k] + rng.normal(0, noise_uv / 1000.0, np.shape(t))
    return out


def lead_ii(t, hr_bpm=72.0, resp=None):
    return leads(t, hr_bpm, resp)["II"]


def write_ecg_dicom(path, duration_s, hr_bpm=72.0, rr_bpm=15.0, breathing=True, fs=500, lead_names=LEADS,
                    t0=0.0, depth=1.0, name=None):
    """Write a DICOM ECG waveform file: 12-Lead ECG Waveform Storage for <= 16 s (that IOD's limit),
    General ECG Waveform Storage for longer recordings. Samples int16, 2.5 uV per LSB."""
    from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, PYDICOM_IMPLEMENTATION_UID, generate_uid

    from .motion import respiratory_phase

    n = int(round(duration_s * fs))
    t = t0 + np.arange(n) / fs
    resp = np.array([respiratory_phase(x, rr_bpm) for x in t]) * depth if breathing else None
    sig = leads(t, hr_bpm, resp, noise_uv=8.0, seed=0)
    sens = 2.5                                                     # uV per LSB
    data = np.stack([np.clip(np.round(sig[l] * 1000.0 / sens), -32768, 32767) for l in lead_names], 1).astype(np.int16)

    twelve = duration_s <= 16.0 and len(lead_names) <= 12
    sop_class = "1.2.840.10008.5.1.4.1.1.9.1.1" if twelve else "1.2.840.10008.5.1.4.1.1.9.1.2"
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = sop_class
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = PYDICOM_IMPLEMENTATION_UID
    ds = FileDataset(path, {}, file_meta=meta, preamble=b"\0" * 128)
    now = datetime.datetime.now()
    d, tm = now.strftime("%Y%m%d"), now.strftime("%H%M%S")
    ds.SOPClassUID, ds.SOPInstanceUID = sop_class, meta.MediaStorageSOPInstanceUID
    ds.SpecificCharacterSet = "ISO_IR 100"
    ds.PatientName = "SYNTHETIC^LIVMACH" + (f"_{name.upper()}" if name else "")
    ds.PatientID = "SYNTH-LIVMACH-0001"
    ds.PatientBirthDate = ""
    ds.PatientSex = "O"
    ds.StudyInstanceUID, ds.SeriesInstanceUID = generate_uid(), generate_uid()
    ds.StudyDate = ds.SeriesDate = ds.ContentDate = d
    ds.StudyTime = ds.SeriesTime = ds.ContentTime = tm
    ds.AcquisitionDateTime = now.strftime("%Y%m%d%H%M%S")
    ds.StudyID = "1"
    ds.AccessionNumber = ""
    ds.ReferringPhysicianName = ""
    ds.StudyDescription = "SYNTHETIC ECG, livmach digital twin (not clinical)"
    ds.SeriesDescription = f"SYNTH ECG {len(lead_names)}-lead {duration_s:g} s, HR {hr_bpm:g} bpm"
    ds.Modality = "ECG"
    ds.SeriesNumber = 1
    ds.InstanceNumber = 1
    ds.Manufacturer = "livmach"
    ds.ManufacturerModelName = "LivMach digital twin"
    ds.SoftwareVersions = "livmach"
    ds.ImageComments = "SYNTHETIC: generated from a computational model, not a recording of a person"
    ds.AcquisitionContextSequence = []
    wf = Dataset()
    wf.MultiplexGroupTimeOffset = 0.0
    wf.WaveformOriginality = "ORIGINAL"
    wf.NumberOfWaveformChannels = len(lead_names)
    wf.NumberOfWaveformSamples = n
    wf.SamplingFrequency = float(fs)
    wf.MultiplexGroupLabel = "RHYTHM"
    chans = []
    for l in lead_names:
        c = Dataset()
        c.ChannelLabel = l
        c.WaveformChannelNumber = len(chans) + 1
        src = Dataset()
        src.CodeValue, src.CodingSchemeDesignator, src.CodingSchemeVersion = SCPECG[l], "SCPECG", "1.3"
        src.CodeMeaning = f"Lead {l}"
        c.ChannelSourceSequence = [src]
        c.ChannelSensitivity = f"{sens:g}"
        u = Dataset()
        u.CodeValue, u.CodingSchemeDesignator, u.CodeMeaning = "uV", "UCUM", "microvolt"
        c.ChannelSensitivityUnitsSequence = [u]
        c.ChannelSensitivityCorrectionFactor = "1"
        c.ChannelBaseline = "0"
        c.ChannelTimeSkew = "0"
        c.WaveformBitsStored = 16
        c.FilterLowFrequency = "0.05"
        c.FilterHighFrequency = "150"
        chans.append(c)
    wf.ChannelDefinitionSequence = chans
    wf.WaveformBitsAllocated = 16
    wf.WaveformSampleInterpretation = "SS"
    wf.WaveformData = data.tobytes()
    ds.WaveformSequence = [wf]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ds.save_as(path, enforce_file_format=True)
    return path, ("12-lead ECG" if twelve else "General ECG")
