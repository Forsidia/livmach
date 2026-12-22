"""Body monitor: a bedside-monitor style window for the digital twin, driven by the viewer's simulation clock.

Traces (sweep display with an erase gap, like a hospital monitor):
  ECG lead II     livmach.ecg, R peaks at the beats of the circulation model (livmach.circulation)
  ABP             arterial blood pressure: aortic pressure of the circulation model
  Pleth (SpO2)    peripheral pulse: the aortic pressure wave, delayed by the pulse transit time to the finger
  Resp            the breathing phase that moves diaphragm and chest
With the circulation model off (viewer checkbox) the old fixed waveforms of livmach.motion are used.
Numeric tiles: HR, ABP (SYS/DIA and mean), SpO2, RR. New channels: add a Trace + Tile in BodyMonitor._channels().
ECG export: choose leads and duration, writes a DICOM ECG waveform (livmach.ecg.write_ecg_dicom).
"""
import os

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from . import ROOT
from .ecg import LEADS, leads
from .circulation import REF_DBP, REF_SBP
from .motion import pulse_phase, respiratory_phase

BG = QtGui.QColor(8, 10, 12)
PLETH_DELAY_S = 0.15        # pulse transit time aorta -> finger (photoplethysmograph)


class Trace(QtWidgets.QWidget):
    """Sweep trace: samples are written at x = (t mod sweep), an erase gap runs ahead of the cursor."""

    def __init__(self, label, color, sweep_s=6.0, fs=250, yrange=(-1, 1), gap_s=0.25):
        super().__init__()
        self.label, self.color = label, QtGui.QColor(color)
        self.sweep, self.fs, self.yr, self.gap = sweep_s, fs, yrange, gap_s
        self.buf = np.full(int(sweep_s * fs), np.nan)
        self.last_i = None
        self.setMinimumHeight(90)

    def push(self, t, values):
        n = len(self.buf)
        idx = np.round(np.asarray(t) * self.fs).astype(np.int64) % n     # round: t = k / fs exactly
        self.buf[idx] = values
        g = int(self.gap * self.fs)
        cur = int(idx[-1]) if len(idx) else 0
        self.buf[(cur + 1 + np.arange(g)) % n] = np.nan
        self.update()

    def clear(self):
        self.buf[:] = np.nan
        self.update()

    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), BG)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.setPen(QtGui.QPen(QtGui.QColor(40, 44, 48), 1))
        p.drawLine(0, h - 1, w, h - 1)
        p.setPen(self.color)
        f = p.font(); f.setPointSize(9); f.setBold(True); p.setFont(f)
        p.drawText(6, 14, self.label)
        lo, hi = self.yr
        n = len(self.buf)
        xs = np.arange(n) * (w - 1) / (n - 1)
        ys = (h - 6) - (self.buf - lo) / (hi - lo) * (h - 22)
        p.setPen(QtGui.QPen(self.color, 1.6))
        path, pen_down = QtGui.QPainterPath(), False
        for x, y in zip(xs, ys):
            if np.isnan(y):
                pen_down = False
                continue
            if pen_down:
                path.lineTo(x, y)
            else:
                path.moveTo(x, y)
                pen_down = True
        p.drawPath(path)
        p.end()


class Tile(QtWidgets.QFrame):
    """Numeric parameter: label, big value, unit."""

    def __init__(self, label, unit, color, size=30):
        super().__init__()
        self.setStyleSheet(f"QFrame {{ background: rgb(8,10,12); border: 1px solid rgb(40,44,48); }}"
                           f"QLabel {{ color: {color}; border: none; }}")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(8, 4, 8, 4)
        top = QtWidgets.QHBoxLayout()
        self.lab = QtWidgets.QLabel(label)
        self.unit = QtWidgets.QLabel(unit)
        top.addWidget(self.lab)
        top.addStretch(1)
        top.addWidget(self.unit)
        lay.addLayout(top)
        self.val = QtWidgets.QLabel("--")
        f = self.val.font(); f.setPointSize(size); f.setBold(True); self.val.setFont(f)
        self.val.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        lay.addWidget(self.val)
        self.setMinimumWidth(150)

    def set(self, text):
        self.val.setText(text)


class BodyMonitor(QtWidgets.QWidget):
    """Separate window. Call tick(t, state) from the viewer's timer with the simulation time and settings."""

    def __init__(self, parent=None, log=print):
        super().__init__(parent, QtCore.Qt.Window)
        self.setWindowTitle("LivMach Body: monitor (synthetic)")
        self.setStyleSheet("background: rgb(8,10,12); color: rgb(200,200,200);")
        self.log = log
        self.t_last = None
        self.state = {}
        grid = QtWidgets.QGridLayout(self)
        grid.setSpacing(4)
        self.rows = self._channels()
        for r, (trace, tile) in enumerate(self.rows):
            grid.addWidget(trace, r, 0)
            grid.addWidget(tile, r, 1)
        grid.setColumnStretch(0, 1)
        for r in range(len(self.rows)):
            grid.setRowStretch(r, 1)
        grid.addWidget(self._export_panel(), len(self.rows), 0, 1, 2)
        self.resize(1000, 660)

    def _channels(self):
        self.ecg = Trace("II  ECG", "#3cff5a", yrange=(-0.6, 1.5))
        self.abp = Trace("ABP  mmHg", "#ff4a4a", yrange=(40, 160))
        self.abp_tile = Tile("ABP", "mmHg", "#ff4a4a", size=20)
        self.pleth = Trace("Pleth  SpO2", "#38d6ff", yrange=(-0.1, 1.1))
        self.resp = Trace("Resp", "#ffe14a", sweep_s=12.0, fs=50, yrange=(-0.1, 1.1))
        self.hr_tile = Tile("HR", "bpm", "#3cff5a")
        self.spo2_tile = Tile("SpO2", "%", "#38d6ff")
        self.rr_tile = Tile("RR", "/min", "#ffe14a")
        return [(self.ecg, self.hr_tile), (self.abp, self.abp_tile), (self.pleth, self.spo2_tile),
                (self.resp, self.rr_tile)]

    def _export_panel(self):
        box = QtWidgets.QGroupBox("ECG export (DICOM waveform)")
        box.setStyleSheet("QGroupBox { color: rgb(200,200,200); border: 1px solid rgb(40,44,48); margin-top: 12px; "
                          "padding-top: 8px; }"
                          "QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; left: 8px; "
                          "padding: 0 4px; }"
                          "QSpinBox, QComboBox, QPushButton { background: rgb(30,34,38); color: rgb(220,220,220); }")
        box.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)
        h = QtWidgets.QHBoxLayout(box)
        self.ecg_leads = QtWidgets.QComboBox()
        self.ecg_leads.addItem("12-lead", LEADS)
        self.ecg_leads.addItem("Lead II only", ["II"])
        self.ecg_dur = QtWidgets.QSpinBox()
        self.ecg_dur.setRange(1, 600)
        self.ecg_dur.setValue(10)
        self.ecg_dur.setSuffix(" s")
        self.ecg_dur.setToolTip("<= 16 s: 12-Lead ECG Waveform Storage; longer: General ECG Waveform Storage")
        self.ecg_fs = QtWidgets.QComboBox()
        for fs in (250, 500, 1000):
            self.ecg_fs.addItem(f"{fs} Hz", fs)
        self.ecg_fs.setCurrentIndex(1)
        b = QtWidgets.QPushButton("Export ECG DICOM")
        b.clicked.connect(self.export_ecg)
        self.weasis_btn = QtWidgets.QPushButton("Open in Weasis")
        self.weasis_btn.setEnabled(False)
        for wdg in (QtWidgets.QLabel("Leads"), self.ecg_leads, QtWidgets.QLabel("Duration"), self.ecg_dur,
                    QtWidgets.QLabel("Sampling"), self.ecg_fs, b, self.weasis_btn):
            h.addWidget(wdg)
        h.addStretch(1)
        self.last_ecg = None
        return box

    # ---------------------------------------------------------------- live
    def tick(self, t, state):
        """state: hr, rr, depth (0..3), heart_on, breath_on; circ: a CirculationDriver already advanced to t, or None."""
        self.state = state
        if not self.isVisible():
            self.t_last = t
            return
        if self.t_last is None or t < self.t_last or t - self.t_last > 10.0:
            self.t_last = t - 0.02
        if t <= self.t_last:
            return
        hr, rr = state["hr"], state["rr"]
        ts = np.arange(np.ceil(self.t_last * 250), np.floor(t * 250) + 1) / 250
        if len(ts):
            resp = np.array([respiratory_phase(x, rr) for x in ts]) * state["depth"] if state["breath_on"] else None
            circ = state.get("circ")
            if state["heart_on"] and circ is not None:
                self.ecg.push(ts, leads(circ.since_r(ts), circ.hr_bpm, resp)["II"])
                self.abp.push(ts, circ.sample("P_SA", ts))
                pl = (circ.sample("P_SA", ts - PLETH_DELAY_S) - REF_DBP) / (REF_SBP - REF_DBP)
                self.pleth.push(ts, np.clip(pl, -0.1, 1.6) / 1.1)
            elif state["heart_on"]:
                self.ecg.push(ts, leads(ts, hr, resp)["II"])
                pw = np.array([pulse_phase(x, hr) for x in ts])
                self.abp.push(ts, REF_DBP + (REF_SBP - REF_DBP) * pw)
                self.pleth.push(ts, pw)
            else:                                                 # flat line (asystole is not modelled)
                self.ecg.push(ts, np.zeros(len(ts)))
                self.abp.push(ts, np.full(len(ts), np.nan))
                self.pleth.push(ts, np.zeros(len(ts)))
        tr = np.arange(np.ceil(self.t_last * 50), np.floor(t * 50) + 1) / 50
        if len(tr):
            self.resp.push(tr, [respiratory_phase(x, rr) * state["depth"] if state["breath_on"] else 0.0 for x in tr])
        self.t_last = t
        circ = state.get("circ")
        v = circ.vitals() if (circ is not None and state["heart_on"]) else None
        if v is not None:
            hr = v["HR"]
            self.abp_tile.set(f"{v['SBP']:.0f}/{v['DBP']:.0f} ({v['MAP']:.0f})")
        else:
            self.abp_tile.set("--")
        self.hr_tile.set(f"{hr:.0f}" if state["heart_on"] else "--")
        self.spo2_tile.set("98" if state["heart_on"] else "--")
        self.rr_tile.set(f"{rr:.0f}" if state["breath_on"] else "--")

    # ---------------------------------------------------------------- export
    def export_ecg(self):
        from .ecg import write_ecg_dicom
        s = self.state or {"hr": 72.0, "rr": 15.0, "depth": 1.0, "breath_on": True, "heart_on": True}
        dur = self.ecg_dur.value()
        lead_names = self.ecg_leads.currentData()
        stamp = QtCore.QDateTime.currentDateTime().toString("yyyyMMdd_HHmmss")
        folder = os.path.join(ROOT, "output", "ecg", f"ecg_{len(lead_names)}lead_{dur}s_{s['hr']:.0f}bpm_{stamp}")
        path, kind = write_ecg_dicom(os.path.join(folder, "ECG.dcm"), float(dur), hr_bpm=s["hr"], rr_bpm=s["rr"],
                                     breathing=s["breath_on"], fs=self.ecg_fs.currentData(), lead_names=lead_names,
                                     depth=s["depth"])
        self.last_ecg = folder
        self.weasis_btn.setEnabled(True)
        self.log(f"[ecg] {kind}, {len(lead_names)} lead(s), {dur} s @ {self.ecg_fs.currentData()} Hz, "
                 f"HR {s['hr']:.0f} bpm -> {path}")
        return path
