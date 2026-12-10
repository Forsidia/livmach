"""livmach-body viewer: real-time 3D view of the body model.

    python -m livmach view

Simulation mode   breathing + heartbeat, animated on the GPU: every organ mesh carries its rest-pose
                  displacement fields (livmach.motion) as vertex attributes, and a vertex-shader replacement
                  adds r*B + c*H + a*P. Per frame only three uniforms per actor change; no vertex data moves.
Phantom mode      motion frozen at chosen phases; a box widget selects the scan region, scan settings below it;
                  export writes the XCIST phantom + ctsim config (+ Slicer / DICOM ground truth) and can run
                  ctsim right away.
Click an organ to identify it (picking uses the rest pose).
"""
import os
import time

import numpy as np

from . import CTSIM_ROOT, MODEL_DIR, tissues
from .catalog import SYSTEMS
from .contrast import LABELS as CONTRAST_LABELS
from .motion import Motion, cardiac_phase, pulse_phase, respiratory_phase

SLICER = os.environ.get("LIVMACH_SLICER", os.path.expanduser("~/Slicer/Slicer"))
WEASIS = os.environ.get("LIVMACH_WEASIS", "/opt/weasis/bin/Weasis")

_VS_DEC = "//VTK::PositionVC::Dec\nin vec3 dBreath;\nin vec3 dHeart;\nin vec3 dPulse;"
_VS_IMPL = ("vec4 vMC = vertexMC + vec4(uBreath * dBreath + uHeart * dHeart + uPulse * dPulse, 0.0);\n"
            "  vertexVCVSOutput = MCVCMatrix * vMC;\n  gl_Position = MCDCMatrix * vMC;")


# ---------------------------------------------------------------------------- X-ray preview (no Qt needed)
def xray_image(view="AP", box=None, h=2.0):
    """Windowed radiograph (uint8 [rows, cols], superior at the top) from the whole-body atlas, optionally
    cropped to box = (x0, x1, y0, y1, z0, z1) mm."""
    from .voxel import load_atlas, xray
    a = load_atlas(MODEL_DIR, h)
    lab, o = a["labels"], a["origin_xyz"]
    if box is not None:
        i0 = np.clip(np.floor((np.array(box[0::2]) - o) / h).astype(int), 0, None)
        i1 = np.clip(np.ceil((np.array(box[1::2]) - o) / h).astype(int) + 1, None, lab.shape[::-1])
        lab = lab[i0[2]:i1[2], i0[1]:i1[1], i0[0]:i1[0]]
    img = xray(lab, h, view)
    sel = img[img > 0.05]
    lo, hi = np.percentile(sel, [2, 99.7]) if sel.size else (0, 1)
    return (np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)[::-1] * 255).astype(np.uint8)


def save_xray(path, view="AP"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.imsave(path, xray_image(view), cmap="gray")


# ---------------------------------------------------------------------------- viewer
def run(smoke_dir=None):
    """smoke_dir: test mode, saves a screenshot per mode there and quits (no interaction)."""
    import pyvista as pv
    import vtk
    from PySide6 import QtCore, QtGui, QtWidgets
    from pyvistaqt import QtInteractor

    from .export_ctsim import region_around
    from .voxel import Model

    class ExportWorker(QtCore.QThread):
        line = QtCore.Signal(str)
        done = QtCore.Signal(str)

        def __init__(self, kw):
            super().__init__()
            self.kw = kw

        def run(self):
            try:
                from .export_ctsim import export
                kw = dict(self.kw)
                model, motion, phases = kw.pop("model"), kw.pop("motion"), kw.pop("phases")
                r, c = phases
                meshes = None
                if r > 0 or c > 0:
                    self.line.emit(f"[export] deforming meshes to breathing {r:.2f}, cardiac {c:.2f}")
                    meshes = motion.deform(model.ct, [o["key"] for o in model.meta["organs"]], r, c)
                cfg = export(model=model, meshes=meshes, log=self.line.emit,
                             extra_provenance={"respiratory_phase": r, "cardiac_phase": c}, **kw)
                self.done.emit(cfg)
            except Exception as e:                                      # report in the log, keep the GUI alive
                import traceback
                self.line.emit("[export] FAILED: " + "".join(traceback.format_exception(e))[-2000:])
                self.done.emit("")

    class Window(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("livmach-body: digital twin viewer")
            self.model = Model()
            self.meta = self.model.meta
            self.motion = Motion(self.meta)
            self.by_key = {o["key"]: o for o in self.meta["organs"]}
            self.t0 = time.perf_counter()
            self.t_paused = 0.0
            self.playing = True
            self.last_cfg = None
            self.last_out = None

            split = QtWidgets.QSplitter()
            self.setCentralWidget(split)
            panel = QtWidgets.QWidget()
            self.pl = QtInteractor(split)
            scroll = QtWidgets.QScrollArea()
            scroll.setWidget(panel)
            scroll.setWidgetResizable(True)
            scroll.setMinimumWidth(380)
            split.addWidget(scroll)
            split.addWidget(self.pl)
            split.setStretchFactor(1, 1)
            self.lay = QtWidgets.QVBoxLayout(panel)

            self._build_scene()
            self._build_organ_panel()
            self.tabs = QtWidgets.QTabWidget()
            self.tabs.addTab(self._build_sim_tab(), "Simulation")
            self.tabs.addTab(self._build_phantom_tab(), "Phantom")
            self.tabs.currentChanged.connect(self._mode_changed)
            self.lay.addWidget(self.tabs)
            self.log = QtWidgets.QPlainTextEdit()
            self.log.setReadOnly(True)
            self.log.setMaximumBlockCount(2000)
            self.log.setMinimumHeight(140)
            self.lay.addWidget(self.log)
            self.status = self.statusBar()
            self.fps_label = QtWidgets.QLabel()
            self.status.addPermanentWidget(self.fps_label)
            self.frames, self.fps_t = 0, time.perf_counter()

            self.timer = QtCore.QTimer(self)
            self.timer.timeout.connect(self._tick)
            self.timer.start(16)
            self.proc = None
            self._log(f"Model: {len(self.meta['organs'])} organs, built {self.meta.get('built')}. "
                      f"Frame: {self.meta['frame']}")
            self._log("Attribution: " + "; ".join(self.meta["attribution"]))

        # ------------------------------------------------------------ scene
        def _build_scene(self):
            pl = self.pl
            pl.set_background("#1d2027", top="#3a4050")
            pl.enable_depth_peeling(6)
            pl.enable_anti_aliasing("fxaa")
            meshes = self.model.view_meshes()
            self.actors, self.uniforms, self.actor_key = {}, [], {}
            for o in self.meta["organs"]:
                k = o["key"]
                V, F = meshes[k + "_v"], meshes[k + "_f"]
                poly = pv.PolyData(V, np.hstack([np.full((len(F), 1), 3), F]).ravel())
                poly = poly.compute_normals(split_vertices=False, consistent_normals=False, auto_orient_normals=False)
                B, H, P = self.motion.fields(k, np.asarray(poly.points), F)
                for name, arr in (("dBreath", B), ("dHeart", H), ("dPulse", P)):
                    poly.point_data[name] = arr
                m = vtk.vtkOpenGLPolyDataMapper()
                m.SetInputData(poly)
                m.ScalarVisibilityOff()
                # positions must reach the shader in mm: VTK's automatic VBO shift/scale (for coordinates far from
                # the origin) would put vertexMC in normalised units and magnify the displacement fields
                m.SetVBOShiftScaleMethod(0)                    # 0 = DISABLE_SHIFT_SCALE
                for name in ("dBreath", "dHeart", "dPulse"):
                    m.MapDataArrayToVertexAttribute(name, name, vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, -1)
                a = vtk.vtkActor()
                a.SetMapper(m)
                prop = a.GetProperty()
                prop.SetColor(*o["color"])
                prop.SetOpacity(SYSTEMS[o["system"]][1])
                prop.SetInterpolationToPhong()
                prop.SetSpecular(0.25)
                prop.SetSpecularPower(25)
                sp = a.GetShaderProperty()
                sp.AddVertexShaderReplacement("//VTK::PositionVC::Dec", True, _VS_DEC, False)
                sp.AddVertexShaderReplacement("//VTK::PositionVC::Impl", True, _VS_IMPL, False)
                u = sp.GetVertexCustomUniforms()
                for name in ("uBreath", "uHeart", "uPulse"):
                    u.SetUniformf(name, 0.0)
                pl.add_actor(a, reset_camera=False, name=k)
                self.actors[k] = a
                self.uniforms.append(u)
                self.actor_key[a] = k
            pl.add_axes(xlabel="L", ylabel="P", zlabel="S")
            self.reset_view()
            # picking: click (press + release without dragging)
            self._press = None
            pl.iren.add_observer("LeftButtonPressEvent", self._on_press)
            pl.iren.add_observer("LeftButtonReleaseEvent", self._on_release)
            self.picker = vtk.vtkPropPicker()
            # scan box (phantom mode)
            self.box_widget = pl.add_box_widget(self._on_box, bounds=(-150, 150, -120, 120, 1190, 1410),
                                                rotation_enabled=False, color="#ffd400", outline_translation=True)
            self.box_widget.SetHandleSize(0.003)              # default handles are large spheres that hide anatomy
            self.box_widget.Off()

        def reset_view(self, view="front"):
            lo, hi = self.model.bounds()
            c = (lo + hi) / 2
            dist = 1.15 * (hi[2] - lo[2]) / (2 * np.tan(np.radians(15)))
            dirs = {"front": (0, -1, 0), "back": (0, 1, 0), "left": (1, 0, 0), "right": (-1, 0, 0)}
            d = np.array(dirs[view], float)
            self.pl.camera_position = [tuple(c + d * dist), tuple(c), (0, 0, 1)]
            self.pl.camera.view_angle = 30
            self.pl.reset_camera_clipping_range()
            self.pl.render()

        def _on_press(self, obj, ev):
            self._press = self.pl.iren.interactor.GetEventPosition()

        def _on_release(self, obj, ev):
            pos = self.pl.iren.interactor.GetEventPosition()
            if self._press is None or abs(pos[0] - self._press[0]) + abs(pos[1] - self._press[1]) > 3:
                return
            if self.picker.Pick(pos[0], pos[1], 0, self.pl.renderer):
                k = self.actor_key.get(self.picker.GetActor())
                if k:
                    o = self.by_key[k]
                    t = o["tissue"]
                    self.status.showMessage(
                        f"{o['name']}  |  system: {SYSTEMS[o['system']][0]}  |  tissue: {t} "
                        f"({tissues.density(t)} g/cm³, ~{tissues.hu(t)} HU)  |  volume {o['build']['volume_ml']:.0f} ml"
                        f"  |  {len(o['build']['source_objects'])} Z-Anatomy objects")

        # ------------------------------------------------------------ organ panel
        def _build_organ_panel(self):
            box = QtWidgets.QGroupBox("Systems and organs")
            v = QtWidgets.QVBoxLayout(box)
            self.tree = QtWidgets.QTreeWidget()
            self.tree.setHeaderLabels(["Structure", "Opacity"])
            self.tree.setMinimumHeight(260)
            self.sys_items = {}
            for s, (sname, op) in SYSTEMS.items():
                organs = [o for o in self.meta["organs"] if o["system"] == s]
                if not organs:
                    continue
                it = QtWidgets.QTreeWidgetItem(self.tree, [sname])
                it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsAutoTristate)
                it.setCheckState(0, QtCore.Qt.Checked)
                sl = QtWidgets.QSlider(QtCore.Qt.Horizontal)
                sl.setRange(0, 100)
                sl.setValue(int(op * 100))
                sl.setMaximumWidth(110)
                sl.valueChanged.connect(lambda val, s=s: self._set_opacity(s, val / 100))
                self.tree.setItemWidget(it, 1, sl)
                for o in organs:
                    c = QtWidgets.QTreeWidgetItem(it, [o["name"]])
                    c.setFlags(c.flags() | QtCore.Qt.ItemIsUserCheckable)
                    c.setCheckState(0, QtCore.Qt.Checked)
                    c.setData(0, QtCore.Qt.UserRole, o["key"])
                    col = QtGui.QColor.fromRgbF(*o["color"])
                    c.setIcon(0, self._swatch(col))
                self.sys_items[s] = it
            self.tree.itemChanged.connect(self._item_changed)
            self.tree.setColumnWidth(0, 230)
            v.addWidget(self.tree)
            row = QtWidgets.QHBoxLayout()
            for txt in ("front", "back", "left", "right"):
                b = QtWidgets.QPushButton(txt.capitalize())
                b.clicked.connect(lambda _=False, t=txt: self.reset_view(t))
                row.addWidget(b)
            v.addLayout(row)
            self.lay.addWidget(box)

        def _swatch(self, col):
            pm = QtGui.QPixmap(12, 12)
            pm.fill(col)
            return QtGui.QIcon(pm)

        def _item_changed(self, item, col):
            k = item.data(0, QtCore.Qt.UserRole)
            if k:
                self.actors[k].SetVisibility(item.checkState(0) == QtCore.Qt.Checked)
                self.pl.render()

        def _set_opacity(self, system, val):
            for o in self.meta["organs"]:
                if o["system"] == system:
                    self.actors[o["key"]].GetProperty().SetOpacity(val)
            self.pl.render()

        # ------------------------------------------------------------ simulation tab
        def _build_sim_tab(self):
            w = QtWidgets.QWidget()
            f = QtWidgets.QFormLayout(w)
            self.play_btn = QtWidgets.QPushButton("Pause")
            self.play_btn.clicked.connect(self._toggle_play)
            f.addRow(self.play_btn)
            self.breath_on = QtWidgets.QCheckBox("Breathing")
            self.breath_on.setChecked(True)
            self.heart_on = QtWidgets.QCheckBox("Heartbeat")
            self.heart_on.setChecked(True)
            row = QtWidgets.QHBoxLayout()
            row.addWidget(self.breath_on)
            row.addWidget(self.heart_on)
            f.addRow(row)
            self.rr = QtWidgets.QDoubleSpinBox(); self.rr.setRange(4, 40); self.rr.setValue(15); self.rr.setSuffix(" /min")
            self.hr = QtWidgets.QDoubleSpinBox(); self.hr.setRange(30, 200); self.hr.setValue(72); self.hr.setSuffix(" bpm")
            self.depth = QtWidgets.QSpinBox(); self.depth.setRange(0, 300); self.depth.setValue(100); self.depth.setSuffix(" %")
            self.speed = QtWidgets.QDoubleSpinBox(); self.speed.setRange(0.1, 4); self.speed.setValue(1.0); self.speed.setSuffix(" x")
            f.addRow("Respiratory rate", self.rr)
            f.addRow("Heart rate", self.hr)
            f.addRow("Breathing depth", self.depth)
            f.addRow("Time scale", self.speed)
            self.phase_label = QtWidgets.QLabel()
            f.addRow("Phase", self.phase_label)
            return w

        def _toggle_play(self):
            self.playing = not self.playing
            self.play_btn.setText("Pause" if self.playing else "Play")

        def _sim_time(self):
            now = time.perf_counter()
            dt = now - getattr(self, "_last", now)
            self._last = now
            if self.playing:
                self.t_paused += dt * self.speed.value()
            return self.t_paused

        def _set_phase(self, r, c, a):
            for u in self.uniforms:
                u.SetUniformf("uBreath", float(r))
                u.SetUniformf("uHeart", float(c))
                u.SetUniformf("uPulse", float(a))

        def _tick(self):
            if self.tabs.currentIndex() == 0:
                t = self._sim_time()
                r = respiratory_phase(t, self.rr.value()) * self.depth.value() / 100 if self.breath_on.isChecked() else 0
                c = cardiac_phase(t, self.hr.value()) if self.heart_on.isChecked() else 0
                a = pulse_phase(t, self.hr.value()) if self.heart_on.isChecked() else 0
                self._set_phase(r, c, a)
                self.phase_label.setText(f"breath {r:.2f}   heart {c:.2f}   pulse {a:.2f}")
                self.pl.render()
            self.frames += 1
            now = time.perf_counter()
            if now - self.fps_t > 1.0:
                self.fps_label.setText(f"{self.frames / (now - self.fps_t):.0f} fps")
                self.frames, self.fps_t = 0, now

        # ------------------------------------------------------------ phantom tab
        def _build_phantom_tab(self):
            w = QtWidgets.QWidget()
            f = QtWidgets.QFormLayout(w)
            self.preset = QtWidgets.QComboBox()
            self.presets = {"Chest": ["lung_left", "lung_right"], "Heart": ["heart"], "Upper abdomen": ["liver", "stomach", "spleen"],
                            "Kidneys": ["kidney_left", "kidney_right"], "Pelvis": ["pelvis", "bladder"], "Head": ["skull"],
                            "Neck": ["thyroid"]}
            self.preset.addItems(["(custom)"] + list(self.presets))
            self.preset.currentTextChanged.connect(self._apply_preset)
            f.addRow("Region preset", self.preset)
            self.spin = {}
            for lab in ("Centre X (L)", "Centre Y (P)", "Centre Z (S)", "Size X", "Size Y", "Size Z"):
                s = QtWidgets.QDoubleSpinBox()
                s.setRange(-2000, 2000) if lab.startswith("Centre") else s.setRange(10, 1000)
                s.setDecimals(0)
                s.setSuffix(" mm")
                s.valueChanged.connect(self._spin_changed)
                self.spin[lab] = s
                f.addRow(lab, s)
            self.voxel = QtWidgets.QComboBox()
            self.voxel.addItems(["0.5", "0.75", "1.0", "1.5", "2.0"])
            self.voxel.setCurrentText("1.0")
            f.addRow("Voxel size (mm)", self.voxel)
            self.ss = QtWidgets.QSpinBox(); self.ss.setRange(1, 4); self.ss.setValue(2)
            f.addRow("Supersampling", self.ss)
            self.r_phase = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.r_phase.setRange(0, 100)
            self.c_phase = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.c_phase.setRange(0, 100)
            self.r_phase.valueChanged.connect(self._phantom_phase)
            self.c_phase.valueChanged.connect(self._phantom_phase)
            f.addRow("Breathing (exhale→inhale)", self.r_phase)
            f.addRow("Heart (diastole→systole)", self.c_phase)
            self.contrast = QtWidgets.QComboBox()
            for key, label in CONTRAST_LABELS.items():
                self.contrast.addItem(label, key)
            self.contrast.setToolTip("Iodinated contrast: makes blood (heart, vessels) and enhancing organs visible "
                                     "on CT, as in a contrast-enhanced scan")
            f.addRow("Contrast", self.contrast)
            self.dose = QtWidgets.QSpinBox()
            self.dose.setRange(10, 300)
            self.dose.setValue(100)
            self.dose.setSuffix(" % dose")
            self.contrast.currentIndexChanged.connect(lambda _i: self.dose.setEnabled(self.contrast.currentData() != "none"))
            self.dose.setEnabled(False)
            f.addRow("Contrast dose", self.dose)
            self.name = QtWidgets.QLineEdit("chest")
            f.addRow("Export name", self.name)
            self.scan_mode = QtWidgets.QComboBox()
            self.scan_mode.addItems(["Export only", "Export + ctsim quick scan (1 segment)", "Export + ctsim full scan"])
            # scan simulation is parked until a faster CT / X-ray simulator is connected: keep the options, greyed out
            for i in (1, 2):
                item = self.scan_mode.model().item(i)
                item.setEnabled(False)
                item.setToolTip("Disabled for now: CT/X-ray scan simulation will be connected here")
            self.scan_mode.setToolTip("Scan simulation (ctsim) is disabled for now; the export works without it")
            f.addRow("Scan simulation", self.scan_mode)
            self.scan_info = QtWidgets.QLabel()
            self.scan_info.setWordWrap(True)
            f.addRow(self.scan_info)
            b = QtWidgets.QPushButton("Export phantom")
            b.clicked.connect(self._export)
            self.export_btn = b
            f.addRow(b)
            row = QtWidgets.QHBoxLayout()
            for txt, fn in (("X-ray AP", lambda: self._xray("AP")), ("X-ray LAT", lambda: self._xray("LAT")),
                            ("Open in Slicer", self._open_slicer), ("Open in Weasis", self._open_weasis)):
                bb = QtWidgets.QPushButton(txt)
                bb.clicked.connect(fn)
                row.addWidget(bb)
            f.addRow(row)
            self._set_box(*self._region_box(self.presets["Chest"]))
            return w

        def _region_box(self, keys):
            c, zs = region_around(self.model, keys)
            by = [self.by_key[k]["build"]["bbox_mm"] for k in keys]
            lo, hi = np.min([b[0] for b in by], 0), np.max([b[1] for b in by], 0)
            sx, sy = max(hi[0] - lo[0] + 40, 120), max(hi[1] - lo[1] + 40, 120)
            return c, (sx, sy, zs)

        def _apply_preset(self, name):
            if name in self.presets:
                self._set_box(*self._region_box(self.presets[name]))
                self.name.setText(name.lower().replace(" ", "_"))

        def _set_box(self, c, size):
            self._updating = True
            for lab, v in zip(("Centre X (L)", "Centre Y (P)", "Centre Z (S)"), c):
                self.spin[lab].setValue(v)
            for lab, v in zip(("Size X", "Size Y", "Size Z"), size):
                self.spin[lab].setValue(v)
            self._updating = False
            self._spin_changed()

        def _bounds(self):
            c = [self.spin[l].value() for l in ("Centre X (L)", "Centre Y (P)", "Centre Z (S)")]
            s = [self.spin[l].value() for l in ("Size X", "Size Y", "Size Z")]
            return [c[0] - s[0] / 2, c[0] + s[0] / 2, c[1] - s[1] / 2, c[1] + s[1] / 2, c[2] - s[2] / 2, c[2] + s[2] / 2]

        def _spin_changed(self, *_):
            if getattr(self, "_updating", False):
                return
            self.box_widget.PlaceWidget(self._bounds())
            self._update_scan_info()
            self.pl.render()

        def _on_box(self, box):
            if not hasattr(self, "spin"):            # fired once while the widget is created
                return
            b = box.bounds
            self._updating = True
            for lab, v in zip(("Centre X (L)", "Centre Y (P)", "Centre Z (S)"), ((b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2)):
                self.spin[lab].setValue(v)
            for lab, v in zip(("Size X", "Size Y", "Size Z"), (b[1] - b[0], b[3] - b[2], b[5] - b[4])):
                self.spin[lab].setValue(v)
            self._updating = False
            self.preset.blockSignals(True)
            self.preset.setCurrentIndex(0)
            self.preset.blockSignals(False)
            self._update_scan_info()

        def _update_scan_info(self):
            sz = self.spin["Size Z"].value()
            n_seg = max(1, int(sz // 32))
            fov = float(np.clip(max(self.spin["Size X"].value(), self.spin["Size Y"].value()), 200, 500))
            self.scan_info.setText(f"Scan: {n_seg} x 32 mm axial segments ({n_seg * 32} mm, 1 mm slices), recon FOV "
                                   f"{fov:.0f} mm, 120 kVp (ctsim thorax protocol). The phantom keeps the whole body "
                                   f"cross-section in-plane.")

        def _phantom_phase(self, *_):
            if self.tabs.currentIndex() == 1:
                r, c = self.r_phase.value() / 100, self.c_phase.value() / 100
                self._set_phase(r, c, c)
                self.pl.render()

        def _mode_changed(self, idx):
            if idx == 1:
                self.box_widget.On()
                self._phantom_phase()
            else:
                self.box_widget.Off()
            self.pl.render()

        # ------------------------------------------------------------ export / ctsim / external viewers
        def _log(self, s):
            self.log.appendPlainText(s.rstrip())

        def _export(self):
            name = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in self.name.text()) or "region"
            b = self._bounds()
            kw = dict(name=name, center=[(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2],
                      z_size_mm=b[5] - b[4], voxel_mm=float(self.voxel.currentText()), supersample=self.ss.value(),
                      fov_mm=float(np.clip(max(b[1] - b[0], b[3] - b[2]), 200, 500)),
                      model=self.model, motion=self.motion,
                      phases=(self.r_phase.value() / 100, self.c_phase.value() / 100),
                      contrast=self.contrast.currentData(), contrast_dose=self.dose.value() / 100)
            self.export_btn.setEnabled(False)
            self.worker = ExportWorker(kw)
            self.worker.line.connect(self._log)
            self.worker.done.connect(self._exported)
            self.worker.start()

        def _exported(self, cfg):
            self.export_btn.setEnabled(True)
            if not cfg:
                return
            self.last_cfg, self.last_out = cfg, os.path.dirname(cfg)
            mode = self.scan_mode.currentIndex()
            if mode == 0:
                return
            py = os.path.join(CTSIM_ROOT, ".venv", "bin", "python")
            args = [os.path.join(CTSIM_ROOT, "generate_icrp_ct.py"), "--config", cfg, "--skip-slicer"]
            if mode == 1:
                args.append("--quick")
            self.proc = QtCore.QProcess(self)
            self.proc.setWorkingDirectory(CTSIM_ROOT)
            self.proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
            self.proc.readyReadStandardOutput.connect(
                lambda: self._log(bytes(self.proc.readAllStandardOutput()).decode(errors="replace")))
            self.proc.finished.connect(lambda code, _s: self._log(f"[ctsim] finished with exit code {code}"))
            self._log(f"[ctsim] {py} {' '.join(args)}")
            self.proc.start(py, args)

        def _scan_dicom_dirs(self):
            if not self.last_out:
                return []
            out = []
            for root, dirs, _ in os.walk(os.path.join(self.last_out, "scans")):
                if os.path.basename(root) == "DICOM":
                    out.append(root)
            return out

        def _open_slicer(self):
            if not self.last_out:
                self._log("Export a phantom first.")
                return
            from .imaging_io import write_slicer_loader
            # Slicer cannot parse multi-line --python-code: hand it a script file instead
            script = write_slicer_loader(self.last_out, self._scan_dicom_dirs())
            QtCore.QProcess.startDetached(SLICER, ["--python-script", script])
            self._log(f"[slicer] {SLICER} --python-script {script}")

        def _open_weasis(self):
            if not self.last_out:
                self._log("Export a phantom first.")
                return
            dirs = [os.path.join(self.last_out, "views", "DICOM_groundtruth")] + self._scan_dicom_dirs()
            arg = "$dicom:get " + " ".join(f'-l "{d}"' for d in dirs)
            QtCore.QProcess.startDetached(WEASIS, [arg])
            self._log(f"[weasis] opening {', '.join(dirs)}")

        def _xray(self, view):
            img = xray_image(view, box=self._bounds() if self.tabs.currentIndex() == 1 else None)
            h, w = img.shape
            q = QtGui.QImage(np.ascontiguousarray(img).data, w, h, w, QtGui.QImage.Format_Grayscale8).copy()
            dlg = QtWidgets.QDialog(self)
            dlg.setWindowTitle(f"X-ray preview ({view}, rest pose, 2 mm atlas)")
            lab = QtWidgets.QLabel()
            scale = max(1, int(700 / max(h, 1)))
            lab.setPixmap(QtGui.QPixmap.fromImage(q).scaled(w * scale * 2, h * scale * 2, QtCore.Qt.KeepAspectRatio,
                                                             QtCore.Qt.SmoothTransformation))
            QtWidgets.QVBoxLayout(dlg).addWidget(lab)
            dlg.show()

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = Window()
    win.resize(1600, 1000)
    win.show()
    if smoke_dir:
        os.makedirs(smoke_dir, exist_ok=True)

        def shot(name):
            win.grab().save(os.path.join(smoke_dir, name + ".png"))
            win._log(f"[smoke] {name}: {win.fps_label.text()}")

        steps = [(1500, lambda: (win._toggle_play(), win._set_phase(0, 0, 0), win.pl.render())),
                 (1800, lambda: shot("rest")), (1900, win._toggle_play), (2500, lambda: shot("simulation")), (2600, lambda: win.tabs.setCurrentIndex(1)),
                 (2700, lambda: win.r_phase.setValue(100)), (4000, lambda: shot("phantom")),
                 (4100, lambda: print(win.log.toPlainText())), (4200, app.quit)]
        for ms, fn in steps:
            QtCore.QTimer.singleShot(ms, fn)
    app.exec()
