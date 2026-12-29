"""LivMach Body viewer: real-time 3D view of the body model.

    python -m livmach view

Simulation mode   breathing + heartbeat, animated on the GPU: every organ mesh carries its rest-pose
                  displacement fields (livmach.motion) as vertex attributes, and a vertex-shader replacement
                  adds r*B + c*H + a*P. Per frame only three uniforms per actor change; no vertex data moves.
Phantom mode      motion frozen at chosen phases; a box widget selects the scan region, scan settings below it;
                  export writes the XCIST phantom + ctsim config (+ Slicer / DICOM ground truth) and can run
                  a simulated CT scan right away (bundled ctsim, fast GPU/CPU backend by default).
Click an organ to identify it (picking uses the rest pose). "Labels on hover" names the structure under the
mouse (livmach.labels: CPU ray cast, at most HOVER_HZ per second, no extra rendering).
"""
import html
import json
import os
import sys
import time

import numpy as np

from . import MODEL_DIR, ROOT, theme, tissues
from .catalog import SYSTEMS
from .circulation import CirculationDriver
from .contrast import LABELS as CONTRAST_LABELS
from .motion import JAW_MAX_DEG, JAW_SLIDE_MM, Motion, cardiac_phase, pulse_phase, respiratory_phase

SLICER = os.environ.get("LIVMACH_SLICER", os.path.expanduser("~/Slicer/Slicer"))
WEASIS = os.environ.get("LIVMACH_WEASIS", "/opt/weasis/bin/Weasis")

# region views of the organ panel: None = whole body; else the organs shown (and framed by the camera); "z_of" (+ pad mm)
# adds every organ centred in the z range of those organs; "scan": the Imaging preset the scan box moves to
REGION_VIEWS = {
    "Whole body": None,
    "Head & teeth": {"organs": ["skull", "maxilla", "mandible", "teeth_upper", "teeth_lower", "gingiva_upper",
                                "gingiva_lower", "eyeballs", "lenses", "irises", "optic_nerves"], "clip_pad": 30.0,
                     "scan": "Head"},
    # face scan: opaque skin over the head with the eyes and teeth (through the eyelid and lip openings)
    "Face": {"organs": ["body", "eyeballs", "lenses", "irises", "teeth_upper", "teeth_lower", "gingiva_upper",
                        "gingiva_lower"], "frame": ["skull", "mandible"], "opacity": {"body": 1.0},
             "clip_pad": 40.0, "scan": "Head"},
    "Thorax": {"organs": ["lung_left", "lung_right", "airways", "heart", "coronary_arteries", "aorta",
                          "pulmonary_arteries", "pulmonary_veins", "vena_cava", "ribcage", "costal_cartilage",
                          "oesophagus", "thyroid"], "scan": "Chest"},
    "Abdomen": {"organs": ["liver", "gallbladder", "stomach", "small_intestine", "large_intestine", "pancreas",
                           "spleen", "kidney_left", "kidney_right", "ureters", "bladder", "adrenals",
                           "visceral_arteries", "portal_renal_veins", "aorta", "vena_cava", "pelvis"],
                "scan": "Upper abdomen"},
}
HOVER_HZ = 30
HOVER_MIN_OPACITY = 0.3     # hover looks through systems fainter than this (skin) unless nothing else is hit

_VS_DEC = "//VTK::PositionVC::Dec\nin vec3 dBreath;\nin vec3 dHeart;\nin vec3 dPulse;\nin float jawW;"
# (uBreath, uHeart, uPulse, uJaw, uJawSlide, uJawPivot are custom uniforms: VTK declares them)
# jaw: rotation about the x axis through the condyles (angle uJaw * jawW) + forward glide (livmach.motion.jaw_rotate)
_VS_JAW = ("float jA = uJaw * jawW; float jC = cos(jA); float jS = sin(jA);\n"
           "  vec3 jQ = vertexMC.xyz - uJawPivot;\n"
           "  vec4 vJ = vec4(uJawPivot + vec3(jQ.x, jQ.y * jC - jQ.z * jS, jQ.y * jS + jQ.z * jC)"
           " - vec3(0.0, uJawSlide * jawW, 0.0), 1.0);\n")
_VS_IMPL = (_VS_JAW + "  vec4 vMC = vJ + vec4(uBreath * dBreath + uHeart * dHeart + uPulse * dPulse, 0.0);\n"
            "  vertexVCVSOutput = MCVCMatrix * vMC;\n  gl_Position = MCDCMatrix * vMC;")
# normals turn with the jaw (VTK's own normal code stays; this follows it)
_VS_NORMAL = ("//VTK::Normal::Impl\n  { float nA = uJaw * jawW; float nC = cos(nA); float nS = sin(nA);\n"
              "    normalVCVSOutput = normalMatrix * vec3(normalMC.x, normalMC.y * nC - normalMC.z * nS,"
              " normalMC.y * nS + normalMC.z * nC); }")


# ---------------------------------------------------------------------------- X-ray preview (no Qt needed)
XRAY_VOXELS = 60e6          # voxel budget of the X-ray preview's on-the-fly rasterisation of the scan box


def xray_image(view="AP", box=None, h=None, model=None, meshes=None):
    """Radiograph (uint8 [rows, cols], superior at the top). With box = (x0, x1, y0, y1, z0, z1) mm, the box is
    rasterised on the fly from the CT meshes (optionally `meshes`, deformed to the current pose) at the finest h
    within XRAY_VOXELS (0.5-2 mm); without a box, the whole body. (The 2 mm atlas used before lost the cortical
    shells of skull and mandible, so bone barely showed.)"""
    from .voxel import Model, rasterize, xray
    model = model or Model()
    if box is None:                                      # the whole body, with a margin
        lo, hi = model.bounds()
        box = (lo[0] - 10, hi[0] + 10, lo[1] - 10, hi[1] + 10, lo[2] - 10, hi[2] + 10)
    b = np.asarray(box, float)
    size = b[1::2] - b[0::2]
    h = h or float(np.clip(np.cbrt(np.prod(size) / XRAY_VOXELS), 0.5, 2.0))
    n = np.maximum(np.ceil(size / h).astype(int), 1)
    lab, _ = rasterize(model, b[0::2] + h / 2, h, (int(n[2]), int(n[1]), int(n[0])), log=lambda *a: None,
                       meshes=meshes)
    return radiograph(xray(lab, h, view), h)


def radiograph(p, h):
    """Display processing of a line-integral image p (mu * mm, [z, u]) as in digital radiography: the slow
    thickness trend (a head or chest is thickest in the middle) is partly removed by an unsharp mask from a
    normalised (body-only) blur, so bone edges, air spaces and the teeth carry the contrast; then a window over
    the body and a slight gamma. Bone white, air black."""
    from scipy import ndimage
    body = p > 0.1                                       # ~5 mm of soft tissue
    if not body.any():
        return np.zeros(p.shape, np.uint8)[::-1]
    sig = 20.0 / h
    m = body.astype(np.float32)
    low = ndimage.gaussian_filter(p * m, sig) / np.maximum(ndimage.gaussian_filter(m, sig), 1e-3)
    q = p - 0.7 * low
    lo, hi = np.percentile(q[body], [1, 99.8])
    out = np.clip((q - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.85
    out *= np.clip(p / 0.6, 0, 1)                        # skin edge fades into the air instead of a bright rim
    return (out[::-1] * 255).astype(np.uint8)


def save_xray(path, view="AP"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.imsave(path, xray_image(view), cmap="gray")


# ---------------------------------------------------------------------------- viewer
def run(smoke_dir=None, on_start=None):
    """smoke_dir: test mode, saves a screenshot per mode there and quits (no interaction).
    on_start: optional callable(window, app), run once the window is up (scripted use, e.g. tools/make_readme_gif.py)."""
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
                jaw = kw.pop("jaw_deg", 0.0)
                meshes = None
                if r > 0 or c > 0 or jaw > 0:
                    self.line.emit(f"[export] deforming meshes to breathing {r:.2f}, cardiac {c:.2f}, jaw {jaw:.0f}°")
                    meshes = motion.deform(model.ct, [o["key"] for o in model.meta["organs"]], r, c, jaw_deg=jaw)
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
            self.setWindowTitle("LivMach")
            self.model = Model()
            self.meta = self.model.meta
            self.motion = Motion(self.meta)
            self.by_key = {o["key"]: o for o in self.meta["organs"]}
            self.t0 = time.perf_counter()
            self.t_paused = 0.0
            self.playing = False                  # paused at start: Play in Physiology > Simulation
            self.last_cfg = None
            self.last_out = None
            self.monitor = None
            self.circ = CirculationDriver()

            split = QtWidgets.QSplitter()
            split.setHandleWidth(1)
            self.setCentralWidget(split)
            # viewport column: toolbar over the 3D view
            vp = QtWidgets.QWidget()
            vl = QtWidgets.QVBoxLayout(vp)
            vl.setContentsMargins(0, 0, 0, 0)
            vl.setSpacing(0)
            self.pl = QtInteractor(vp)
            self._build_scene()
            vl.addWidget(self._build_view_bar())
            vl.addWidget(self.pl, 1)
            # side panel: Anatomy (structure) | Physiology (function)
            side = QtWidgets.QWidget()
            side.setObjectName("SidePanel")
            side.setMinimumWidth(400)
            sv = QtWidgets.QVBoxLayout(side)
            sv.setContentsMargins(14, 14, 14, 8)
            sv.setSpacing(10)
            brand = QtWidgets.QVBoxLayout()
            brand.setSpacing(0)
            t = QtWidgets.QLabel("LivMach")
            t.setObjectName("Brand")
            st = QtWidgets.QLabel(f"Virtual human · {len(self.meta['organs'])} structures")
            st.setObjectName("BrandSub")
            brand.addWidget(t)
            brand.addWidget(st)
            sv.addLayout(brand)
            sw = QtWidgets.QFrame()
            sw.setObjectName("PaneSwitch")
            sh = QtWidgets.QHBoxLayout(sw)
            sh.setContentsMargins(3, 3, 3, 3)
            sh.setSpacing(3)
            self.pane_btns = QtWidgets.QButtonGroup(self)
            for i, (txt, obj, tip) in enumerate((
                    ("Anatomy", "AnatomyBtn", "Structure: systems and organs, imaging (later: histology)"),
                    ("Physiology", "PhysiologyBtn", "Function: simulation and its parameters (later: pathology)"))):
                b = QtWidgets.QPushButton(txt)
                b.setObjectName(obj)
                b.setCheckable(True)
                b.setToolTip(tip)
                b.setCursor(QtCore.Qt.PointingHandCursor)
                self.pane_btns.addButton(b, i)
                sh.addWidget(b)
            sv.addWidget(sw)
            self.panes = QtWidgets.QStackedWidget()
            self.anat_tabs = self._pane_tabs("AnatomyTabs", [
                ("Structures", self._build_organ_panel()),
                ("Imaging", self._build_phantom_tab()),
                ("Histology", None)])
            self.imaging_page = self.anat_tabs.widget(1)
            self.phys_tabs = self._pane_tabs("PhysiologyTabs", [
                ("Simulation", self._build_sim_tab()),
                ("Parameters", self._build_params_tab()),
                ("Pathology", None)])
            for obj, tabs in (("AnatomyPane", self.anat_tabs), ("PhysiologyPane", self.phys_tabs)):
                page = QtWidgets.QWidget()
                page.setObjectName(obj)
                pv_ = QtWidgets.QVBoxLayout(page)
                pv_.setContentsMargins(0, 0, 0, 0)
                pv_.addWidget(tabs)
                self.panes.addWidget(page)
            sv.addWidget(self.panes, 1)
            self.pane_btns.idToggled.connect(lambda i, on: on and (self.panes.setCurrentIndex(i), self._mode_changed()))
            self.anat_tabs.currentChanged.connect(self._mode_changed)
            self.pane_btns.button(0).setChecked(True)
            # console (export / scan log), folded away until something is running
            self.console_btn = QtWidgets.QPushButton()
            self.console_btn.setObjectName("ConsoleToggle")
            self.console_btn.setCheckable(True)
            self.console_btn.setCursor(QtCore.Qt.PointingHandCursor)
            self.log = QtWidgets.QPlainTextEdit()
            self.log.setReadOnly(True)
            self.log.setMaximumBlockCount(2000)
            self.log.setMinimumHeight(150)
            self.console_btn.toggled.connect(self._show_console)
            sv.addWidget(self.console_btn)
            sv.addWidget(self.log)
            self._show_console(False)
            split.addWidget(side)
            split.addWidget(vp)
            split.setStretchFactor(1, 1)
            split.setSizes([450, 1400])
            # let combo boxes shrink with the panel (long export names otherwise force it wider)
            for cb in side.findChildren(QtWidgets.QComboBox):
                cb.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
                cb.setMinimumContentsLength(8)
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
            pl.set_background(theme.VIEWPORT[0], top=theme.VIEWPORT[1])
            pl.enable_depth_peeling(6)
            pl.enable_anti_aliasing("fxaa")
            meshes = self.model.view_meshes()
            self.actors, self.uniforms, self.actor_key = {}, [], {}
            self.polys, self._clipped = {}, {}
            for o in self.meta["organs"]:
                k = o["key"]
                V, F = meshes[k + "_v"], meshes[k + "_f"]
                poly = pv.PolyData(V, np.hstack([np.full((len(F), 1), 3), F]).ravel())
                poly = poly.compute_normals(split_vertices=False, consistent_normals=False, auto_orient_normals=False)
                B, H, P = self.motion.fields(k, np.asarray(poly.points), F)
                for name, arr in (("dBreath", B), ("dHeart", H), ("dPulse", P)):
                    poly.point_data[name] = arr
                poly.point_data["jawW"] = self.motion.jaw_weight(k, np.asarray(poly.points))
                self.polys[k] = poly
                m = vtk.vtkOpenGLPolyDataMapper()
                m.SetInputData(poly)
                m.ScalarVisibilityOff()
                # positions must reach the shader in mm: VTK's automatic VBO shift/scale (for coordinates far from
                # the origin) would put vertexMC in normalised units and magnify the displacement fields
                m.SetVBOShiftScaleMethod(0)                    # 0 = DISABLE_SHIFT_SCALE
                for name in ("dBreath", "dHeart", "dPulse", "jawW"):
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
                sp.AddVertexShaderReplacement("//VTK::Normal::Impl", True, _VS_NORMAL, False)
                u = sp.GetVertexCustomUniforms()
                for name in ("uBreath", "uHeart", "uPulse", "uJaw", "uJawSlide"):
                    u.SetUniformf(name, 0.0)
                piv = self.motion.jaw["pivot"] if self.motion.jaw else np.zeros(3)
                u.SetUniform3f("uJawPivot", [float(x) for x in piv])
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
            # hover labels: the mouse event only stores the position, _tick does the (throttled) ray cast
            self.hover, self._hover_pos, self._hover_t, self._phase = None, None, 0.0, (0.0, 0.0)
            self.hover_label = QtWidgets.QLabel(self, QtCore.Qt.ToolTip | QtCore.Qt.WindowTransparentForInput)
            self.hover_label.setAttribute(QtCore.Qt.WA_ShowWithoutActivating)
            self.hover_label.setTextFormat(QtCore.Qt.RichText)
            self.hover_label.setStyleSheet(f"background:{theme.CARD}; color:{theme.TEXT}; border:1px solid "
                                           f"{theme.BORDER}; border-radius:6px; padding:5px 8px;")
            pl.iren.add_observer("MouseMoveEvent", self._on_hover_move)
            pl.iren.add_observer("LeaveEvent", lambda *_: self._hide_hover())
            # scan box (phantom mode)
            self.box_widget = pl.add_box_widget(self._on_box, bounds=(-150, 150, -120, 120, 1190, 1410),
                                                rotation_enabled=False, color="#ffd400", outline_translation=True)
            self.box_widget.SetHandleSize(0.003)              # default handles are large spheres that hide anatomy
            self.box_widget.Off()

        def reset_view(self, view="front"):
            """Camera preset looking at the current framing box (the region view's, else the whole body)."""
            box = getattr(self, "_frame_box", None)
            if box is None:
                lo, hi = self.model.bounds()
                dist = 1.15 * (hi[2] - lo[2]) / (2 * np.tan(np.radians(15)))
            else:
                lo, hi = box
                dist = 1.2 * np.max(hi - lo) / (2 * np.tan(np.radians(15)))
            c = (lo + hi) / 2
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

        # ------------------------------------------------------------ hover labels
        def _hover_toggled(self, on):
            if on and self.hover is None:
                from .labels import HoverPicker
                self.hover = HoverPicker(self.model.view_meshes(), self.motion, self.model.dir)
            if not on:
                self._hide_hover()

        def _on_hover_move(self, obj, ev):
            if self.hover_on.isChecked():
                self._hover_pos = self.pl.iren.interactor.GetEventPosition()

        def _hide_hover(self):
            self._hover_pos = None
            self.hover_label.hide()

        def _update_hover(self):
            now = time.perf_counter()
            if self._hover_pos is None or now - self._hover_t < 1 / HOVER_HZ:
                return
            if QtWidgets.QApplication.mouseButtons() != QtCore.Qt.NoButton:     # rotating / dragging the box
                self._hide_hover()
                return
            (x, y), self._hover_pos, self._hover_t = self._hover_pos, None, now
            hit = self._hover_pick(x, y)
            if hit is None:
                self.hover_label.hide()
                return
            k, part = hit
            o = self.by_key[k]
            sub = [s for s in (o["name"], SYSTEMS[o["system"]][0]) if s != (part or o["name"])]
            self.hover_label.setText(f"<b>{html.escape(part or o['name'])}</b><br>"
                                     f"<span style='color:#b8bfd0'>{html.escape(' · '.join(sub))}</span>")
            self.hover_label.adjustSize()
            self.hover_label.move(QtGui.QCursor.pos() + QtCore.QPoint(16, 18))
            self.hover_label.show()

        def _hover_pick(self, x, y):
            """(organ key, structure name) at display position x, y (VTK pixels), or None."""
            ren = self.pl.renderer
            ends = []
            for z in (0.0, 1.0):                                                # near and far plane
                ren.SetDisplayPoint(x, y, z)
                ren.DisplayToWorld()
                w = ren.GetWorldPoint()
                ends.append(np.array(w[:3]) / w[3])
            solid, faint = [], []
            for k, a in self.actors.items():
                op = a.GetProperty().GetOpacity()
                if a.GetVisibility() and op > 0:
                    (solid if op >= HOVER_MIN_OPACITY else faint).append(k)
            jaw = self.jaw_deg()
            return (self.hover.pick(*ends, solid, *self._phase, jaw=jaw)
                    or self.hover.pick(*ends, faint, *self._phase, jaw=jaw))

        # ------------------------------------------------------------ organ panel
        def _pane_tabs(self, obj, pages):
            """A pane's sub-sections: each page scrolls on its own; a None page is a placeholder for later."""
            tabs = QtWidgets.QTabWidget()
            tabs.setObjectName(obj)
            tabs.setDocumentMode(True)
            for i, (name, page) in enumerate(pages):
                if page is None:
                    page = QtWidgets.QLabel(f"{name}: planned (see ROADMAP.md)")
                    page.setObjectName("Hint")
                    page.setAlignment(QtCore.Qt.AlignCenter)
                    tabs.addTab(page, name)
                    tabs.setTabEnabled(i, False)
                    tabs.setTabToolTip(i, f"{name}: planned")
                    continue
                sc = QtWidgets.QScrollArea()
                sc.setWidget(page)
                sc.setWidgetResizable(True)
                sc.setFrameShape(QtWidgets.QFrame.NoFrame)
                sc.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)   # pages fit the panel's width
                tabs.addTab(sc, name)
            return tabs

        @staticmethod
        def _page():
            """(page widget, its vertical layout) for a pane section: cards stacked from the top."""
            w = QtWidgets.QWidget()
            v = QtWidgets.QVBoxLayout(w)
            v.setContentsMargins(0, 4, 6, 8)
            v.setSpacing(4)
            return w, v

        @staticmethod
        def _card(title, layout=None):
            box = QtWidgets.QGroupBox(title)
            lay = layout or QtWidgets.QFormLayout()
            if isinstance(lay, QtWidgets.QFormLayout):
                lay.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
                lay.setLabelAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
                lay.setHorizontalSpacing(12)
                lay.setVerticalSpacing(8)
            box.setLayout(lay)
            return box, lay

        @staticmethod
        def _hint(text):
            lab = QtWidgets.QLabel(text)
            lab.setObjectName("Hint")
            lab.setWordWrap(True)
            return lab

        def _build_view_bar(self):
            bar = QtWidgets.QWidget()
            bar.setObjectName("ViewBar")
            h = QtWidgets.QHBoxLayout(bar)
            h.setContentsMargins(12, 6, 10, 6)
            h.setSpacing(4)
            self.view_title = QtWidgets.QLabel("Whole body")
            self.view_title.setObjectName("ViewTitle")
            h.addWidget(self.view_title)
            self.mode_chip = QtWidgets.QLabel()
            self.mode_chip.setObjectName("ModeChip")
            h.addSpacing(8)
            h.addWidget(self.mode_chip)
            h.addStretch(1)
            h.addWidget(QtWidgets.QLabel("Camera"))
            for txt in ("front", "back", "left", "right"):
                b = QtWidgets.QToolButton()
                b.setText(txt.capitalize())
                b.setToolTip(f"Look at the current view from the {txt}")
                b.clicked.connect(lambda _=False, t=txt: self.reset_view(t))
                h.addWidget(b)
            sep = QtWidgets.QFrame()
            sep.setFrameShape(QtWidgets.QFrame.VLine)
            sep.setStyleSheet(f"color: {theme.BORDER};")
            h.addSpacing(6)
            h.addWidget(sep)
            h.addSpacing(6)
            self.hover_on = QtWidgets.QToolButton()
            self.hover_on.setText("Labels")
            self.hover_on.setCheckable(True)
            self.hover_on.setToolTip("Name the structure under the mouse")
            self.hover_on.toggled.connect(self._hover_toggled)
            h.addWidget(self.hover_on)
            return bar

        def _show_console(self, on):
            self.log.setVisible(on)
            self.console_btn.setChecked(on)
            self.console_btn.setText(("▾" if on else "▸") + "  Console")

        def _imaging_on(self):
            """The Imaging section is open: the scan box is shown and the pose is the chosen phase, not animated."""
            return self.panes.currentIndex() == 0 and self.anat_tabs.currentWidget() is self.imaging_page

        def _show_imaging(self):
            self.pane_btns.button(0).setChecked(True)
            self.anat_tabs.setCurrentWidget(self.imaging_page)

        def _build_organ_panel(self):
            page, pv_ = self._page()
            box, f = self._card("Region")
            self.region_view = QtWidgets.QComboBox()
            self.region_view.addItems(list(REGION_VIEWS))
            self.region_view.setToolTip("Show one region of the body on its own (the checkboxes follow) and point the "
                                        "camera at it")
            self.region_view.currentTextChanged.connect(self._set_region_view)
            f.addRow("View", self.region_view)
            f.addRow(self._hint("Shows one region on its own and frames the camera on it; the camera buttons above "
                                "the view keep that framing."))
            pv_.addWidget(box)
            box, v = self._card("Systems and organs", QtWidgets.QVBoxLayout())
            self.tree = QtWidgets.QTreeWidget()
            self.tree.setHeaderLabels(["Structure", "Opacity"])
            self.tree.setMinimumHeight(440)
            self.tree.setAlternatingRowColors(True)
            self.tree.setIndentation(14)
            self.sys_items, self.sys_sliders, self.organ_sliders = {}, {}, {}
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
                self.sys_sliders[s] = sl
                for o in organs:
                    c = QtWidgets.QTreeWidgetItem(it, [o["name"]])
                    c.setFlags(c.flags() | QtCore.Qt.ItemIsUserCheckable)
                    c.setCheckState(0, QtCore.Qt.Checked)
                    c.setData(0, QtCore.Qt.UserRole, o["key"])
                    col = QtGui.QColor.fromRgbF(*o["color"])
                    c.setIcon(0, self._swatch(col))
                    osl = QtWidgets.QSlider(QtCore.Qt.Horizontal)      # this structure alone
                    osl.setRange(0, 100)
                    osl.setValue(int(op * 100))
                    osl.setMaximumWidth(110)
                    osl.setObjectName("OrganSlider")
                    osl.setToolTip(f"Opacity of {o['name']}")
                    osl.valueChanged.connect(lambda val, k=o["key"]: self._set_organ_opacity(k, val / 100))
                    self.tree.setItemWidget(c, 1, osl)
                    self.organ_sliders[o["key"]] = osl
                self.sys_items[s] = it
            self.tree.itemChanged.connect(self._item_changed)
            self.tree.setColumnWidth(0, 220)
            v.addWidget(self.tree)
            pv_.addWidget(box, 1)
            return page

        def _region_organs(self, name):
            spec = REGION_VIEWS[name]
            if spec is None:
                return None
            keys = set(spec.get("organs", ()))
            if "z_of" in spec:                                   # every organ (but the skin) centred in that z range
                bb = [self.by_key[k]["build"]["bbox_mm"] for k in spec["z_of"] if k in self.by_key]
                z0, z1 = min(b[0][2] for b in bb) - spec.get("pad", 0), max(b[1][2] for b in bb) + spec.get("pad", 0)
                for o in self.meta["organs"]:
                    lo_, hi_ = o["build"]["bbox_mm"]
                    if o["key"] != "body" and z0 <= (lo_[2] + hi_[2]) / 2 <= z1:
                        keys.add(o["key"])
            return {k for k in keys if k in self.by_key}

        def _set_region_view(self, name):
            self.view_title.setText(name)
            # the scan box follows the region in view (Imaging > Scan region preset; Whole body: chest)
            scan = (REGION_VIEWS[name] or {}).get("scan", "Chest")
            if hasattr(self, "preset") and scan in self.presets:
                if self.preset.currentText() == scan:
                    self._apply_preset(scan)                    # re-centre even if the preset did not change
                else:
                    self.preset.setCurrentText(scan)
            keys = self._region_organs(name)
            self.tree.blockSignals(True)
            for i in range(self.tree.topLevelItemCount()):
                it = self.tree.topLevelItem(i)
                for j in range(it.childCount()):
                    c = it.child(j)
                    k = c.data(0, QtCore.Qt.UserRole)
                    on = keys is None or k in keys
                    c.setCheckState(0, QtCore.Qt.Checked if on else QtCore.Qt.Unchecked)
                    self.actors[k].SetVisibility(on)
                it.setCheckState(0, it.checkState(0))
            self.tree.blockSignals(False)
            if keys is None:
                for sysk, sl in self.sys_sliders.items():        # default opacities (a view may have changed them)
                    sl.setValue(int(self.meta["systems"][sysk]["opacity"] * 100))
                    self._set_opacity(sysk, sl.value() / 100)     # also resets single structures changed by hand
                self._clip_body(None)
                self._frame_box = None
                self.reset_view()
                return
            rv = REGION_VIEWS[name]
            for sysk, val in rv.get("opacity", {}).items():
                self.sys_sliders[sysk].setValue(int(val * 100))
                self._set_opacity(sysk, val)
            frame = [k for k in rv.get("frame", keys) if k != "body"]
            bb = np.array([self.by_key[k]["build"]["bbox_mm"] for k in frame])
            lo_, hi_ = bb[:, 0].min(0), bb[:, 1].max(0)
            pad = rv.get("clip_pad", 15.0)
            self._clip_body((lo_[2] - pad, hi_[2] + pad))
            self._frame_box = (np.asarray(lo_, float), np.asarray(hi_, float))
            self.reset_view()

        def _clip_body(self, z_range):
            """Body surface cut to a z slab of the region (the CPU copy keeps the motion attributes), or whole."""
            if "body" not in self.actors:
                return
            if z_range is None:
                poly = self.polys["body"]
            else:
                key = tuple(round(z, 1) for z in z_range)
                if key not in self._clipped:
                    full = self.polys["body"]
                    poly = full.clip("z", origin=(0, 0, key[0]), invert=False)
                    self._clipped[key] = poly.clip("-z", origin=(0, 0, key[1]), invert=False)
                poly = self._clipped[key]
            self.actors["body"].GetMapper().SetInputData(poly)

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
            """System slider: every structure of the system (their own sliders follow)."""
            for o in self.meta["organs"]:
                if o["system"] == system:
                    self.actors[o["key"]].GetProperty().SetOpacity(val)
                    sl = self.organ_sliders.get(o["key"])
                    if sl is not None:
                        sl.blockSignals(True)
                        sl.setValue(int(round(val * 100)))
                        sl.blockSignals(False)
            self.pl.render()

        def _set_organ_opacity(self, key, val):
            self.actors[key].GetProperty().SetOpacity(val)
            self.pl.render()

        # ------------------------------------------------------------ simulation tab
        def _build_sim_tab(self):
            page, pv_ = self._page()
            box, f = self._card("Playback")
            self.play_btn = QtWidgets.QPushButton("Play")
            self.play_btn.setObjectName("PrimaryPhys")
            self.play_btn.clicked.connect(self._toggle_play)
            f.addRow(self.play_btn)
            self.breath_on = QtWidgets.QCheckBox("Breathing")
            self.breath_on.setChecked(True)
            self.heart_on = QtWidgets.QCheckBox("Heartbeat")
            self.heart_on.setChecked(True)
            row = QtWidgets.QHBoxLayout()
            row.setSpacing(18)
            row.addWidget(self.breath_on)
            row.addWidget(self.heart_on)
            row.addStretch(1)
            f.addRow(row)
            self.speed = QtWidgets.QDoubleSpinBox(); self.speed.setRange(0.1, 4); self.speed.setValue(1.0); self.speed.setSuffix(" x")
            f.addRow("Time scale", self.speed)
            pv_.addWidget(box)
            box, f = self._card("Live", QtWidgets.QVBoxLayout())
            self.phase_label = QtWidgets.QLabel()
            self.phase_label.setObjectName("Readout")
            self.phase_label.setMinimumWidth(10)
            self.phase_label.setWordWrap(True)
            f.addWidget(self.phase_label)
            mb = QtWidgets.QPushButton("Open body monitor")
            mb.setToolTip("Bedside-monitor window in sync with the simulation; exports ECG as DICOM")
            mb.clicked.connect(self._open_monitor)
            f.addWidget(mb)
            pv_.addWidget(box)
            box, f = self._card("Movement")
            self.jaw = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            self.jaw.setRange(0, int(JAW_MAX_DEG * 10))
            self.jaw.setEnabled(self.motion.jaw is not None)
            self.jaw.setToolTip("Open / close the mouth: the mandible with the lower teeth and gums turns about the "
                                "condyles (and glides forward); the skin of the lower face follows. Used by exports too.")
            self.jaw_label = QtWidgets.QLabel("closed")
            self.jaw_label.setMinimumWidth(80)
            self.jaw.valueChanged.connect(self._set_jaw)
            jrow = QtWidgets.QHBoxLayout()
            jrow.addWidget(self.jaw, 1)
            jrow.addWidget(self.jaw_label)
            f.addRow("Jaw opening", jrow)
            f.addRow(self._hint("Hinge about the condyles with a forward glide; exports and hover labels use the same "
                                "pose."))
            pv_.addWidget(box)
            pv_.addStretch(1)
            return page

        def _build_params_tab(self):
            page, pv_ = self._page()
            box, f = self._card("Respiration")
            self.rr = QtWidgets.QDoubleSpinBox(); self.rr.setRange(4, 40); self.rr.setValue(15); self.rr.setSuffix(" /min")
            self.depth = QtWidgets.QSpinBox(); self.depth.setRange(0, 300); self.depth.setValue(100); self.depth.setSuffix(" %")
            f.addRow("Respiratory rate", self.rr)
            f.addRow("Breathing depth", self.depth)
            pv_.addWidget(box)
            box, f = self._card("Cardiovascular")
            self.hr = QtWidgets.QDoubleSpinBox(); self.hr.setRange(30, 200); self.hr.setValue(72); self.hr.setSuffix(" bpm")
            f.addRow("Heart rate", self.hr)
            self.circ_on = QtWidgets.QCheckBox("Circulation model")
            self.circ_on.setChecked(True)
            self.circ_on.setToolTip("Heartbeat and arterial pulse from the 0D circulation (heart, valves, systemic and "
                                    "pulmonary circuits). Off: the old fixed waveforms.")
            f.addRow(self.circ_on)
            self.contract = QtWidgets.QSpinBox(); self.contract.setRange(30, 200); self.contract.setValue(100)
            self.contract.setSuffix(" %")
            self.contract.setToolTip("Ventricular contractility (end-systolic elastance), % of normal")
            self.resist = QtWidgets.QSpinBox(); self.resist.setRange(30, 300); self.resist.setValue(100)
            self.resist.setSuffix(" %")
            self.resist.setToolTip("Systemic vascular resistance, % of normal")
            f.addRow("Contractility", self.contract)
            f.addRow("Vascular resistance", self.resist)
            f.addRow(self._hint("0D model: heart, valves, systemic and pulmonary circuits. It drives the 3D heartbeat, "
                                "the arterial pulse and the monitor."))
            for wdg in (self.hr, self.contract, self.resist):
                wdg.valueChanged.connect(self._circ_params)
            self.circ_on.toggled.connect(lambda on: (self.contract.setEnabled(on), self.resist.setEnabled(on)))
            pv_.addWidget(box)
            pv_.addStretch(1)
            return page

        def jaw_deg(self):
            return self.jaw.value() / 10.0

        def _set_jaw(self, *_):
            deg = self.jaw_deg()
            for u in self.uniforms:
                u.SetUniformf("uJaw", float(np.radians(deg)))
                u.SetUniformf("uJawSlide", float(JAW_SLIDE_MM * deg / JAW_MAX_DEG))
            if self.motion.jaw is None or deg == 0:
                self.jaw_label.setText("closed")
            else:                                       # opening between the incisal edges
                tip = np.array([0.0, self.by_key["teeth_lower"]["build"]["bbox_mm"][0][1],
                                self.by_key["teeth_lower"]["build"]["bbox_mm"][1][2]])
                moved = self.motion.jaw_rotate(tip[None], np.ones(1), deg)[0]
                self.jaw_label.setText(f"{deg:.0f}° · {np.linalg.norm(moved - tip):.0f} mm")
            self.pl.render()

        def _circ_params(self, *_):
            self.circ.set(hr_bpm=self.hr.value(), contractility=self.contract.value() / 100,
                          resistance=self.resist.value() / 100)

        def _open_monitor(self):
            if self.monitor is None:
                from .monitor import BodyMonitor
                self.monitor = BodyMonitor(self, log=self._log)
                self.monitor.weasis_btn.clicked.connect(
                    lambda: self._weasis([self.monitor.last_ecg]) if self.monitor.last_ecg else None)
            self.monitor.show()
            self.monitor.raise_()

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
            self._phase = (float(r), float(c))
            for u in self.uniforms:
                u.SetUniformf("uBreath", float(r))
                u.SetUniformf("uHeart", float(c))
                u.SetUniformf("uPulse", float(a))

        def _tick(self):
            if not self._imaging_on():
                t = self._sim_time()
                r = respiratory_phase(t, self.rr.value()) * self.depth.value() / 100 if self.breath_on.isChecked() else 0
                use_circ = self.circ_on.isChecked() and self.heart_on.isChecked()
                if use_circ:
                    self.circ.advance(t)
                    c, a = self.circ.phases()
                elif self.heart_on.isChecked():
                    c, a = cardiac_phase(t, self.hr.value()), pulse_phase(t, self.hr.value())
                else:
                    c = a = 0
                self._set_phase(r, c, a)
                txt = f"breath {r:.2f}  heart {c:.2f}  pulse {a:.2f}"
                v = self.circ.vitals() if use_circ else None
                if v is not None:
                    txt += (f"\nABP {v['SBP']:.0f}/{v['DBP']:.0f} ({v['MAP']:.0f})  SV {v['SV']:.0f} ml  "
                            f"CO {v['CO']:.1f} L/min")
                self.phase_label.setText(txt)
                self.pl.render()
                if self.monitor is not None:
                    self.monitor.tick(t, {"hr": self.hr.value(), "rr": self.rr.value(),
                                          "depth": self.depth.value() / 100, "heart_on": self.heart_on.isChecked(),
                                          "breath_on": self.breath_on.isChecked(),
                                          "circ": self.circ if use_circ else None})
            self._update_hover()
            self.frames += 1
            now = time.perf_counter()
            if now - self.fps_t > 1.0:
                self.fps_label.setText(f"{self.frames / (now - self.fps_t):.0f} fps")
                self.frames, self.fps_t = 0, now

        # ------------------------------------------------------------ phantom tab
        def _build_phantom_tab(self):
            page, pv_ = self._page()
            box, f = self._card("Scan region")
            self.preset = QtWidgets.QComboBox()
            self.presets = {"Chest": ["lung_left", "lung_right"], "Heart": ["heart"], "Upper abdomen": ["liver", "stomach", "spleen"],
                            "Kidneys": ["kidney_left", "kidney_right"], "Pelvis": ["pelvis", "bladder"], "Head": ["skull"],
                            "Teeth & jaws": ["teeth_upper", "teeth_lower", "maxilla", "mandible"],
                            "Neck": ["thyroid"]}
            self.preset.addItems(["(custom)"] + list(self.presets))
            self.preset.currentTextChanged.connect(self._apply_preset)
            f.addRow("Preset", self.preset)
            self.spin = {}
            grid = QtWidgets.QGridLayout()
            grid.setHorizontalSpacing(6)
            grid.setVerticalSpacing(6)
            for j, ax in enumerate(("X (L)", "Y (P)", "Z (S)")):
                hl = QtWidgets.QLabel(ax)
                hl.setObjectName("Hint")
                grid.addWidget(hl, 0, j + 1, QtCore.Qt.AlignCenter)
            for i, (row_name, labs) in enumerate((("Centre", ("Centre X (L)", "Centre Y (P)", "Centre Z (S)")),
                                                  ("Size", ("Size X", "Size Y", "Size Z")))):
                grid.addWidget(QtWidgets.QLabel(row_name), i + 1, 0)
                for j, lab in enumerate(labs):
                    s_ = QtWidgets.QDoubleSpinBox()
                    s_.setRange(-2000, 2000) if lab.startswith("Centre") else s_.setRange(10, 2000)   # up to head-to-toe
                    s_.setDecimals(0)
                    s_.setSuffix(" mm")
                    s_.setToolTip(lab)
                    s_.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)    # three abreast: room for the digits
                    s_.setMinimumWidth(40)
                    s_.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
                    s_.setAlignment(QtCore.Qt.AlignRight)
                    s_.valueChanged.connect(self._spin_changed)
                    self.spin[lab] = s_
                    grid.addWidget(s_, i + 1, j + 1)
            f.addRow(grid)
            f.addRow(self._hint("Drag the yellow box in the view, or type the numbers (mm, patient LPS)."))
            pv_.addWidget(box)
            box, f = self._card("Phantom")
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
            self.r_phase.setToolTip("Breathing phase: 0 = end-exhale, 1 = end-inhale")
            self.c_phase.setToolTip("Cardiac phase: 0 = diastole, 1 = end-systole")
            f.addRow("Breathing phase", self.r_phase)
            f.addRow("Cardiac phase", self.c_phase)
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
            self.arms_up = QtWidgets.QCheckBox("Arms raised (out of the field)")
            self.arms_up.setChecked(True)
            self.arms_up.setToolTip("Clinical position for chest / abdomen CT. Arms at the sides cross every lateral "
                                    "ray and cause streaks.")
            self.detail = QtWidgets.QCheckBox("Anatomical detail")
            self.detail.setChecked(True)
            self.detail.setToolTip("Fat around the organs, bowel gas and stool, kidney cortex / medulla / sinus, "
                                   "trabecular bone (livmach.detail)")
            f.addRow(self.arms_up)
            f.addRow(self.detail)
            pv_.addWidget(box)
            box, f = self._card("CT scan")
            self.name = QtWidgets.QLineEdit("chest")
            f.addRow("Export name", self.name)
            self.scan_mode = QtWidgets.QComboBox()
            self.scan_mode.addItems(["Export only", "Export + quick CT scan (middle 32 mm only)", "Export + full CT scan"])
            self.scan_mode.setCurrentIndex(2)          # full: the whole box (fast backend: ~15-40 s)
            self.scan_mode.setToolTip("Simulated CT of the exported phantom (polychromatic X-ray physics, noise, "
                                      "FBP reconstruction) written as a DICOM series next to the ground truth")
            f.addRow("Scan", self.scan_mode)
            from .ctscan import backends
            self.scan_backend = QtWidgets.QComboBox()
            self.scan_backend.addItem("Fast (GPU / CPU, seconds)", "fast")
            self.scan_backend.addItem("XCIST (CPU, minutes to hours)", "xcist")
            if "xcist" not in backends():
                it = self.scan_backend.model().item(1)
                it.setEnabled(False)
                it.setToolTip("Install gecatsim (ctsim/requirements-xcist.txt) to enable")
            f.addRow("Scanner", self.scan_backend)
            self.scan_info = self._hint("")
            f.addRow(self.scan_info)
            b = QtWidgets.QPushButton("Export phantom")
            b.setObjectName("Primary")
            b.clicked.connect(self._export)
            self.export_btn = b
            f.addRow(b)
            pv_.addWidget(box)
            box, f = self._card("Results", QtWidgets.QVBoxLayout())
            erow = QtWidgets.QHBoxLayout()
            self.exports = QtWidgets.QComboBox()
            self.exports.setToolTip("Exports on disk (output/ctsim, output/ecg); Open in Slicer / Weasis use this one")
            self.exports.currentIndexChanged.connect(self._export_selected)
            erow.addWidget(self.exports, 1)
            for txt, fn, tip in (("⟳", self._refresh_exports, "Rescan the output folder"),
                                 ("…", self._browse_export, "Browse for an export folder anywhere")):
                bb = QtWidgets.QToolButton()
                bb.setText(txt)
                bb.setToolTip(tip)
                bb.clicked.connect(fn)
                erow.addWidget(bb)
            f.addLayout(erow)
            f.addWidget(self._hint("Saved exports. Open in Slicer / Weasis uses the selected one; X-ray previews the "
                                   "scan box."))
            row = QtWidgets.QGridLayout()
            for i, (txt, fn) in enumerate((("X-ray AP", lambda: self._xray("AP")), ("X-ray LAT", lambda: self._xray("LAT")),
                                           ("Open in Slicer", self._open_slicer), ("Open in Weasis", self._open_weasis))):
                bb = QtWidgets.QPushButton(txt)
                bb.clicked.connect(fn)
                row.addWidget(bb, i // 2, i % 2)
            f.addLayout(row)
            pv_.addWidget(box)
            pv_.addStretch(1)
            self._set_box(*self._region_box(self.presets["Chest"]))
            self._refresh_exports()
            return page

        # ------------------------------------------------------------ saved exports
        def _refresh_exports(self, select=None):
            items = []
            for kind in ("ctsim", "ecg"):
                base = os.path.join(ROOT, "output", kind)
                if not os.path.isdir(base):
                    continue
                for d in os.listdir(base):
                    p = os.path.join(base, d)
                    if os.path.isdir(os.path.join(p, "views")) or os.path.isdir(os.path.join(p, "scans")) \
                            or os.path.isfile(os.path.join(p, "ECG.dcm")):
                        items.append((os.path.getmtime(p), kind, d, p))
            items.sort(reverse=True)
            select = select or self.last_out
            self.exports.blockSignals(True)
            self.exports.clear()
            for mt, kind, d, p in items:
                n_scans = len(self._scan_dicom_dirs(p))
                tag = "ECG" if kind == "ecg" else (f"phantom + {n_scans} scan(s)" if n_scans else "phantom")
                when = time.strftime("%d %b %H:%M", time.localtime(mt))
                self.exports.addItem(f"{d}   [{tag}, {when}]", p)
            if select and os.path.isdir(select) and self.exports.findData(select) < 0:
                self.exports.addItem(os.path.basename(select) + "   [browsed]", select)
            i = self.exports.findData(select) if select else 0
            self.exports.setCurrentIndex(max(i, 0))
            self.exports.blockSignals(False)
            self._export_selected()

        def _export_selected(self, *_):
            p = self.exports.currentData()
            if p:
                self.last_out = p
                cfg = os.path.join(p, "ctsim_config.json")
                self.last_cfg = cfg if os.path.isfile(cfg) else None
                box = self._export_box(self.last_cfg) if self.last_cfg else None
                if box:                                  # show where the selected export was taken
                    self._set_box(*box)
                    self.preset.blockSignals(True)
                    self.preset.setCurrentIndex(0)
                    self.preset.blockSignals(False)
                    self.name.setText(os.path.basename(p))
                    self.pl.render()

        @staticmethod
        def _export_box(cfg_path):
            """(centre, size) of an export's region box: as recorded, or (older exports) the phantom's
            in-plane extent and the scan length."""
            try:
                cfg = json.load(open(cfg_path))
                prov = json.load(open(cfg["baseline"]["json"]))["ctsim_provenance"]
                if "region_box_mm" in prov:
                    r = prov["region_box_mm"]
                    return r["center"], r["size"]
                g = json.load(open(cfg["baseline"]["json"]))["ctsim_grid"]
                (nz, ny, nx), (dz, dy, dx) = g["shape_zyx"], g["spacing_zyx_mm"]
                z0, z1 = cfg["scan"]["z_range_mm"]
                return prov["region_center_lps_mm"], (nx * dx, ny * dy, z1 - z0)
            except (OSError, KeyError, ValueError, TypeError):
                return None

        def _browse_export(self):
            d = QtWidgets.QFileDialog.getExistingDirectory(self, "Export folder (with views/, scans/ or ECG.dcm)",
                                                           os.path.join(ROOT, "output"))
            if d:
                self._refresh_exports(select=d)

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
            n_seg = max(1, int(np.ceil(sz / 32 - 1e-6)))            # export rounds up: the box is all scanned
            fov = float(np.clip(max(self.spin["Size X"].value(), self.spin["Size Y"].value()), 200, 500))
            self.scan_info.setText(f"Scan: {n_seg * 32} mm ({n_seg * 32} x 1 mm slices; quick: 32), recon FOV "
                                   f"{fov:.0f} mm, 120 kVp, 200 mAs, 984 views (thorax protocol). The phantom keeps "
                                   f"the whole body cross-section in-plane.")

        def _phantom_phase(self, *_):
            if self._imaging_on():
                r, c = self.r_phase.value() / 100, self.c_phase.value() / 100
                self._set_phase(r, c, c)
                self.pl.render()

        def _mode_changed(self, *_):
            if not hasattr(self, "imaging_page"):            # still building the panes
                return
            img = self._imaging_on()
            if img:
                self.box_widget.On()
                self._phantom_phase()
            else:
                self.box_widget.Off()
            col, txt = (theme.ANATOMY, "Imaging · scan box") if img else (theme.PHYSIOLOGY, "Live simulation")
            self.mode_chip.setText(txt)
            self.mode_chip.setStyleSheet(f"color: {col}; border: 1px solid {col};")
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
                      region_size_mm=(b[1] - b[0], b[3] - b[2], b[5] - b[4]),
                      model=self.model, motion=self.motion,
                      phases=(self.r_phase.value() / 100, self.c_phase.value() / 100), jaw_deg=self.jaw_deg(),
                      contrast=self.contrast.currentData(), contrast_dose=self.dose.value() / 100,
                      arms="up" if self.arms_up.isChecked() else "down", detail=self.detail.isChecked())
            self.export_btn.setEnabled(False)
            self._show_console(True)
            self.worker = ExportWorker(kw)
            self.worker.line.connect(self._log)
            self.worker.done.connect(self._exported)
            self.worker.start()

        def _exported(self, cfg):
            self.export_btn.setEnabled(True)
            if not cfg:
                return
            self.last_cfg, self.last_out = cfg, os.path.dirname(cfg)
            self._refresh_exports(select=self.last_out)
            mode = self.scan_mode.currentIndex()
            if mode == 0:
                return
            # separate process: the GUI stays responsive and the scan's GPU memory is gone when it ends
            py = sys.executable
            args = ["-u", "-m", "livmach", "scan", cfg, "--backend", self.scan_backend.currentData()]
            if mode == 1:
                args.append("--quick")
            self.proc = QtCore.QProcess(self)
            self.proc.setWorkingDirectory(ROOT)
            self.proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
            self.proc.readyReadStandardOutput.connect(
                lambda: self._log(bytes(self.proc.readAllStandardOutput()).decode(errors="replace")))
            self.proc.finished.connect(lambda code, _s: (self._log(f"[scan] finished with exit code {code}"),
                                                         self._refresh_exports()))
            self._log(f"[scan] {py} {' '.join(args)}")
            self.proc.start(py, args)

        def _scan_dicom_dirs(self, folder=None):
            folder = folder or self.last_out
            if not folder:
                return []
            out = []
            for root, dirs, _ in os.walk(os.path.join(folder, "scans")):
                if os.path.basename(root) == "DICOM":
                    out.append(root)
            return sorted(out)

        def _open_slicer(self):
            if not self.last_out:
                self._log("Export a phantom first, or pick a saved export.")
                return
            if not os.path.isdir(os.path.join(self.last_out, "views")):
                self._log(f"[slicer] {self.last_out} has no phantom views (ECG? open it in Weasis)")
                return
            from .imaging_io import write_slicer_loader
            # Slicer cannot parse multi-line --python-code: hand it a script file instead
            script = write_slicer_loader(self.last_out, self._scan_dicom_dirs())
            QtCore.QProcess.startDetached(SLICER, ["--python-script", script])
            self._log(f"[slicer] {SLICER} --python-script {script}")

        def _open_weasis(self):
            if not self.last_out:
                self._log("Export a phantom first, or pick a saved export.")
                return
            if os.path.isfile(os.path.join(self.last_out, "ECG.dcm")):
                return self._weasis([self.last_out])
            gt = os.path.join(self.last_out, "views", "DICOM_groundtruth")
            self._weasis(([gt] if os.path.isdir(gt) else []) + self._scan_dicom_dirs())

        def _weasis(self, dirs):
            if not dirs:
                self._log("[weasis] nothing to open")
                return
            arg = "$dicom:get " + " ".join(f'-l "{d}"' for d in dirs)
            QtCore.QProcess.startDetached(WEASIS, [arg])
            self._log(f"[weasis] opening {', '.join(dirs)}")

        def _xray(self, view):
            """X-ray preview of the scan box in the current pose (breathing / cardiac phase, jaw)."""
            r, c = self.r_phase.value() / 100, self.c_phase.value() / 100
            jaw = self.jaw_deg()
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            try:
                meshes = None
                if r or c or jaw:
                    meshes = self.motion.deform(self.model.ct, [o["key"] for o in self.meta["organs"]], r, c,
                                                jaw_deg=jaw)
                box = self._bounds()
                img = xray_image(view, box=box, model=self.model, meshes=meshes)
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
            h, w = img.shape
            q = QtGui.QImage(np.ascontiguousarray(img).data, w, h, w, QtGui.QImage.Format_Grayscale8).copy()
            dlg = QtWidgets.QDialog(self)
            mm = (box[1] - box[0]) if view == "AP" else (box[3] - box[2])
            dlg.setWindowTitle(f"X-ray preview ({view}, {mm:.0f} x {box[5] - box[4]:.0f} mm, "
                               f"{'jaw %.0f°, ' % jaw if jaw else ''}breath {r:.2f}, heart {c:.2f})")
            lab = QtWidgets.QLabel()
            lab.setAlignment(QtCore.Qt.AlignCenter)
            scale = min(900 / max(h, 1), 1400 / max(w, 1))      # fit on screen, keep the aspect ratio
            lab.setPixmap(QtGui.QPixmap.fromImage(q).scaled(int(w * scale), int(h * scale), QtCore.Qt.KeepAspectRatio,
                                                             QtCore.Qt.SmoothTransformation))
            lab.setStyleSheet("background: black;")
            QtWidgets.QVBoxLayout(dlg).addWidget(lab)
            dlg.show()

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    theme.apply(app)
    win = Window()
    win.resize(1600, 1000)
    win.show()
    if on_start:
        QtCore.QTimer.singleShot(1500, lambda: on_start(win, app))
    if smoke_dir:
        os.makedirs(smoke_dir, exist_ok=True)

        def shot(name):
            win.grab().save(os.path.join(smoke_dir, name + ".png"))
            win._log(f"[smoke] {name}: {win.fps_label.text()}")

        steps = [(1500, lambda: (win._set_phase(0, 0, 0), win.pl.render())),
                 (1800, lambda: shot("rest")), (1900, win._toggle_play), (2000, win._open_monitor),
                 (2500, lambda: shot("simulation")),
                 (8500, lambda: win.monitor.grab().save(os.path.join(smoke_dir, "monitor.png"))),
                 (8600, win._show_imaging),
                 (8700, lambda: win.r_phase.setValue(100)), (10000, lambda: shot("phantom")),
                 (10100, lambda: print(win.log.toPlainText())), (10200, app.quit)]
        for ms, fn in steps:
            QtCore.QTimer.singleShot(ms, fn)
    app.exec()
