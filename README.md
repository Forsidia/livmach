# LivMach

**A living digital twin of the human body: simulated, scannable, open.**

[![Code licence: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Anatomy: CC BY-SA 4.0](https://img.shields.io/badge/anatomy-CC%20BY--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-sa/4.0/)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB.svg)
![GPU: CUDA optional](https://img.shields.io/badge/GPU-CUDA%20optional-76B900.svg)

LivMach builds a simplified but anatomically faithful model of an adult human body, with major organs,
the main circulation, the skeleton and the body envelope. It brings that body to life with breathing, a
heartbeat and an ECG, turns any region of it into a **phantom**, and scans that phantom with a built-in
**CT simulator** (seconds on a GPU) or with XCIST.

![LivMach: the body breathes and beats in 3D while the body monitor shows ECG, pleth and respiration in sync](docs/images/livmach_demo.gif)

> ⚠️ Synthetic anatomy for simulation and research. Not for diagnostic use. Every exported file is
> marked `SYNTHETIC`.

## Back after ten years

LivMach started in 2016 as [kernelshreyak/livmach](https://github.com/kernelshreyak/livmach), a C++
framework for simulating organisms from the bottom up: cells driven by a digital DNA, tissues responding
to stimuli, first organ systems such as the brain and the lungs, and a small breathing simulation.

This is LivMach brought back to life with a different and more ambitious goal: to simulate the human
body at the **macroscopic** scale, as a digital twin you can watch breathe and beat, and as a source of
**realistic computational phantoms** for imaging research. The old project grew a body out of cells.
The new one starts from a whole body and works inward.

## What it does

| | |
|---|---|
| **Digital twin** | 50 structures from the open [Z-Anatomy](https://github.com/LluisV/Z-Anatomy) atlas, each a watertight solid with a tissue material (density and ICRU 46 elemental composition) |
| **Simulation mode** | real-time 3D viewer with breathing (diaphragm, chest wall, abdominal organs) and heartbeat (cardiac contraction, arterial pulse), animated on the GPU |
| **Phantom mode** | drag a box over any region, choose voxel size, breathing and cardiac phase and **iodinated contrast** (arterial / portal venous), and export |
| **Phantom export** | XCIST voxel phantom (usable with [XCIST](https://github.com/xcist/main) directly), ground-truth CT volume and organ segmentation for **3D Slicer**, DICOM for **Weasis** or any DICOM viewer |
| **CT simulation** | bundled [`ctsim/`](ctsim/README.md): polychromatic X-ray physics, bowtie, detector, quantum and electronic noise, beam-hardening correction, FBP; a 288-slice chest in **8 s on the GPU**, 90 s on the CPU; XCIST as an optional, slower backend |
| **Circulation** | 0D model of the heart (four chambers, valves) and the systemic and pulmonary circuits: 118/73 mmHg, 5.1 L/min at rest; it drives the 3D heartbeat, the arterial pulse and the monitor; heart rate, contractility and vascular resistance are adjustable |
| **Body monitor** | bedside-monitor window: ECG (lead II), arterial pressure, SpO2 pleth, respiration, HR / ABP / SpO2 / RR, in sync with the 3D heart and lungs; **12-lead ECG export as DICOM** for any duration |
| **Face, teeth and gums** | head built at 0.6 mm with eyelid and lip openings, so the eyes and teeth show through the skin; 28 teeth (FDI-labelled), separate maxilla and mandible, and **procedural gingiva** (margin, papillae, sulcus, attached gingiva, mucogingival junction; [docs/gingiva.md](docs/gingiva.md)); a **jaw-opening** control turns the mandible, lower teeth, gums and lower face about the condyles, in the viewer and in exports |
| **X-ray preview** | AP / lateral radiograph of the scan box in the current pose (breathing, heartbeat, jaw), rasterised at up to 0.5 mm with radiography-style display processing; a few seconds |
| **Fast** | the full model rebuilds from the source atlas in ~1 min; a 1 mm chest phantom (385 M sub-voxels) exports in ~20 s on an NVIDIA GPU, ~23 s on the CPU alone |

<p>
<img src="docs/images/xray_preview.png" height="360" alt="X-ray preview: chest AP and head lateral with the jaw open">
<img src="docs/images/contrast_arterial.png" height="180" alt="Arterial-phase ground truth">
</p>

![Simulated contrast CT of the chest (top) against ground truth (bottom)](docs/images/ct_scan_fast.png)

![Face view with the lips parted; the jaw opened; the Head & teeth view](docs/images/face_teeth_jaw.png)

*Face view with the lips parted; the same face with the jaw opened; the Head & teeth view (skull, jaws, teeth,
procedural gingiva, eyes).*

## Quick start (Ubuntu, Python 3.12)

```bash
git clone git@github.com:Forsidia/livmach.git && cd livmach
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python cupy-cuda12x      # optional: NVIDIA GPU acceleration

.venv/bin/python -m livmach all     # download Z-Anatomy (SHA-256 checked), extract with Blender, build: ~1 min
.venv/bin/python -m livmach view    # the viewer
```

You also need [Blender](https://www.blender.org/) for the one-time extraction (expected at `~/blender/blender`,
or set `LIVMACH_BLENDER`). [3D Slicer](https://www.slicer.org/) (`~/Slicer/Slicer`, `LIVMACH_SLICER`) and
[Weasis](https://weasis.org/) (`/opt/weasis/bin/Weasis`, `LIVMACH_WEASIS`) are optional and are only used to open
exports.

### Command line

```bash
python -m livmach info                         # organs, tissues, volumes, triangle counts
python -m livmach circulation --hr 72          # 0D circulation model: Wiggers diagram, CSV, haemodynamics
python -m livmach xray --view AP               # X-ray preview PNG
python -m livmach export-ctsim --name chest --around lung_left,lung_right
python -m livmach export-ctsim --name heart_cta --around heart --contrast arterial
python -m livmach export-ctsim --name head --center 0 0 1650 --z-size 128 --voxel 0.5
python -m livmach scan output/ctsim/heart_cta/ctsim_config.json            # simulated CT (fast backend)
python -m livmach scan output/ctsim/heart_cta/ctsim_config.json --quick    # 32 mm only
python -m livmach scan output/ctsim/heart_cta/ctsim_config.json --backend xcist   # XCIST (optional, slow)
```

Each export goes to `output/ctsim/<name>/`:

| path | content |
|---|---|
| `phantom/` | XCIST voxel phantom: one partial-volume map + material file per tissue |
| `views/<name>_groundtruth_HU.nrrd` | ground-truth CT numbers (3D Slicer) |
| `views/<name>_organs.seg.nrrd` | named, coloured organ segmentation (3D Slicer) |
| `views/DICOM_groundtruth/` | ground truth as a CT DICOM series (Weasis, any viewer) |
| `views/open_in_slicer.py` | `Slicer --python-script …` loads it all: translucent skin, organs in 3D, slice planes |
| `ctsim_config.json` | scan configuration (scanner, protocol, recon, backend) for `livmach scan` |
| `scans/<case>/DICOM/` | simulated CT series, with `preview.png`, `metadata.json`, `validation_report.json` |

ECG exports go to `output/ecg/<…>/ECG.dcm`: 12-Lead ECG Waveform Storage up to 16 s, General ECG
Waveform Storage for longer recordings (int16, 2.5 µV/LSB, 250–1000 Hz). Weasis shows them with its ECG viewer.

## The viewer

The side panel is split into **Anatomy** (structure) and **Physiology** (function). Anatomy holds the structures
and imaging (histology will join it); Physiology holds the live simulation and its parameters (pathology will join
it). Above the 3D view: the current view, the mode, the camera presets and hover labels.

![LivMach viewer, Anatomy pane: Imaging with the scan box over the chest](docs/images/viewer_anatomy.png)

![LivMach viewer, Physiology pane: live simulation in the Thorax view](docs/images/viewer_physiology.png)

### Anatomy

* **Structures:** show or hide anything, set opacity per system or per structure, click a structure to see its name,
  tissue, density, CT number and volume.
* **Region views:** *Whole body*, *Face*, *Head & teeth*, *Thorax* or *Abdomen* shows just that region and frames it;
  the checkboxes follow, so any structure can be added back. The camera buttons (*Front / Back / Left / Right*)
  keep the region's framing.
* **Face:** the head is built at 0.6 mm, with eyelid and lip openings, so the eyes and teeth show through the
  skin.
* **Labels on hover** (toolbar toggle, off by default): names the individual Z-Anatomy structure under the mouse,
  e.g. *Femur (right)*, on the moving body too (breathing, heartbeat, opened jaw). One CPU ray cast per mouse
  move, no label objects in the scene and no extra rendering.
* **Imaging:** the yellow box is the scan region (drag it, type centre and size, or pick a preset). Phantom settings
  are voxel size, supersampling, breathing and cardiac phase, and contrast phase and dose.
  * **CT scan:** *Export only*, *Export + quick CT scan* (32 mm) or *Export + full CT scan*, with
    the fast scanner (default) or XCIST (if installed). The scan runs in a background process and its log
    streams into the console.
  * **Results:** every export in `output/` (phantoms with their scans, and ECGs), newest first, or
    *Browse…* for any folder. *Open in Slicer* / *Open in Weasis* open the selected one, including the
    simulated scans and ECGs; *X-ray AP / LAT* preview the scan box.

### Physiology

* **Simulation:** play or pause, breathing and heartbeat on / off, time scale, and a live readout of the phases,
  ABP, stroke volume and cardiac output. Motion is applied in a vertex shader, so the GPU moves the vertices
  and each frame only updates three numbers per organ.
* **Movement:** the *Jaw opening* slider turns the mandible, lower teeth, gums and lower face about the
  condyles (with a forward glide); exports and hover labels use the same pose.
* **Parameters:** respiratory rate and breathing depth; heart rate and the *Circulation model* (on by default)
  with contractility and vascular resistance. The heart contracts with the model's left-ventricular volume and
  the arteries widen with its aortic pressure, so a weaker heart visibly moves less.
* **Body monitor** (*Open body monitor* in Simulation, its own window): ECG lead II, arterial pressure
  (ABP), pleth, respiration and HR / ABP / SpO2 / RR, driven by the same clock as the 3D motion: the R waves are
  the circulation model's beats and come just before each contraction. *Export ECG DICOM* writes 12-lead or lead II, any duration from 1 s to 10 min.
  The ECG is a heart-vector model projected on the 12 leads, so the leads are mutually consistent.

### Body monitor and ECG

The body monitor shows the twin's vital signs live, like a bedside monitor, and follows the 3D model:
change the heart rate or breathing in the Physiology pane and the traces and numbers follow.

![LivMach body monitor: ECG lead II, pleth and respiration with HR, SpO2 and RR](docs/images/body_monitor.png)

*Export ECG DICOM* records the current rhythm as a standard DICOM ECG waveform. Here is a 10 s 12-lead
export opened in Weasis's ECG viewer (*Saved exports → Open in Weasis*):

![12-lead ECG exported from LivMach, opened in Weasis](docs/images/weasis_ecg.png)

### Ground truth or simulated scan?

The export is the **ground truth**: every tissue has its exact nominal CT number and edges are perfectly
sharp. A scan simulation (`livmach scan`, or the viewer's scan option) shows what a scanner would
*measure*: noise, blur, residual beam hardening, partial volume and reconstruction artifacts. Use the ground truth to see the anatomy. Use a
simulated scan when images must behave like real acquisitions.

### Why the heart is invisible without contrast

Blood, heart muscle, skeletal muscle and liver all sit at about 40–60 HU, so non-contrast CT cannot
separate them, in reality as in LivMach. Choose a **contrast phase**: iodine is added to the blood (and to
enhancing organs), and the heart and vessels light up as in a contrast-enhanced scan. In the arterial
phase the aorta is about 360 HU, the heart about 280 HU and the venae cavae about 110 HU.

## How it is built

```
Z-Anatomy FBX ──Blender──► organ meshes ──► watertight solids ──► LivMach model (meshes + tissues)
                                                                     │
                          viewer (GPU motion) ◄──────────────────────┤
                                                                     ▼
                       region + phase + contrast ──► exact voxelisation ──► XCIST phantom, NRRD, DICOM
                                                                     │
                                         ctsim (fast GPU/CPU or XCIST) ──► simulated CT DICOM
```

| module | role |
|---|---|
| `livmach/catalog.py` | which Z-Anatomy objects form each organ, its tissue, colour and build parameters |
| `livmach/tissues.py`, `livmach/contrast.py` | 19 ICRU 46 tissues, iodine-enhanced variants, contrast phases |
| `livmach/build.py`, `livmach/geometry.py` | cap holes, fill solids, marching cubes, decimation |
| `livmach/motion.py` | breathing and heartbeat displacement fields and waveforms |
| `livmach/raster.py`, `livmach/voxel.py` | winding-number rasterisation (CUDA / Numba / NumPy, identical results), tissue layers |
| `livmach/export_ctsim.py`, `livmach/xcist_io.py`, `livmach/imaging_io.py` | phantom, NRRD, segmentation and DICOM writers |
| `livmach/circulation.py` | 0D circulation: elastance ventricles and atria, systemic and pulmonary Windkessels, valves; `CirculationDriver` runs it on the viewer clock |
| `livmach/ecg.py`, `livmach/monitor.py` | heart-vector ECG model, DICOM ECG writer, body monitor window |
| `livmach/ctscan.py` | runs the bundled ctsim on an export |
| `livmach/labels.py` | hover labels: structure name per viewer triangle, ray picking on the moving body |
| `livmach/viewer.py` | the Qt / VTK viewer |
| `tools/make_readme_gif.py` | records the README animation from the live viewer (clock stepped per frame) |
| `ctsim/` | CT simulator (own [README](ctsim/README.md)): `fastct.py` fast backend, `xcist_sim.py` XCIST backend, HU calibration, DICOM, validation; also ctsim's dental and ICRP 145 phantoms |

**Frame:** millimetres, DICOM LPS (+x patient Left, +y Posterior, +z Superior), z = 0 at the soles.
Body tissue outside the organs is muscle, with a 10 mm subcutaneous fat layer and 2 mm skin. Bones are a
cortical shell over spongiosa. Tests: `.venv/bin/python -m pytest tests/`.

## Limitations

* Z-Anatomy has no ileum, caecum or rectum mesh. The stomach and bowel are solid tissue, with no gas.
* The body stands in the anatomical position (arms down), so for chest CT the arms reach the edge of a
  typical scan field.
* The fast CT model is 2D per slice (rebinned parallel beam): no cone-beam artifacts, no scatter, a
  simpler noise model than XCIST. Bone reads about 50 HU low after water beam-hardening correction, as on
  a real scanner without bone correction.
* The ECG is a normal sinus rhythm at a fixed rate. No arrhythmias yet, and no heart-rate variability.
* Circulation: no baroreflex yet, so blood pressure rises with heart rate; breathing does not yet affect it
  (roadmap C4–C8). SpO2 is still a fixed 98 % (C7). The ECG DICOM export uses the fixed-rate model.
* Uniform fat layer, no CSF around the brain, no marrow cavity in the long bones.
* Motion is a smooth global model, not a biomechanical simulation. Picking and the X-ray preview use the
  rest pose without contrast.

Progress and open issues: [devlog/](devlog/README.md). What comes next: [ROADMAP.md](ROADMAP.md).

## Attribution and licence

**Code:** [MIT](LICENSE). This covers everything in `livmach/`, `ctsim/`, `tests/` and `tools/`.

**Physics tables:** `ctsim/ctsim/data/` is derived from [XCIST](https://github.com/xcist/main), under
BSD 3-Clause ([notice](ctsim/ctsim/data/LICENSE-XCIST)).

**Anatomy:** the anatomy is derived from **Z-Anatomy – The open source atlas of anatomy – CC-BY-SA 4.0**, itself based on
**BodyParts3D – The Database Center for Life Science – CC-BY-SA 2.1 Japan**. The built model, every export
and the images in `docs/images/` are derivative works under **CC-BY-SA 4.0** and must keep this attribution.
The source files and the built model are not stored here: `python -m livmach all` regenerates them.
