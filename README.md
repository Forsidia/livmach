# livmach-body: a simplified, scannable digital twin of the human body

`livmach-body` builds a lightweight model of an adult human body from the open
[Z-Anatomy](https://github.com/LluisV/Z-Anatomy) atlas. It contains the major organs, the main
circulation, the skeleton and the body envelope, each one a **watertight solid with a tissue
material** (density and ICRU 46 composition). The model can be:

* **viewed in real time** in the built-in viewer, with **breathing and heartbeat** (simulation mode);
* **voxelised for any region** you pick in the viewer (phantom mode) and exported as an XCIST phantom
  plus a config for [ctsim](https://github.com/Forsidia/ctsim), which simulates X-ray CT acquisitions;
* opened as ground truth in **3D Slicer** (NRRD + named segmentation) or **Weasis** (DICOM).

> ⚠️ Synthetic anatomy for simulation and research. Not for diagnostic use. Exports are labelled
> `SYNTHETIC` in every file.

## Install (Ubuntu, Python 3.12)

```bash
cd ~/programming/livmach-body
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python cupy-cuda12x      # optional: NVIDIA GPU acceleration of exports
```

Blender (headless, used once to read the FBX files) is expected at `~/blender/blender`
(override: `LIVMACH_BLENDER`). ctsim is expected at `~/programming/ctsim` (`CTSIM_ROOT`), 3D Slicer at
`~/Slicer/Slicer` (`LIVMACH_SLICER`) and Weasis at `/opt/weasis/bin/Weasis` (`LIVMACH_WEASIS`).

## Use

```bash
.venv/bin/python -m livmach all          # download Z-Anatomy (SHA-256 checked) + extract + build: ~1 min
.venv/bin/python -m livmach view         # the viewer
.venv/bin/python -m livmach info         # organs, tissues, volumes, triangle counts
.venv/bin/python -m livmach xray --view AP
.venv/bin/python -m livmach export-ctsim --name chest --around lung_left,lung_right
.venv/bin/python -m livmach export-ctsim --name head --center 0 0 1650 --z-size 128 --voxel 0.5
```

### Viewer

* **Systems and organs**: show/hide any structure, opacity per system, click a structure to identify it
  (name, tissue, density, nominal HU, volume). Front/back/left/right views.
* **Simulation** tab: breathing and heartbeat with respiratory rate, heart rate, breathing depth and
  time scale. Motion runs in a vertex shader (see *Motion*), so the CPU does no per-frame vertex work.
* **Phantom** tab: a yellow box selects the scan region (drag it or type centre/size; presets for chest,
  heart, upper abdomen, kidneys, pelvis, head, neck). Scan settings: voxel size, supersampling, and the
  breathing and cardiac phases to freeze. *Export phantom* writes the ctsim phantom + config and the
  Slicer/Weasis ground truth. Optionally it also runs a ctsim quick or full scan. *X-ray AP/LAT* shows a
  quick radiograph of the box. *Open in Slicer / Weasis* loads the export (and any ctsim scan).

### Do I need the ctsim scan?

No, not to look at anatomy. The exported ground truth is the phantom itself: every tissue has its
nominal CT number and edges are perfectly sharp. ctsim simulates what a CT scanner would *measure* from
that body (X-ray spectrum, noise, detector and focal-spot blur, beam hardening, partial volume,
reconstruction artifacts). Use it when images must look like real acquisitions, for example to train or
test algorithms. It is CPU-heavy: a quick one-segment chest scan takes about 6 min on 16 cores.

## How it works

| Step | Code | What happens |
|---|---|---|
| fetch | `livmach/fetch.py` | Z-Anatomy FBX system models from GitHub, SHA-256 verified |
| extract | `livmach/extract.py`, `tools/blender_extract.py` | Blender (headless) selects each organ's objects (`livmach/catalog.py`) and writes their triangles in mm |
| build | `livmach/build.py`, `livmach/geometry.py` | caps open vessel ends and holes; fills each object (or the union of a multi-part organ) as a voxel solid; marching cubes gives a smooth, closed, outward-oriented surface; quadric decimation gives a CT mesh (must stay watertight) and a lighter view mesh |
| atlas | `livmach/voxel.py` | whole-body 2 mm tissue/organ label volume, used for the X-ray preview |
| export | `livmach/export_ctsim.py`, `livmach/raster.py` | exact winding-number rasterisation of the CT meshes on any grid; partial-volume fractions; XCIST material maps written by ctsim's own `VoxelPhantom` |

**Frame**: millimetres, DICOM LPS (+x patient Left, +y Posterior, +z Superior), z = 0 at the soles.

**Model** (`model/`, about 65 MB): `body_model.json` (organs, tissues, provenance), `meshes_ct.npz`
(5.8 M triangles), `meshes_view.npz` (0.96 M triangles), `atlas_2mm.npz`.

**Structures (40)**: body envelope; skull, spine, ribs and sternum, costal cartilage, shoulder girdle,
arm, pelvis and leg bones; brain, spinal cord; both lungs, trachea and bronchi; heart, coronary arteries,
aorta, pulmonary arteries and veins, neck, arm, visceral, renal and leg arteries and veins, venae cavae,
portal system; liver, gallbladder, oesophagus, stomach, small and large intestine, pancreas, spleen;
kidneys, ureters, bladder, adrenals, thyroid. `python -m livmach info` lists volumes.

**Tissues**: 19 materials (`livmach/tissues.py`). Inside the body envelope, tissue not covered by an
organ is muscle, with a 10 mm subcutaneous fat layer and 2 mm skin. Bones get a cortical shell
(1–3 mm, by bone) over spongiosa.

**Motion** (`livmach/motion.py`): breathing and heartbeat are displacement fields evaluated on the rest
pose. The diaphragm descends 15 mm: lungs stretch, abdominal organs are pushed down, fading to zero at
the pelvis. The chest wall moves 6 mm forward and 3 mm out, the ribs rise and the belly moves forward.
The heart contracts 10 % toward its centre and arteries widen with the pulse. The viewer feeds the fields
to the GPU as vertex attributes. The export applies the same fields to the CT meshes for the chosen
phase, so a frozen phase scans exactly as it is shown.

**Speed** (16-core CPU, RTX 3060), chest export at 1 mm (0.5 mm sub-voxels, 385 M samples):

| backend (`LIVMACH_BACKEND`) | rasterise | whole export |
|---|---|---|
| `cuda` (CuPy kernel) | 11 s | 19 s |
| `numba` (parallel CPU) | 14 s | 23 s |
| `numpy` (reference) | 77 s | 132 s |

All three give identical voxels. The distance transforms (fat layer, bone shells) always use the
multithreaded CPU `edt` package: CuPy's GPU version pads to a cube of the largest side, which costs
~10 GB for a 1000 × 600 slab. GPU memory is released after every call. The viewer renders ~1 M
triangles at the display refresh rate.

## Known limitations

* Z-Anatomy has no ileum, caecum or rectum mesh. Hollow organs (stomach, bowel) are solid soft tissue,
  with no gas.
* The body is in the anatomical position (arms down). For chest CT the arms are inside the 500 mm scan
  field, which causes truncation artifacts. See the devlog.
* The subcutaneous fat thickness is uniform. There is no CSF space around the brain, and no marrow
  cavity in the long bones.
* Motion is a smooth global model, not a biomechanical simulation. Picking and the X-ray preview use the
  rest pose.

## Attribution and licence

The anatomy is derived from **Z-Anatomy – The open source atlas of anatomy – CC-BY-SA 4.0**, itself
derived from **BodyParts3D – The Database Center for Life Science – CC-BY-SA 2.1 Japan**. The built model
and every export are derivative works under **CC-BY-SA 4.0** and must carry this attribution. The source
FBX files and the built model are not stored in this repository: `python -m livmach all` regenerates
them.

Engineering log: [devlog/](devlog/README.md).
