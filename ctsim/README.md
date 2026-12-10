# ctsim: synthetic CT generation (fast GPU/CPU backend or XCIST)

`ctsim` is LivMach's CT simulator. It generates **simulated** CT DICOM series from voxel phantoms:
X-ray physics is simulated (polychromatic spectrum, bowtie, detector response, quantum and electronic
noise), then the image is reconstructed. Phantoms are not voxelized straight into images. It reads and
writes the [XCIST](https://github.com/xcist/main) voxel phantom format, so its phantoms (and LivMach's
exports) also work directly with XCIST.

Two scan backends, chosen per config (`"backend"`) or with `--backend`:

| Backend | What it does | Speed (chest, 288 × 1 mm slices, 984 views) |
|---|---|---|
| **`fast`** (default) | `ctsim/fastct.py`: slice-wise polychromatic simulation (XCIST spectra, bowtie, detector and cross sections, NIST data), quantum + electronic noise, water beam-hardening correction, FBP. CUDA (CuPy) or Numba CPU. | **8 s GPU** (RTX 3060), 90 s CPU (16 cores) |
| `xcist` | XCIST / gecatsim projection + FDK, step-and-shoot axial segments; cone beam, focal spot, full detector model | minutes per segment, CPU only |

The fast backend is a parallel-beam (rebinned fan-beam) model with no cone beam and no scatter. Against
ground truth on the LivMach chest it gives lung −745/−741 HU, fat −76/−80, soft tissue 46/48,
bone 266/319 (residual beam hardening, as on a real scanner after water correction), geometry r = 0.996.
Its noise model is simpler than XCIST's: at matched settings it reads about 0.6 × XCIST's water noise.

Phantom sources:

| Study | Phantom source | Anatomy | State |
|---|---|---|---|
| **LivMach body** | LivMach's Z-Anatomy digital twin (`python -m livmach export-ctsim`, then `python -m livmach scan`) | whole body: organs, vessels, skeleton, contrast phases, breathing / cardiac phase | active, main use |
| **Dental / maxillofacial** | 3D Slicer sample CBCT *PreDentalSurgery* (0.5 mm), converted to XCIST materials | skull, maxilla, mandible, teeth incl. roots (enamel/dentin), nasal cavity, sinuses, orbits, C1–C3 | active: dedicated phantom |
| **Any body region** | [ICRP Publication 145](https://www.icrp.org/publication.asp?id=ICRP%20Publication%20145) adult male/female mesh phantoms (MRCP), voxelised on demand for a chosen region | head to toe, 187 organs/tissues with ICRP compositions and densities | active: first region = jaw (`configs/icrp_jaw.json`) |
| Upper thorax | Official XCIST voxel phantom *Adult_Male_50percentile_Chest* (XCAT-derived, 0.25 mm) | clavicles, ribs, upper spine, lungs, mediastinum | parked: code kept |

Each anatomy has a **baseline phantom**. New cases are made by inserting
**anomalies** (lesions, implants, extractions, …) into that phantom *before* the
X-ray simulation, so their CT appearance comes from the physics.

> ⚠️ **Synthetic data.** All output is simulated from computational phantoms. It is
> not a clinical acquisition and is not for diagnostic use. Every DICOM file says so
> (`ImageType=DERIVED\SECONDARY`, `PatientName=SYNTHETIC^…`, `ImageComments`).

> 🚧 **Status: prototype.** See LivMach's [devlog/](../devlog/README.md) (the 2026-12-01 and 2026-12-06
> entries are ctsim's own history before it moved into LivMach).

---

## 1. Install

ctsim lives inside LivMach and uses LivMach's environment (see the top-level README). Commands below run
from this `ctsim/` folder with LivMach's Python (`../.venv/bin/python`, shortened to `python`).

* **Fast backend:** `requirements.txt` (numpy, scipy, pydicom, matplotlib, numba), all already in
  LivMach's requirements. Optional GPU: `cupy-cuda12x`. It needs only NVRTC, not cuFFT or cuBLAS. Pick a
  backend with `CTSIM_FASTCT_BACKEND=cuda|numba`. GPU memory is released after every scan.
* **XCIST backend (optional):** `sudo apt install build-essential` (XCIST's C library), then
  `uv pip install -r requirements-xcist.txt`. XCIST runs on the CPU with all cores **minus 2**
  (`CTSIM_WORKERS=<n>` to override); the ICRP voxeliser uses the same number of worker processes.

The fast backend needs no XCIST installation. Its physics tables (`ctsim/data/`, from XCIST, BSD-3)
are regenerated with `tools/make_fastct_tables.py`, which does need gecatsim.

External datasets are found through `$CTSIM_DATA` (configs use `${CTSIM_DATA}/...`):
`export CTSIM_DATA=/path/to/digital_phantoms`.

## 2. Get the source anatomy

```bash
python phantom/fetch_source_data.py dental     # ~20 MB, SHA-256 verified
python phantom/fetch_source_data.py thorax     # ~69 MB zip -> 6.5 GB (only for the parked thorax study)
```

**ICRP 145** (free, 1.9 GB): download `https://www.icrp.org/docs/P145%20Electronic%20files.zip`, then
extract `Phantom_data/*` and `README.txt`. From `MC_examples/MRCP_PHITS.zip`, extract
`phantoms/*.material` into `mc/MC_examples/`; it holds the per-organ elemental compositions.
`configs/icrp_jaw.json → baseline.source` points at that folder
(`$CTSIM_DATA/ICRP145_MRCP`). The mesh is parsed
once (~10 s) and cached as `MRCP_AM_mesh_cache.npz`.

`configs/thorax.json → baseline.source` points at the local copy
`$CTSIM_DATA/Adult_Male_50percentile_Chest_Phantom_1700x1050x900/…json`.
Change it if you use the downloaded copy instead. Baseline phantoms are built
automatically on first use and cached in `phantom/<anatomy>_baseline/`.

## 3. Generate

```bash
python generate_dental_ct.py --quick          # smoke test: 1 segment through the teeth (fast backend: seconds)
python generate_dental_ct.py --quick --backend xcist   # same with XCIST (~5 min)
python generate_dental_ct.py                  # full 144 mm, 0.5 mm slices (6 segments)
python generate_icrp_ct.py --quick            # ICRP-AM jaw: 1 segment through the teeth
python generate_icrp_ct.py                    # ICRP-AM jaw: 96 mm, 0.5 mm slices
python generate_icrp_ct.py --config configs/<region>.json   # another ICRP region (copy icrp_jaw.json, change center_lps_mm / z_size_mm)
python generate_thorax_ct.py --quick          # (parked) 1 segment at the clavicles

# anomaly cases
python generate_thorax_ct.py --anomalies configs/anomalies/thorax_lung_nodule.json
python generate_dental_ct.py --anomalies configs/anomalies/dental_implant_and_lesion.json
```

Each run writes to `output/<anatomy>/<case>/`:

| file | content |
|---|---|
| `DICOM/CT_0001.dcm …` | CT Image Storage series, int16, HU via RescaleIntercept −1024 |
| `metadata.json` | phantom provenance, backend and scanner parameters, calibration, timings |
| `validation_report.json` | every check with PASS/FAIL and numbers |
| `preview.png` | recon vs. ground truth (axial / coronal / sagittal) |
| `anomaly_labels.nrrd` | ground-truth anomaly mask on the CT grid (anomaly cases only) |
| `phantom/` | the XCIST phantom actually simulated (anomaly cases only) |

## 4. View in 3D Slicer

* **CT series:** *Add DICOM Data → Import* `output/<anatomy>/<case>/DICOM`, then *Load*.
  For bone, use *Volume Rendering* with the preset *CT-Bone*.
* **Anomaly masks:** drag `anomaly_labels.nrrd` into Slicer and tick *LabelMap*. It aligns with the DICOM.
* **Phantoms** (XCIST raw maps can't be opened by Slicer directly, since they have no header):
  ```bash
  python tools/make_slicer_views.py baseline   --src phantom/icrp_jaw_baseline/icrp_jaw_baseline.json
  # older sources (views no longer used):
  python tools/make_slicer_views.py wholebody  --src $CTSIM_DATA/Voxelized_mesh50XCAT_WholeBody/VoxWholeBody_658x280x1764.h33
  python tools/make_slicer_views.py xcistchest --src $CTSIM_DATA/Adult_Male_50percentile_Chest_Phantom_1700x1050x900/adult_male_50percentile_chest.json
  python tools/make_slicer_views.py baseline   --src phantom/dental_baseline/dental_baseline.json
  ```
  This writes `phantom/slicer_views/*.seg.nrrd` (named, coloured segments; use
  *Segmentations → Show 3D*) and `*_groundtruth_HU.nrrd` (pseudo-CT of a baseline).
  `wholebody` also writes `xcat_wholebody_pseudoCT_HU.nrrd`, a greyscale volume (nominal HU per
  label) to load together with the segmentation: a `.seg.nrrd` alone shows no image under *Volumes*.
  Drag and drop them into Slicer.

## 5. Anomalies

Spec format (full reference in `ctsim/anomalies.py`):

```json
{"case_name": "thorax_lung_nodule",
 "anomalies": [{"label": "nodule", "shape": "sphere", "center_ras_mm": [-60, 20, 30],
                "radius_mm": 6, "material": "ICRU_muscle_adult", "density": 1.0, "edge_mm": 0.5}]}
```

Shapes are `sphere`, `ellipsoid` (with rotation), `cylinder` and `box`. `material` is
any XCIST material file name, or `"air"` to remove tissue. **Coordinates:** open
`phantom/slicer_views/<anatomy>_baseline_groundtruth_HU.nrrd` (or a baseline DICOM)
in Slicer, hover over the target and copy the RAS value into `center_ras_mm`.
The exported DICOM uses the phantom frame, so the coordinates match.

## 6. Layout

```
generate_dental_ct.py / generate_icrp_ct.py / generate_thorax_ct.py   entry points
ctsim/          phantom.py (XCIST voxel-phantom I/O), build_dental.py, build_icrp.py +
                icrp_mesh.py (ICRP 145 mesh -> region voxel phantom), build_thorax.py,
                anomalies.py, xcist_sim.py (segments + FDK), calibration.py (HU),
                dicom_export.py, validate.py, pipeline.py
configs/        XCIST .cfg files (Scanner/Protocol/Physics/Recon × dental/thorax),
                dental.json / icrp_jaw.json / thorax.json (pipeline), anomalies/*.json
phantom/        fetch_source_data.py, materials/ (tooth_enamel, tooth_dentin),
                <anatomy>_baseline/ (generated), downloads/ (not in git)
tools/          make_slicer_views.py, test_offset_convention.py
output/         generated cases (not in git)
devlog/         engineering log, one file per day
```

## 7. Acquisition parameters

| | Dental | Thorax |
|---|---|---|
| geometry | 3rd-gen, SID 540 / SDD 950 mm | same |
| detector | 672 × 64, 0.34 × 0.50 mm @ iso | 900 × 64, 0.57 × 0.625 mm @ iso |
| tube | 120 kVp W, 3 mm Al, small bowtie, 150 mAs | 120 kVp W, 3 mm Al, large bowtie, 200 mAs |
| views / rotation | 984 | 984 |
| mode | step-and-shoot axial, 32 mm/segment | step-and-shoot axial, 40 mm/segment |
| recon | FDK, `bone` kernel, FOV 200 mm, 512², 0.5 mm slices | FDK, `standard`, FOV 420 mm, 512², 1.0 mm |
| HU | two-point (water/air) calibration on a simulated Ø160 mm water cylinder | Ø300 mm water cylinder |

More background is in **[LEARNING.md](LEARNING.md)** (how it works and why) and
**[devlog/](devlog/README.md)** (one file per day: what was done, what failed, what's open).

## Licences / attribution
* XCIST / gecatsim and the chest phantom: © GE HealthCare, BSD-3-Clause.
* The XCAT anatomy underlying the XCIST chest phantom: Duke University (Segars et al.).
* PreDentalSurgery CBCT: 3D Slicer sample data (SlicerTestingData). Not redistributed here.
* ICRP 145 mesh phantoms: © ICRP; ICRP, 2020, *Adult mesh-type reference computational phantoms*,
  ICRP Publication 145, Ann. ICRP 49(3). Not redistributed here.
* Source data is downloaded by the user and never committed to this repo.
