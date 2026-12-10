# LEARNING: how ctsim works, and why

A developer guide. Read this before changing code. It explains the CT and XCIST
concepts the code depends on, the conventions that are easy to get wrong, and
where each piece lives.

---

## 1. The big picture

```
 anatomy source ──► baseline phantom ──► (+ anomalies) ──► XCIST: X-ray projections ──► XCIST: FDK recon
 (XCAT voxels,       per-material                            polychromatic, noise,         (1/mm, per
  CBCT/CT HU)        volume fractions                        bowtie, detector              axial segment)
                                                                                                  │
            DICOM series ◄── HU (water/air calibration) ◄── stack segments, flip z ◄──────────────┘
                 │
                 └──► validation (vs. ground-truth phantom, DICOM checks, Slicer load)
```

Two principles:
1. **Physics, not painting.** Every image feature, anomalies included, comes from
   X-ray transport through a phantom. Nothing is drawn onto the reconstructed image.
2. **One coordinate frame everywhere:** DICOM LPS, patient head-first-supine.

---

## 2. Digital phantoms and virtual CT: what they are and why they're used

### 2.1 Digital (computational) phantoms
A **digital phantom** is a computer model of the body (or of a test object) that says,
for every point in space, *what material is there*. A physical phantom is a plastic or
water object you put in a real scanner; a digital phantom plays the same role inside a
simulator. Högberg & Winter (2026) describe digital phantoms as *"virtual representations
of the human body used in medical research to test equipment, train medical
professionals and develop or validate algorithms"*.

Common families, from simple to realistic:

| Family | How the anatomy is described | Examples | Strength / weakness |
|---|---|---|---|
| **Analytic / stylised** | geometric primitives (ellipsoids, cylinders) with closed-form ray integrals | Shepp-Logan, FORBILD, CTDI and QA phantoms; XCIST `.ppm` analytic phantoms | exact and fast, but not anatomical |
| **Voxel** | a 3D grid of labels or material fractions, often segmented from real patient images | ICRP reference phantoms; XCIST voxelized phantoms; *our dental baseline* | real anatomy, but fixed resolution and a single body |
| **Surface / BREP** | NURBS or polygon-mesh organ surfaces, deformable and scalable | **XCAT** (Segars et al.), polygonal phantoms in XCIST | smooth at any resolution, can model motion (breathing, heartbeat), many body types |
| **Hybrid** | surfaces voxelized at the resolution you need | *our thorax baseline* (XCAT → 0.25 mm voxels) | combines both |

Another useful axis, emphasised by Högberg & Winter, is **where the data comes from**:
* **Clinical-data-derived phantoms** are built from a real scan. Our dental baseline is a
  real CBCT converted to materials. They are anchored in an observed body, but they
  inherit that scan's noise, artefacts, resolution and patient-specific quirks (here:
  orthodontic brackets and a cropped skull).
* **Synthetic phantoms** are designed or generated rather than measured, like XCAT
  anatomy, or our anomalies. They are fully controllable, but "truth" is whatever the
  model says.

### 2.2 Virtual CT (virtual imaging)
**Virtual CT** chains three models:
`digital phantom → scanner simulator (X-ray physics) → reconstruction → images`.
XCIST packages exactly these three parts. Its paper (Wu et al., 2022) describes it as
*"physics-based, written in Python and C/C++"*, with *"three major subsets: digital
phantoms, the simulator itself (CatSim), and image reconstruction algorithms"*. When many
virtual patients are scanned with virtual protocols to answer a clinical or engineering
question, the result is called a *virtual imaging trial* (VIT), or *in-silico trial*.

### 2.3 Why use it
* **Known ground truth.** Every voxel's material is known, so you can measure *error*,
  not just "looks plausible": HU accuracy, resolution, noise, lesion detectability,
  segmentation accuracy. ctsim's `validate.py` depends on this.
* **No patient dose, no ethics constraints on repetition.** The same "patient" can be
  scanned 100 times with different kVp, mAs, kernels or slice thicknesses, which is
  impossible clinically.
* **Isolating physics effects.** Turn noise, beam hardening, focal-spot size or sampling
  on and off one at a time. Wu et al. show XCIST's ability *"to attribute fundamental
  image quality characteristics to specific parameters"* by varying noise and sampling.
* **Faster and cheaper development.** Wu et al. note that imaging improvements
  *"have evolved more slowly than would be ideal because lengthy preclinical and clinical
  evaluation is required"* and that *"new ideas cannot be evaluated due to the high cost of
  fabricating and testing prototypes"*. Simulation lets you test scanners and protocols
  that don't exist yet.
* **Rare or controlled cases.** Insert exactly the pathology you need (size, density,
  location), with a pixel-perfect label. That's the purpose of ctsim's baseline + anomaly
  design.
* **AI data.** Large, perfectly labelled, privacy-free training and test sets, and
  stress tests (dose, artefacts, implants) for algorithms. Högberg & Winter observe that
  synthetic phantoms are valued for enhancing *"control and flexibility"* and for letting
  researchers sidestep the "messiness" of real-world patients and clinical data.

### 2.4 Limits: read before trusting results
* **A simulation is only as good as its models.** Here, scatter isn't simulated, physics
  sampling is reduced, tissue compositions are approximate, and the dental anatomy
  carries CBCT artefacts. Thorax HU are about 30–47 HU low without a beam-hardening correction (devlog issue #3).
* **"Ground truth" is constructed.** Högberg & Winter's analysis is that synthetic
  phantoms function as *"known truths"*: *"workable approximations"*. They raise *"critical
  questions about how reliable knowledge is produced from data detached from reality"*.
  In practice: the phantom is the truth *of the simulation*, not of a patient.
* **Domain gap.** Models trained only on simulated images may not transfer to real
  scanners. Validate on real data, compare simulated and measured noise and resolution,
  and report the simulation settings (ctsim writes them to `metadata.json`).
* **Always label synthetic data as synthetic.** ctsim marks every DICOM file
  (`ImageType=DERIVED\SECONDARY`, `SYNTHETIC^…` patient name, `ImageComments`), so images
  can't be mistaken for clinical acquisitions later.

### 2.5 References
* Wu, FitzGerald, Zhang, Segars, Yu, Xu, De Man, Abadi, et al.,
  "XCIST – An Open Access X-ray/CT Simulation Toolkit", *Physics in Medicine & Biology*,
  2022. doi:[10.1088/1361-6560/ac9174](https://doi.org/10.1088/1361-6560/ac9174) ·
  open access: [PMC10151073](https://pmc.ncbi.nlm.nih.gov/articles/PMC10151073/)
* C. Högberg, P. Winter, "Digital phantoms in medical research: Synthetic data and the
  pursuit of ground truth", *Big Data & Society*, 2026.
  doi:[10.1177/20539517261447840](https://doi.org/10.1177/20539517261447840)
* XCIST code and phantoms: <https://github.com/xcist> (main, phantoms-voxelized, documentation wiki).

---

## 3. CT in five paragraphs

**Attenuation.** An X-ray beam through tissue loses intensity: I = I₀·exp(−∫μ dl). μ
(linear attenuation coefficient, 1/mm) depends on the material *and the photon energy*.
Bone attenuates more than water, and every material attenuates less at higher energy.

**Projection and reconstruction.** The scanner measures −ln(I/I₀) (the "prep" data) for
many rays and angles. That gives a *sinogram*. Reconstruction (here FDK, a cone-beam
filtered back-projection) inverts it into a μ map.

**Polychromatic beams.** A tube at 120 kVp emits a spectrum (≈ 20–120 keV). Low energies are
absorbed first, so the beam "hardens" as it passes through the body. Then μ isn't a single
number and big or dense objects look darker in the centre ("cupping"). XCIST simulates this
by tracing several energy bins (`physics.energyCount`).

**Hounsfield units.** HU = 1000·(μ − μ_water)/(μ_water − μ_air). Water = 0 HU and air = −1000 HU
*by definition*. The scaling is only meaningful once μ_water has been measured *for that
scanner, spectrum, filter, bowtie and object size*. That's why ctsim simulates a water
cylinder with the exact same configuration (`ctsim/calibration.py`). Typical values: fat ≈ −100,
muscle ≈ +40, lung ≈ −750, cortical bone ≈ +1000…2000, enamel ≈ +2000…3000+.

**Noise and dose.** Photon counts follow Poisson statistics. More mAs means less noise
(noise ∝ 1/√mAs). Thinner slices and sharper kernels mean more noise. XCIST adds quantum
and electronic noise (`physics.enableQuantumNoise/ElectronicNoise`).

---

## 4. XCIST in practice

* Package: `gecatsim`. Entry: `ct = xc.CatSim(cfg1, cfg2, …)`, then `ct.run_all()` (air scan,
  offset scan, phantom scan, prep), then `recon.recon(ct)`.
* **Config files are Python.** `*.cfg` files are `exec`'d (`CommonTools.source_cfg`), and every
  key lives on `ct.scanner / ct.protocol / ct.physics / ct.phantom / ct.recon`. Later files
  override earlier ones; defaults live in `gecatsim/cfg/*_Default.cfg`. ctsim keeps its scan
  definitions as `.cfg` in `configs/` and applies small per-run overrides in code.
* **File lookup:** `my_path.find()` checks the literal path first, then *recursively walks*
  every extra search path, then the package folders. Always pass absolute paths, and keep
  extra search paths tiny (only `phantom/materials`).
* **Outputs** go to `ct.resultsName + .air/.offset/.scan/.prep` and
  `resultsName_<N>x<N>x<S>.raw`. They're big (hundreds of MB per segment) and deleted
  unless you pass `--keep-raw`.
* **CPU only.** `phantom.projectorNumThreads` controls the C projector threads. The FDK
  back-projection is in C, but its pre-weighting, filtering and ctypes array conversion
  are Python loops, which is why recon takes about 1–2 minutes per segment.
* **Helical recon is not used.** Its rebinning and filtering are pure-Python triple loops
  (hours for a full scan). Instead the scan is **step-and-shoot axial**: several axial
  rotations, each reconstructing a slab, stacked (`ctsim/xcist_sim.py:plan_segments`).
* **The C library has global state.** Each segment runs in a fresh `multiprocessing` *spawn*
  process. Consequence: any script that calls `run_axial_series` **must** have an
  `if __name__ == "__main__":` guard, or every worker re-runs your script (a fork bomb;
  it happened, see devlog/).
* **XCIST's "HU" unit isn't calibrated** (`img·1000/recon.mu − 1000` with a fixed guess).
  ctsim always reconstructs in `/mm` and applies its own calibration.

### Voxelized phantom format
```
phantom.json: n_materials, mat_name[], volumefractionmap_filename[], volumefractionmap_datatype[],
              cols[], rows[], slices[], x/y/z_size[] (mm), x/y/z_offset[]
map_i.raw:    cols×rows×slices values, x fastest
```
* The value is a **relative density**: XCIST computes μ_i(E) = value × μ_material(E), with
  μ_material from the material file at its nominal density. So 0.5 of
  `ICRU_skeleton_cortical_bone_adult` means half-dense cortical bone. That's how cancellous
  bone and partial volume are represented.
* Each map stores only its own bounding box. `*_offset` is the 1-based index coordinate of
  the isocentre relative to the map's first voxel. **⚠ Open issue #1:** our assumed meaning of
  these offsets for cropped maps is unverified. See `tools/test_offset_convention.py`.
* Material files (`gecatsim/material/*`, plus ours in `phantom/materials/`) are plain text:
  element count, density (g/cc), then `Z  mass_fraction` lines.

---

## 5. Coordinate conventions (the #1 source of bugs)

**ctsim frame = DICOM LPS** for a head-first-supine patient:
`+x → patient Left`, `+y → Posterior`, `+z → Superior`. Arrays are always `[z, y, x]`.
Voxel `(k,j,i)` is centred at `((i−(nx−1)/2)·dx, (j−(ny−1)/2)·dy, (k−(nz−1)/2)·dz)`. The
phantom centre sits at the scanner isocentre.

**3D Slicer shows RAS:** `R = −x`, `A = −y`, `S = z`. Anomaly specs accept `center_ras_mm`,
so you can paste coordinates from Slicer's data probe.

What was **measured** (marker phantom, DEVLOG §3), not assumed:

| Quantity | Measured behaviour | Handled in |
|---|---|---|
| recon column | +x | none needed |
| recon row | +y | none needed |
| recon slice index | **−z** (slice 0 = top) | `xcist_sim._segment_worker` flips |
| `phantom.centerOffset[2]=+d` | shifts the content by +d | segment z_c uses `−z_c` |

What each **source** needed:

| Source | Native axes | Fix |
|---|---|---|
| XCIST XCAT chest | +x L, **+y Anterior**, +z S (derived from organ centres) | y-flip in `build_thorax.py` |
| Slicer CBCT (GIPL) | identity = LPS (ITK convention) | none |
| XCAT whole-body Interfile | LPS (liver at low x, airway anterior) | none (view export only) |

How to check: `validate.check_geometry` correlates the recon with the ground truth and with
the ground truth flipped along each axis. The un-flipped version must win on every axis.

DICOM geometry (`ctsim/dicom_export.py`): `ImageOrientationPatient = [1,0,0,0,1,0]`,
`PixelSpacing = [row(dy), col(dx)]` (rows first!), `ImagePositionPatient` = centre of
pixel (0,0) of each slice, z strictly increasing, `SliceThickness = SpacingBetweenSlices`.

---

## 6. Building phantoms from images (the dental path)

`ctsim/build_dental.py`, following the method of XCIST's official `DICOM_to_voxelized_phantom.py`:
1. **Intensity → HU.** Clinical CT is already HU. CBCT isn't, so map two anchors: air
   (grey 0, clipped) → −1000 and the soft-tissue peak → +40. Check the histogram yourself:
   automatic peak picking got this wrong once (devlog/2026-12-01.md §5).
2. **Denoise** (median 3³ + Gaussian σ 0.5 voxel), so source noise isn't re-simulated as anatomy.
3. **Metal** above 2600 HU, plus 3 voxels of blooming, is replaced by soft tissue. Re-add metal
   on purpose through anomalies.
4. **Body mask:** keep the largest connected component (drops the chin rest and table).
5. **HU → μ** at an assumed effective energy (60 keV): μ = μ_water·(1+HU/1000).
6. **Bands → materials:** adipose [−950,−30), muscle [−30,250), cortical bone [250,1500),
   dentin [1500,2100), enamel ≥ 2100. In each band the fraction is μ/μ_material.

Because each voxel keeps its measured μ as a relative density, a misclassified voxel
still attenuates correctly at E_eff. Only its energy dependence is approximate.

## 7. Anomalies

`ctsim/anomalies.py`: a shape plus a soft-edge occupancy w ∈ [0,1]. Every existing material
fraction inside is scaled by (1−w), then the new material is added with w·density. Result:
a new XCIST phantom in `output/<anat>/<case>/phantom/`, and a ground-truth label map
(`anomaly_labels.nrrd`) resampled onto the CT grid. Ideas: nodules (muscle, density 1.0),
ground glass (density 0.3–0.5), cysts or periapical lesions (muscle or water in bone), implants
(`ncat_titanium`), extractions (`"air"`, or muscle for a healed socket), calcifications.

## 8. Validation: what each check proves

* `hu.*`: recon HU vs ground-truth HU (phantom μ at E_eff, where μ_water(E_eff) equals the
  calibrated value), in locally uniform regions only. Bias in bone is *expected* to be
  negative-ish because of beam hardening.
* `geometry.*`: no axis flips, and the body centroid matches to under 1 voxel.
* `dicom.*`: parseable, consistent UIDs, ordering by geometry, uniform spacing, exact
  pixel round-trip.
* `slicer.*`: a real 3D Slicer imports it with the expected dimensions, spacing, origin
  and direction.

## 9. Performance notes (Ryzen 5 5700X, 16 threads)

* Thorax, 1 segment (984 views × 64 rows × 900 cols): ~200 s simulation + ~120 s recon.
* Dental quick, 1 segment (492 views × 64 × 672): ~90 s + ~60 s.
* Projection time scales with views × rows × cols × path length. Recon Python loops scale
  with views × rows × cols, plus 512² × slices.
* Cheap levers: `--quick`, fewer `viewsPerRotation`, fewer `energyCount`. Expensive levers
  for realism: `*SampleCount = 2`, scatter.

## 10. Glossary

kVp: peak tube voltage. mAs: tube current × time (dose and noise). Bowtie: shaped filter
that equalises flux across the body. FOV: reconstructed field of view. Kernel: recon filter
(soft / standard / bone); sharper means more detail and more noise. Pitch / helical: table
moves during rotation (not used here). Cone beam: multi-row detector, rays diverge in z.
FDK: Feldkamp-Davis-Kress cone-beam reconstruction. CBCT: cone-beam CT (dental scanners),
grey values not HU-calibrated. XCAT: Duke's 4D extended cardiac-torso computational anatomy.
NCAT: its predecessor (material names `ncat_*`). LPS/RAS: patient coordinate conventions
(DICOM / Slicer).
