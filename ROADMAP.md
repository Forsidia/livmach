# LivMach roadmap

Where LivMach goes after the first release (December 2026). Four tracks, in order of priority:

| # | Track | One line | Depends on |
|---|---|---|---|
| 1 | [Circulation](#1-circulation-and-blood-flow) | a heart and vessels that pump blood, coupled to breathing | – |
| 2 | [Soft tissue detail](#2-skin-fat-and-muscle-detail) | real muscles, regional fat, layered skin | – |
| 3 | [Movement](#3-movement-simulation) | a skeleton that moves, with muscles, fat and skin following realistically | 2 |
| 4 | [Dental and CBCT](#4-dental-detail-cbct-and-dental-pathologies) | individual teeth, a cone-beam CT scanner, a dental panel for pathologies | – (can run in parallel with 1–3) |

The rules that already hold stay true for every new feature:

* **One state, two views.** Whatever the user changes (a heart rate, a pose, an extracted tooth) is one piece
  of state, and both the 3D viewer and the phantom / scan export are computed from it. Nothing is painted onto a
  CT image afterwards: it goes into the phantom and the X-ray physics produces what the scanner sees.
* **Motion is a deformation of the rest-pose meshes** (`livmach/motion.py`): the viewer applies it on the GPU,
  the exporter applies the same deformation for a frozen phase. New motion (circulation, posing) extends this.
* **Tissue label ids stay stable**: new tissues are appended to `livmach/tissues.py`.
* **Every step ships with tests** (`tests/`), a devlog entry, and numbers checked against physiology or
  imaging references.
* The viewer stays at ≥ 60 fps and a 1 mm chest export stays under ~30 s on the GPU.

---

## 1. Circulation and blood flow

**Today.** The heartbeat is a fixed waveform (`cardiac_phase`, `pulse_phase`), the arteries widen with a
constant 0.4 mm pulse, the ECG is fixed sinus rhythm, SpO2 is the constant "98", and contrast phases are fixed
tables of iodine concentrations (`livmach/contrast.py`). Breathing and heartbeat run side by side but do not
influence each other.

**Goal.** A simple physiological model, at the same level of abstraction as the breathing model, that pumps
blood around the body and is coupled to the lungs. The waveforms the viewer and the monitor use today become
*outputs* of this model.

### 1.1 Lumped (0D) cardiovascular model — `livmach/circulation.py`
* Four-chamber heart with time-varying elastance (valves as diodes), systemic and pulmonary circulations as
  Windkessel compartments (arteries, capillaries, veins), integrated with a fixed-step solver at ~1 kHz.
* Outputs per time step: chamber volumes and pressures, aortic / pulmonary pressure, flow per compartment.
* Calibrate to a resting adult: HR 72, stroke volume ~70 ml, cardiac output ~5 L/min, aortic 120/80 mmHg
  (MAP ~93), pulmonary artery 25/10, CVP 2–8, LV EDV ~120 ml / ESV ~50 ml.
* **Done when** the tests check those ranges, blood volume is conserved to < 0.1 % per cycle, and the model
  runs faster than real time on one CPU core.

### 1.2 Drive the 3D model from it
* `c(t)` (cardiac contraction) becomes ventricular volume from the model, normalised EDV → ESV; atria
  contract separately (late diastole), so the heart gets atrial systole.
* `a(t)` (arterial pulse) becomes local pressure: wall displacement from vessel compliance, and a **pulse wave
  delay** along the tree (path distance from the aortic valve / pulse wave velocity ~5–8 m/s), so the pulse
  visibly travels from the aorta to the legs. Needs a per-vertex "distance from the heart" attribute, computed
  once at build time.
* Still three uniforms per organ plus one delay attribute per vertex: GPU animation stays as cheap as now.

### 1.3 Link to the respiratory system
* Replace the breathing waveform with a simple lung mechanics model: compliance, airway resistance,
  pleural pressure (−5 to −8 cmH2O), tidal volume ~500 ml. `r(t)` becomes lung volume above FRC.
* Couplings, each switchable in the Physiology pane:
  * **intrathoracic pressure → venous return**: stroke volume and pulse pressure vary with breathing
    (visible on the pleth and the new arterial pressure trace);
  * **respiratory sinus arrhythmia**: HR rises on inspiration (also gives the ECG heart-rate variability);
  * **gas exchange**: alveolar O2 / CO2 compartments, arterial saturation from the oxygen dissociation
    curve, so SpO2 and EtCO2 are computed (and drop when breathing is shallow or stops);
  * **baroreflex** (simple): MAP set point adjusts HR and vascular resistance.
* **Done when** holding the breath makes SpO2 fall and HR change with a realistic delay, and deep breathing
  shows respiratory variation in pulse pressure.

### 1.4 Blood flow in the 3D view
* Vessel centrelines: skeletonise the artery and vein solids at build time into a 1D graph (segments,
  radii, parent links), stored with the model.
* A *Blood flow* view option: particles or an animated texture flowing along the centrelines, speed from
  the compartment flows, colour from oxygen saturation (arterial red → venous blue).
* Click a vessel: name, radius, current pressure and flow.

### 1.5 Body monitor and exports
* New traces: arterial blood pressure (ABP), CVP, capnography (EtCO2); new tiles: NIBP-style SYS/DIA (MAP),
  CO, EtCO2. SpO2 tile shows the computed value.
* ECG: R waves come from the circulation clock, so RSA and later arrhythmias show up in the ECG DICOM.
* Waveform DICOM export gets ABP / pleth / respiration channels alongside the ECG.

### 1.6 Contrast from the circulation (replaces the fixed phase tables)
* Inject a bolus (site, volume, concentration, rate) and transport iodine through the compartments
  (indicator dilution), with per-organ uptake for enhancing parenchyma.
* Imaging (Anatomy pane): *seconds after injection* instead of a fixed phase; *arterial* and *portal venous* become
  presets (~35 s and ~70 s) that should reproduce today's numbers (aorta ~350 HU arterial).
* Bolus-tracking curve (ROI HU over time in the aorta) shown before export, as on a scanner console.

### 1.7 Later
* ECG-gated / 4D CT exports (several cardiac phases per region) — prepares for motion artefacts in the scanner.
* Arrhythmias (AF, PVCs, heart block) driving both the ECG and the mechanics.
* 1D wave propagation along the vessel graph, if the 0D + delay model is not enough.
* Pathology presets: hypertension, haemorrhage (volume loss), heart failure (lower contractility).

---

## 2. Skin, fat and muscle detail

**Today.** The body interior outside the organs is muscle, with a procedural skin (2 mm) and subcutaneous
fat (10 mm, 18 mm over the abdomen) and a few detail rules (`livmach/detail.py`: cavity fat, muscle near bone).
No individual muscles, no marrow cavity in long bones, no CSF, no intervertebral discs as separate tissue.

**Goal.** Real muscles and fat compartments, so the CT looks like a real patient, the 3D view shows the
muscular system, and movement (track 3) has muscles to move.

### 2.1 Muscular system from Z-Anatomy
* Add Z-Anatomy's muscular system FBX to `SOURCE_FILES` (SHA-256 checked like the others) and a
  **Muscular** system in the catalogue: muscles grouped by region (head & neck, trunk, upper limb, lower limb),
  with the main muscles individually selectable (pectoralis, rectus abdominis, psoas, gluteals, quadriceps, …).
* Keep the origin / insertion patches (`.or/.ol/.er/.el`, dropped today by `tools/blender_extract.py`) as
  attachment points: track 3 needs them.
* New tissues: tendon, fascia, ligament. Labels for every muscle in the segmentation export.
* **Done when** the voxel phantom has no "anonymous muscle" left in the limbs and trunk beyond small gaps, and a
  thigh CT shows separate muscles with fat planes between them.

### 2.2 Fat compartments
* Subcutaneous fat thickness as a map over the body surface instead of two constants (thicker over the
  abdomen, hips and thighs, thin over the shins, hands and face), plus intermuscular and visceral fat
  (mesenteric, perirenal, epicardial).
* Body habitus parameters: BMI and fat distribution (android / gynoid), scaling the fat layers and visceral fat.
* Optional fatty infiltration of muscle (lower HU), for older or sedentary phantoms.

### 2.3 Skin
* Regional skin thickness (eyelid ~0.5 mm to back ~4 mm), dermis and epidermis as layers in the mesh model,
  merged into one "skin" tissue for CT where they cannot be resolved.
* Viewer: proper skin shading (subsurface-looking material, optional texture), a section/cut view that shows
  skin → fat → fascia → muscle → bone.

### 2.4 Missing tissues listed in the README
* Marrow cavity in long bones (yellow marrow), CSF around the brain and in the ventricles, intervertebral discs,
  joint cartilage. Ileum / caecum / rectum (issue #3) procedurally if Z-Anatomy keeps lacking them.

---

## 3. Movement simulation

**Goal.** The body moves: joints rotate, muscles shorten and bulge, fat and skin slide and jiggle, all
realistically enough to look right in 3D and to produce correct anatomy in a phantom of any pose.

### 3.1 Skeleton rig and posing
* Joint hierarchy from the bone meshes (shoulder, elbow, wrist, hip, knee, ankle, spine segments, neck, jaw),
  with anatomical axes and range-of-motion limits.
* Skinning of soft tissue to bones (dual-quaternion skinning, weights from distance and bone attachment),
  in the vertex shader next to the breathing / heartbeat fields.
* Pose library: anatomical position, **arms up** (replaces the voxel-level arm removal in `detail.py`),
  supine on the table, lateral decubitus, head tilted / biting block for dental scans.
* Phantom export in any pose, so scan positioning is real instead of procedural.

### 3.2 Muscle actuation
* Muscles as actuators between origin and insertion (from 2.1): joint angles → muscle lengths.
* Volume-preserving deformation: a shortening muscle gets thicker (bulges), a stretched one thins.
* Simple activation model: contracting a muscle moves its joint (forward), or a pose sets the activations
  (inverse, through joint targets / IK).

### 3.3 Soft-tissue dynamics
* Secondary motion of fat and skin (position-based or projective dynamics on a coarse cage that drives the
  render meshes): sliding over muscle, jiggle, no interpenetration with bone.
* Skin wrinkles / folds at flexed joints (visual only at first).

### 3.4 Couple to physiology and imaging
* Activity → physiology: exercise raises muscle blood flow, HR, RR and CO in the circulation model (track 1).
* Motion during a scan: patient movement and breathing during acquisition produce motion artefacts in the
  simulated CT / CBCT (requires per-view phantom states in ctsim).

---

## 4. Dental detail, CBCT and dental pathologies

**Today.** The teeth are merged into the skull and voxelised as cortical bone with spongiosa inside. ctsim
already has `tooth_enamel` / `tooth_dentin` materials, a dental baseline from a real CBCT
(`ctsim/ctsim/build_dental.py`), and geometric anomalies (`ctsim/ctsim/anomalies.py`: implant, lesion). The
fast scanner is a 2D-per-slice fan-beam model, so there is no cone-beam geometry.

**Goal.** Anatomically layered individual teeth, a CBCT modality, and a **Dental** panel where the user
changes the teeth (extract, decay, root canal, implant, bone loss, …). Every change shows in the 3D view
**and** in the phantom and its simulated CBCT / CT.

### 4.1 Individual, layered teeth
* Split the Z-Anatomy teeth out of `skull` into a **Dental** system: 32 teeth with FDI numbers (11–48), each a
  structure of its own; maxilla and mandible as separate bones.
* Layers per tooth: enamel crown, dentin, pulp chamber and root canals, cementum; periodontal ligament space
  (~0.2 mm) and lamina dura in the surrounding alveolar bone. Built procedurally from each tooth mesh (inward
  offsets, crown / root split at the cemento-enamel junction) if the source meshes have no inner surfaces.
* New tissues: enamel (~2.9 g/cm³), dentin (~2.1 g/cm³), pulp, PDL, cementum (reuse ctsim's material
  definitions so both sides agree).
* Viewer: teeth pickable by FDI number; translucent mode to see pulp and roots.

### 4.2 CBCT modality in ctsim
* Cone-beam geometry: circular orbit (full 360° or short scan ~200°), flat-panel detector (CsI), small FOVs
  (5×5 to 16×16 cm), 90 kVp-class spectra, 0.075–0.4 mm voxels, 200–600 projections.
* Fast GPU 3D projector (ray-driven, like the current Joseph projector but in 3D) and **FDK reconstruction**;
  XCIST keeps working as the reference backend (ctsim's earlier dental pipeline already used FDK).
* CBCT physics that matter in practice: scatter (simple kernel model), heel effect, truncation (patient
  larger than the FOV), metal artefacts, grey values that are not calibrated HU.
* Dental outputs: axial / coronal / sagittal series, a **panoramic reconstruction** (curved MPR along the dental
  arch) and cross-sections perpendicular to the arch, as dental viewers show them.
* Imaging (Anatomy pane): CBCT as a modality next to CT, with dental FOV presets (single quadrant, one jaw, both jaws,
  maxillofacial).
* **Done when** a full-jaw CBCT runs in seconds on the GPU, enamel > dentin > cortical bone > soft tissue
  in the right order, the PDL space is visible at 0.2 mm voxels, and metal produces streaks.

### 4.3 Dental panel
A new **Dental** tab with an odontogram (the standard 32-tooth chart). Click a tooth, choose a condition:

| Category | Conditions |
|---|---|
| Presence | present, missing (healed ridge), fresh extraction socket, unerupted / impacted (e.g. third molars) |
| Caries | surface (occlusal, mesial, distal, buccal, lingual), depth (enamel, dentin, reaching the pulp) |
| Restorations | composite, amalgam, crown (metal-ceramic, zirconia), root canal filling (gutta-percha), post |
| Implants | titanium implant, with or without crown; bridge |
| Root and apex | periapical lesion (radiolucency), root resorption, root fracture |
| Periodontium | bone loss (horizontal / vertical, in mm), furcation involvement |
| Other | cysts, supernumerary teeth (later) |

* The chart is saved as a JSON **dental state** with the export (and loadable), and a *random realistic mouth*
  generator (age-dependent prevalence) helps build datasets.
* One dental state drives both views:
  * **3D view**: missing teeth hidden, caries as dark lesions on the tooth surface, restorations and implants
    as their own meshes and colours, bone loss lowers the alveolar crest.
  * **Phantom**: the same changes as voxel edits in tooth-local coordinates (generalising ctsim's anomaly
    shapes: cavities removed and filled with air or restoration material, implants as titanium, lesions as
    soft tissue in bone), so CBCT / CT shows them through the X-ray physics, metal artefacts included.
* Ground-truth segmentation gets per-tooth and per-pathology labels: a ready-made labelled dataset for
  dental AI.
* **Done when** extracting a tooth in the panel removes it in the 3D view and in the next CBCT, with the
  socket visible, and an amalgam filling creates streaks in the scan that the ground truth does not have.

---

## Work sequence

The tracks broken into steps of about one working session each, in order. Each step ends with tests passing, a
devlog entry and a commit, so work can stop after any step without leaving the model broken. Two lanes run in
parallel: **C** (circulation, then tissue and movement) and **D** (dental). Lane C goes first if there is only
one lane.

### Start today

**C1 — 0D circulation core** ✅ 2026-12-22 (`livmach/circulation.py`, `tests/test_circulation.py`)
1. `CirculationParams` (dataclass, resting adult defaults) and a state vector of volumes: LV, RV,
   systemic arteries, systemic veins, pulmonary arteries, pulmonary veins. Atria come in C1b.
2. Ventricles as time-varying elastance `E(t) = Emin + (Emax − Emin)·e(t)`, with `e(t)` a normalised
   activation curve (double-Hill or the current cosine systole), compartments as `P = (V − V0) / C`,
   valves as diodes with a resistance, flow `Q = ΔP / R`.
3. Fixed-step integration (RK4, 1 ms), `Circulation.step(dt)` and `Circulation.run(seconds)`; it returns arrays
   of pressures, volumes and flows.
4. Tests (after a 10 s warm-up): total volume conserved to < 0.1 %, CO 4.5–5.5 L/min, aortic 110–130 /
   70–90 mmHg, LV EDV 100–140 ml / ESV 40–60 ml, faster than real time.

**C2 — check it visually** ✅ 2026-12-22 (`python -m livmach circulation --seconds 10 --out output/circulation/`)
* A CLI subcommand that writes a Wiggers diagram PNG (aortic, LV and atrial pressure, LV volume, ECG lead II
  on the same time axis) and a CSV, to tune the parameters by eye against a textbook Wiggers diagram.

**D1 — teeth out of the skull** ✅ 2026-12-28 (`livmach/catalog.py`, `livmach/tissues.py`, `livmach/dental.py`)
1. List the tooth objects: `tools/blender_inspect.py` on `SkeletalSystem100.fbx`, filtered on `Teeth.g`. Note
   their names, whether each tooth is one closed mesh, and whether there are separate enamel or pulp meshes.
2. A new system **Dental** (`dental`) and organ `teeth` (`under=[r"Teeth\.g"]`, fine `voxel_mm` ~0.3); drop
   `Teeth.g` from `skull`. Append tissues `enamel` and `dentin` (values matched to ctsim's
   `tooth_enamel` / `tooth_dentin`).
3. `python -m livmach build --organs skull,teeth`, check in the viewer and in a 0.25 mm head export that
   teeth read ~1500–2000 HU (dentin) instead of bone + spongiosa.

### Then, lane C (circulation → tissue → movement)

| Step | Work | Done when |
|---|---|---|
| C1b ✅ | Atria (elastance with late-diastolic activation, PR delay from the ECG model) | A wave on the atrial pressure, LV volume has a late-diastolic bump |
| C3 ✅ | Viewer drives `c(t)` from LV volume and `a(t)` from aortic pressure (old waveforms kept as a fallback switch); monitor gets an ABP trace and SYS/DIA (MAP) tile; HR / contractility / resistance sliders | Changing HR or resistance moves the 3D heart, the pulse and ABP consistently |
| C4 | `livmach/respiration.py`: muscle-pressure waveform → lung volume through compliance and resistance; `r(t)` from lung volume | Tidal volume ~500 ml at 15 / min; RR and depth sliders still work |
| C5 | Pleural pressure applied to the thoracic compartments (heart, pulmonary vessels, thoracic veins) | Stroke volume varies 5–15 % with breathing; pleth shows it |
| C6 | One beat clock: R-wave times from the circulation, RSA (HR up on inspiration), `ecg.py` takes beat times | ECG DICOM export shows beat-to-beat RR variation in sync with respiration |
| C7 | Gas exchange: alveolar O2 / CO2, dissociation curve → SpO2, EtCO2; capnography trace; breath-hold button | SpO2 starts falling ~30–60 s into a breath hold; EtCO2 ~35–40 mmHg at rest |
| C8 | Baroreflex (MAP → HR and resistance) | A sudden resistance drop is partly corrected within ~10 s |
| C9 | Pulse wave delay: per-vertex path distance from the aortic valve at build time, delay uniform in the shader | The pulse visibly reaches the feet ~0.15–0.25 s after the aortic root |
| C10 | Vessel centrelines (skeletonise vessel solids → graph with radii) stored with the model | Graph connects aorta → leg arteries without gaps; tests on graph topology |
| C11 | Blood-flow view: particles along centrelines, speed from flows, colour from saturation; vessel info on click | ≥ 60 fps with flow on |
| C12 | Waveform DICOM with ABP / pleth / resp channels next to ECG | Opens in Weasis with all channels |
| C13 | Bolus contrast: injection → iodine through compartments → per-organ mg I/ml; *seconds after injection* in Imaging; arterial / portal venous presets; bolus-tracking curve | Presets reproduce today's HU (aorta ~350 HU arterial) within ±15 % |
| C14–C17 | Track 2: muscular system FBX + catalogue (C14), fat map + BMI + visceral fat (C15), regional skin + cut view (C16), marrow / CSF / discs (C17) | as in section 2 |
| C18–C21 | Track 3: joints + skinning + poses, arms-up replaces arm removal (C18), muscle actuation + bulging (C19), soft-tissue dynamics (C20), exercise → physiology, motion during scan (C21) | as in section 3 |

### Then, lane D (dental)

| Step | Work | Done when |
|---|---|---|
| D2 ✅ | 32 teeth as separate structures with FDI numbers (from object names or by position on the arch); maxilla / mandible split; hover label shows "Tooth 36" | Every FDI number maps to exactly one tooth; test on the mapping |
| G1–G4 ✅ | Procedural gingiva (`livmach/dental.py`, `docs/gingiva.md`): free / attached / interdental gingiva, sulcus, MGJ, alveolar mucosa from the teeth and jaws; CEJ from Wheeler; jaws trimmed to the healthy crest; parameters; validation + OBJ export (`livmach dental`) | Watertight, one component, no self-intersection, margins within 0.3 mm of target ✅ |
| F1 ◐ | Face: the face region of the body surface at ~0.5 mm (not the 2 mm / 6 mm-closed envelope), eye surfaces (sclera, cornea, iris), lips parted so the teeth show; face-scan export (textured-ready OBJ / PLY) in the same frame as the intraoral scan (teeth + gingiva) and the CBCT | Face scan, IOS and CBCT ground truth of one subject align to < 0.5 mm |
| D2b | Tooth spacing: separate the crowded Z-Anatomy teeth at the cervix (contacts back to the incisal / middle third) so papillae reach ~3–5 mm and an interdental septum fits (devlog #8) | Papilla heights within literature ranges; septum ≥ 0.5 mm at the crest |
| D3 | Tooth layers in `detail.py`: enamel crown, dentin, pulp + canals, PDL space, lamina dura | 0.2 mm export shows enamel > dentin > bone, pulp and PDL visible |
| D4 | `ctsim/ctsim/conebeam.py`: GPU cone-beam projector (flat panel, circular orbit) + FDK, CPU fallback; tested on an analytic sphere / Shepp-Logan phantom | Reconstruction error within a set tolerance; full jaw in seconds on the GPU |
| D5 | CBCT physics: spectra ~90 kVp, CsI panel, scatter kernel, heel effect, truncation; `configs/*_cbct.cfg`; `backend: "cbct"` in `livmach scan` | Metal makes streaks, truncation gives the cupping seen in real CBCT |
| D6 | Viewer: CBCT as a modality with dental FOV presets (quadrant, one jaw, both jaws, maxillofacial) | Export + CBCT scan runs from the viewer |
| D7 | Dental state (`dental_state.json`) and the code that applies it to meshes (viewer) and voxels (phantom); first condition: **missing tooth / extraction socket** | Extracted tooth gone in 3D and in the CBCT, socket visible |
| D8 | Dental tab with the odontogram (click a tooth → condition menu), save / load state with exports | Round trip: chart → export → reload restores the chart |
| D9 | Caries (surface, depth) and restorations (composite, amalgam, crown, root canal filling) | Amalgam streaks in the scan, not in the ground truth |
| D10 | Implants and bridges; periapical lesions, root resorption / fracture | Each visible in 3D and in CBCT; labelled in the segmentation |
| D11 | Periodontal bone loss, furcation; *random realistic mouth* generator | Generated mouths labelled per tooth and per pathology |
| D12 | Panoramic reconstruction and cross-sections along the arch | Panoramic PNG / DICOM next to the CBCT series |

Open issues in [devlog/README.md](devlog/README.md) (e.g. #7 full-body export memory) are fixed along the way
when a roadmap step touches them.
