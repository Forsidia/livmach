# devlog

Engineering log for LivMach, one file per working day (`YYYY-MM-DD.md`). The 2026-12-01 and 2026-12-06
entries are ctsim's own log from before it moved into this repo (their issue numbers are ctsim's). Each file starts with the
status at the end of that day, then the day's log. Older files are kept as written; the newest file has
the current status.

| Date | Highlights |
|---|---|
| [2026-12-29](2026-12-29.md) | Fixes: buccinator origin patches out of the skull (they hung in the open mouth, #10); view buttons frame the current region (#11); hover labels follow the opened jaw. **New viewer UI**: Anatomy (structure) / Physiology (function) panes, dark theme, viewport toolbar; per-structure opacity; X-ray preview from a fine on-the-fly raster of the scan box in the current pose. |
| [2026-12-28](2026-12-28.md) | Dental D1/D2: teeth (FDI) and jaws out of the skull. **Procedural gingiva** (margin, papillae, sulcus, attached gingiva, MGJ) from the teeth and jaws, validated (watertight, no self-intersection, < 0.5 mm³ in teeth), `livmach dental` export. **Face** at 0.6 mm with eyelid and lip openings; **jaw opening** slider (also in exports). 43 tests. |
| [2026-12-22](2026-12-22.md) | Roadmap written (`ROADMAP.md`): circulation + respiratory coupling, skin / fat / muscle detail, movement, dental CBCT + pathology panel. C1 + C2: 0D circulation model (118/73 mmHg, CO 5.1 L/min) and `livmach circulation` Wiggers diagram. C1b atria (20 % atrial kick); C3 the model drives the 3D heartbeat, pulse and monitor (new ABP trace). |
| [2026-12-14](2026-12-14.md) | Eyes and optic nerves added (44 structures); labels on hover (CPU ray cast, follows the breathing body, no fps cost). |
| [2026-12-11](2026-12-11.md) | Day 2: **issue #6 fixed**: arms raised out of the field, anatomical detail layer (cavity fat, muscles, colon stool + gas, kidney structure, cancellous bone), angular tube current modulation, kernel cut-off; skull no longer cut off (scan length rounded up); big regions fit in memory; detail on the GPU (export 24 s). |
| [2026-12-10](2026-12-10.md) | Day 1: LivMach revived. Z-Anatomy → 40-structure watertight body model (59 s rebuild); real-time viewer with GPU breathing/heartbeat; phantom mode with box selection; phantom export (19 s GPU / 23 s CPU); Slicer/Weasis ground truth; contrast phases; **ctsim merged in with a new fast CT backend** (288-slice chest in 8 s GPU / 90 s CPU, all checks pass); **body monitor + 12-lead ECG DICOM export**; saved-export picker. |
| [2026-12-06](2026-12-06.md) | (ctsim) Fixed the XCIST y-offset convention; ICRP 145 voxeliser (jaw region, r = 0.990). |
| [2026-12-01](2026-12-01.md) | (ctsim) XCIST install, thorax and dental baselines, simulation + FDK pipeline, DICOM export, validation. |

## Open issues
* **#1** Chest CT: arms-down pose puts the arms at the edge of the 511 mm scan field → truncation ring,
  soft tissue −57 HU, fat −72 HU, air −947 HU, centroid shift 2.7 voxels ([2026-12-10](2026-12-10.md)).
* **#2** XCIST backend has no beam-hardening correction (ctsim issue #3). The fast backend applies a water
  correction (water flat, bone about 50 HU low).
* **#3** Missing Z-Anatomy structures: ileum, caecum, rectum. (Bowel / stomach gas and contents: done
  procedurally by `livmach/detail.py`, 2026-12-11.)
* **#4** Headless 3D Slicer load test returns no result (ctsim issue #2); `livmach scan` skips it.
* **#6** ✅ Fixed 2026-12-11 (arms up, detail layer, tube current modulation, kernel cut-off). Left: a
  two-pass bone beam-hardening correction (bone reads ~30 HU low).
* **#7** Head-to-toe export at 1 mm: memory fixes in place but not verified at full size.
* **#8** Z-Anatomy teeth are crowded (adjacent teeth touch from about the CEJ): papillae only 0–2.4 mm tall,
  no interdental septum; needs a tooth-spacing step before D3 ([2026-12-28](2026-12-28.md)).
* **#9** ~~Face of the body surface is a 2 mm / 6 mm-closed envelope~~: resolved, head at 0.6 mm with eyelid and lip
  openings. Left: the inside of the mouth is plain skin (no tongue), and there is no face-scan export yet
  ([2026-12-28](2026-12-28.md)).
* **#10** ✅ Fixed 2026-12-29: the "mucosa" floating on jaw opening was the buccinator origin patches inside the
  skull, now excluded ([2026-12-29](2026-12-29.md)).
* **#11** ✅ Fixed 2026-12-29: view buttons frame the current region view ([2026-12-29](2026-12-29.md)).
* **#5** Fast backend noise is about 0.6 × XCIST's at matched settings (simpler detector noise model).
