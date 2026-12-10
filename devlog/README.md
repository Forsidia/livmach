# devlog

Engineering log for livmach-body, one file per working day (`YYYY-MM-DD.md`). Each file starts with the
status at the end of that day, then the day's log. Older files are kept as written; the newest file has
the current status.

| Date | Highlights |
|---|---|
| [2026-12-10](2026-12-10.md) | Day 1: LivMach revived. Z-Anatomy → 40-structure watertight body model (59 s rebuild); real-time viewer with GPU breathing/heartbeat; phantom mode with box selection; ctsim export (19 s GPU / 23 s CPU, identical across backends); Slicer/Weasis ground truth; first ctsim scan (geometry r = 0.978, HU bias open); contrast phases; export independent of ctsim. |

## Open issues
* **#1** Chest CT: arms-down pose puts the arms at the edge of the 511 mm scan field → truncation ring,
  soft tissue −57 HU, fat −72 HU, air −947 HU, centroid shift 2.7 voxels ([2026-12-10](2026-12-10.md)).
* **#2** No beam-hardening correction in ctsim (ctsim issue #3) adds to the HU bias of wide bodies.
* **#3** Missing Z-Anatomy structures: ileum, caecum, rectum. Hollow organs are solid (no bowel or stomach gas).
