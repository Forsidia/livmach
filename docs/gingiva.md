# Gingiva: geometry, assumptions and limitations

`livmach/dental.py` builds the gingiva of each arch from the Z-Anatomy teeth and jaw bones. `livmach/dental_report.py`
(`python -m livmach dental`) validates it, renders it and exports it. In the body model the result is two organs,
`gingiva_upper` and `gingiva_lower` (system *Teeth & gums*).

## Why not Z-Anatomy's "Gingiva"
Z-Anatomy (VisceralSystem100, `Mouth.g`) ships a closed "Gingiva" mesh, but it is a denture-like block: a straight,
unscalloped margin; the lower block covers about half of the lower crowns; it contains 40–58 % of every tooth's volume
(the roots) and 35–45 % of the jaw bone. It has no papillae and no sulcus, so it is not used.

## Inputs and landmarks
* **Teeth**: 28 Z-Anatomy teeth (no third molars), FDI numbers from the object names (`dental.fdi`). The left maxilla is
  a mirrored object with inverted winding; every input mesh is re-oriented.
* **Axis**: principal axis of each tooth solid, pointing occlusally.
* **CEJ**: the source teeth have no crown/root split, so the CEJ is *derived*, not read off the visible crown boundary.
  It sits one Wheeler crown height below the incisal edge or cusp tip at the buccal and lingual midlines. Towards
  mesial and distal it rises by Wheeler's cervical-line curvature, with a profile of |sin φ|^k. Three checks support it:
  crown widths match Wheeler to about 1 mm; the incisors' labio-lingual maximum sits at the derived CEJ; and the
  maxillary alveolar crest lies 1.3–1.8 mm apical to it (healthy). Root lengths are 10–40 % above textbook averages;
  crowns are not.
* **Arch frame**: a smoothing spline through the cervical centres in the occlusal plane gives buccal and mesial
  directions per tooth (φ = 0 buccal, +90° mesial).
* **Contacts**: the zone where adjacent crowns come within 0.15 mm of their closest approach.

## Construction
On a 0.125 mm grid per arch (about 60–100 M voxels, about 45 s per arch, about 10 GB peak), the gingiva is the
region where every constraint is ≤ 0. The surface is the zero level of the maximum of these constraints (marching
cubes, `geometry.field_to_mesh`):

| constraint | rule | default |
|---|---|---|
| margin | CEJ + `margin_above_cej_mm` at the zeniths; papilla bumps up to min(contact − 0.2, crest + 5 mm) (Tarnow 1992); col under broad contacts | 1.0 mm; col 0.8 mm at ≥ 4 mm contact breadth |
| thickness | smooth minimum of distances to teeth and bone ≤ local thickness (buccal / lingual / palatal tables, blended across the crest) | buccal 0.9–1.5, mandibular lingual 1.0–1.6, palatal 2.0–3.2 mm |
| free gingiva | knife-edge collar: thickness grows from 0.3 mm at the margin to full over 1.5 mm | |
| sulcus | gap of `sulcus_width_mm` from the margin down to `sulcus_depth_mm` | 0.2 mm wide (a potential space, ~0.15 mm in vivo, kept resolvable), 0.7 mm deep (Gargiulo 1961) |
| attachment | below the sulcus the gingiva touches the tooth down to the crest | |
| crest | healthy crest = CEJ − 1.7 mm; source bone above it is removed from the jaws (`trim="crest:<arch>"`) and filled with gingiva below the margin | mandible 388 mm³, maxilla 79 mm³ trimmed |
| MGJ | at attached-gingiva width + sulcus depth apical to the margin zenith line (Bowers 1963, Ainamo & Talari 1976, Voigt 1978); none palatally | 1.8–4.5 mm by tooth |
| extent | alveolar mucosa 3 mm past the MGJ (0.8 mm thick); palatal 10 mm (12 mm high); 4 mm distal to the last tooth; palatal tissue only on the oral side (no bone or root between it and the occlusal plane) | |

Parameters: `GingivaParams` (thickness, margin, papilla height / spread / col, scallop amplitude and shape, attached
width, blending radius = surface curvature, extents). Each one is tested to move the geometry predictably.

## Semantics
* Voxel regions: free, attached, interdental gingiva, alveolar mucosa; sulcus as its own label.
* Mesh faces: part names such as *Free gingiva, tooth 11*, *Interdental papilla 11|21*, *Gingival sulcus
  (sulcular epithelium), tooth 11*, *Gingival attachment … tooth 11*, *Gingiva on alveolar bone*, *Model boundary*.
  These drive the hover labels and the OBJ groups.
* Lines: the gingival margin (oral | sulcular faces) and the MGJ (attached | mucosa faces).
* Material: ICRU 46 *skin* (keratinised epithelium on dense connective tissue), reused from `tissues.py`; teeth are
  `dentin` until D3. Structure, geometry and material are independent; no imaging properties are added.

## Validation (`output/dental/<name>/report.json`)
| | upper | lower |
|---|---|---|
| vertices / faces (marching cubes) | 527 k / 1.05 M | 423 k / 847 k |
| body-model meshes (ct / view) | 400 k / 60 k | 400 k / 60 k |
| volume | 4.2 ml | 2.3 ml |
| watertight, manifold, consistently oriented, 1 component | yes | yes |
| winding numbers (self-intersection test) | 0 / 1 only | 0 / 1 only |
| gingiva inside teeth | 0.49 mm³ | 0.21 mm³ |
| generation time | 46 s | 40 s |

Measured margins are within ±0.3 mm of the target, and the sulcus gap is ~0.2 mm (tests).

## Limitations
* **Crowded source teeth**: neighbouring Z-Anatomy teeth touch from about the CEJ (some from below it) up to mid-crown.
  Real teeth meet at a contact area in the incisal or middle third and diverge cervically. So papillae reach only
  0–2.4 mm above the zenith line (literature about 3–5 mm anteriorly), and some sites have no interdental space at
  all. Fixing this needs tooth spacing (a prerequisite for D3's interdental septum and PDL); it is not faked here.
* The CEJ is a textbook-derived landmark (lingual crown heights are taken equal to buccal).
* Heights for the MGJ are measured along the occlusal normal, not along the surface (≤ 15 % short on tilted lower teeth).
* The oral cavity is not modelled: in a phantom the mouth is body "muscle", and the sulcus has no air or fluid.
* Healthy adult only: no pathology, no individual variation.
