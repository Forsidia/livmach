"""Which Z-Anatomy structures make up the simplified body, and what each one is made of.

An *organ* here is one part of the twin: a set of Z-Anatomy mesh objects, merged into one watertight solid.

Selectors (matched in tools/blender_extract.py against the FBX object tree):
  names   - regexes, full match against an object name: take that object only
  under   - regexes, full match against an ancestor name: take every mesh below it
  exclude - regexes, searched in the object name: drop
Label markers (".j", ".t", ".i"), muscle origin/insertion patches (".or", ".ol", ".er", ".el")
and degenerate meshes are always dropped.

Build parameters:
  voxel_mm - voxel size used to turn the surface into a solid (smaller for thin structures)
  close_mm - morphological closing radius that seals small holes and gaps in the source surface
  order    - paint order when solids overlap in a voxel atlas (higher wins)
  shell_mm - bones only: cortical shell thickness; the interior becomes spongiosa
  view_tris - triangle budget of the viewer mesh
  trim     - "crest:<arch>": remove bone above the healthy alveolar crest (livmach.dental.crest_trim)
  procedural - generated from other organs instead of Z-Anatomy objects (e.g. "gingiva:upper")
  fill     - "part": each source object is a closed solid of its own (bones, vessel segments, lobes);
             "union": the objects only together enclose the organ (brain gyri, heart chambers, skin patches)
"""

SOURCE_FILES = {
    # base name: (download path in the Z-Anatomy repository, sha256)
    "CardioVascular41": ("Resources/Models/FBX/CardioVascular41.fbx",
                         "ed7d049117cc944a8c47a416b16ade642cbd1392bbcce3c677450d3234dbf680"),
    "VisceralSystem100": ("Resources/Models/FBX/VisceralSystem100.fbx",
                          "22b301c93327929c9a14ee582d1848b550a950376e221a6d1078c7256bb83d0e"),
    "SkeletalSystem100": ("Resources/Models/FBX/SkeletalSystem100.fbx",
                          "294a649765cd060a62a4095da52b9c8ef2d97769aa447e196448aa5f7d596dea"),
    "LymphoidOrgans100": ("Resources/Models/FBX/LymphoidOrgans100.fbx",
                          "310ff82f502f4f3a79e85f99ddc2009bba9514338119af9edff87b20cf1b3609"),
    "NervousSystem100": ("Resources/Models/FBX/NervousSystem100.fbx",
                         "3ea1aad64956cad27348a27b8fb50494b7cc307c6bc77bee0810ec2a67dff2b1"),
    "Regions_of_human_body100": ("Resources/Models/FBX/Regions%20of%20human%20body100.fbx",
                                 "9d8da01d4719f9a61ee6ccfcaef85f788c4c67e9bcd74f5725c6946ab8b44199"),
}
REPO_RAW = "https://github.com/LluisV/Z-Anatomy/raw/PC-Version/"

SYSTEMS = {
    # key: (display name, default viewer opacity)
    "body": ("Body surface", 0.12),
    "skeleton": ("Skeleton", 1.0),
    "nervous": ("Nervous system", 1.0),
    "respiratory": ("Respiratory", 0.55),
    "heart": ("Heart", 1.0),
    "arteries": ("Arteries", 1.0),
    "veins": ("Veins", 1.0),
    "digestive": ("Digestive", 1.0),
    "urinary": ("Urinary & endocrine", 1.0),
    "dental": ("Teeth & gums", 1.0),
}

ART = (0.86, 0.14, 0.14)
VEIN = (0.20, 0.35, 0.85)
BONE = (0.93, 0.90, 0.80)


def _o(key, name, system, tissue, file, color, names=(), under=(), exclude=(), voxel_mm=0.75, close_mm=0.0,
       order=50, shell_mm=None, view_tris=20_000, fill="part", procedural=None, ct_tris=None, trim=None):
    return dict(key=key, name=name, system=system, tissue=tissue, file=file, color=color,
                names=list(names), under=list(under), exclude=list(exclude), voxel_mm=voxel_mm,
                close_mm=close_mm, order=order, shell_mm=shell_mm, view_tris=view_tris, fill=fill,
                procedural=procedural, ct_tris=ct_tris, trim=trim)


V, C, S, L, N, R = ("VisceralSystem100", "CardioVascular41", "SkeletalSystem100", "LymphoidOrgans100",
                    "NervousSystem100", "Regions_of_human_body100")

ORGANS = [
    # ---------------------------------------------------------------- body surface (skin patches -> envelope)
    _o("body", "Body (skin envelope)", "body", "muscle", R, (0.96, 0.80, 0.69),
       under=[r".*"], exclude=[r"Hair", r"Nail"], voxel_mm=2.0, close_mm=6.0, order=0, view_tris=200_000,
       fill="union", ct_tris=600_000),          # head and face rebuilt finer (livmach.face)

    # ---------------------------------------------------------------- skeleton
    _o("skull", "Skull", "skeleton", "cortical_bone", S, BONE,
       under=[r"Cranium\.g", r"Extracranial bones of head\.g"],
       # the buccinator origin patches lie on both alveolar processes: they would hang in the mouth when the jaw opens
       exclude=[r"^Maxilla\.[lr]$", r"^Mandible$", r"^Bucinator\."],
       voxel_mm=0.6, order=90, shell_mm=1.5, view_tris=50_000),
    # jaws apart from the skull (dental lane D2): the gingiva and the teeth are built against them
    _o("maxilla", "Maxillae", "skeleton", "cortical_bone", S, BONE, names=[r"Maxilla\.[lr]"], voxel_mm=0.4,
       order=90, shell_mm=1.5, view_tris=15_000, trim="crest:upper"),
    _o("mandible", "Mandible", "skeleton", "cortical_bone", S, BONE, names=[r"Mandible"], voxel_mm=0.4,
       order=90, shell_mm=1.5, view_tris=20_000, trim="crest:lower"),
    _o("spine", "Vertebral column", "skeleton", "cortical_bone", S, BONE,
       under=[r"Vertebral column\.g"], voxel_mm=0.6, order=90, shell_mm=1.0, view_tris=60_000),
    _o("ribcage", "Ribs & sternum", "skeleton", "cortical_bone", S, BONE,
       under=[r"Bones of thorax\.g"], voxel_mm=0.6, order=90, shell_mm=1.0, view_tris=50_000),
    _o("costal_cartilage", "Costal cartilages", "skeleton", "cartilage", S, (0.75, 0.85, 0.85),
       under=[r"Costal cartilages\.g"], voxel_mm=0.6, order=89, view_tris=15_000),
    _o("shoulder_girdle", "Clavicles & scapulae", "skeleton", "cortical_bone", S, BONE,
       under=[r"Bones of pectoral girdle\.g"], voxel_mm=0.6, order=90, shell_mm=1.5, view_tris=30_000),
    _o("arm_bones", "Arm & hand bones", "skeleton", "cortical_bone", S, BONE,
       under=[r"Bones of free part of upper limb\.g"], voxel_mm=0.6, order=90, shell_mm=2.5, view_tris=50_000),
    _o("pelvis", "Pelvis", "skeleton", "cortical_bone", S, BONE,
       under=[r"Bones of pelvic girdle\.g"], voxel_mm=0.6, order=90, shell_mm=1.5, view_tris=40_000),
    _o("leg_bones", "Leg & foot bones", "skeleton", "cortical_bone", S, BONE,
       under=[r"Bones of free part of lower limb\.g"], voxel_mm=0.6, order=90, shell_mm=3.0, view_tris=60_000),

    # ---------------------------------------------------------------- nervous system
    _o("brain", "Brain", "nervous", "brain", N, (0.95, 0.72, 0.72),
       under=[r"Cerebrum\.g", r"Cerebellum\.g", r"Brainstem\.g"], voxel_mm=0.75, close_mm=1.5, order=60,
       view_tris=60_000, fill="union"),
    _o("spinal_cord", "Spinal cord", "nervous", "brain", N, (0.98, 0.90, 0.55),
       under=[r"Spinal cord\.g"], voxel_mm=0.5, close_mm=0.5, order=60, view_tris=10_000,
       fill="union"),
    # The globe leaves out sclera and cornea: filled, they are an opaque ball that hides the iris.
    # The lens is dark because it is what shows through the pupil.
    _o("eyeballs", "Eyeballs", "nervous", "fluid", N, (0.96, 0.95, 0.92),
       names=[r"(Anterior|Posterior) segment of eyeball\.[lr]", r"Vitreous body\.[lr]"], voxel_mm=0.4, order=60,
       view_tris=12_000, fill="union"),
    _o("lenses", "Lenses (pupils)", "nervous", "eye_lens", N, (0.05, 0.05, 0.06),
       names=[r"Lens\.[lr]"], voxel_mm=0.3, order=61, view_tris=3_000),
    _o("irises", "Irises", "nervous", "soft_tissue", N, (0.30, 0.45, 0.62),
       names=[r"Iris\.[lr]"], voxel_mm=0.25, order=62, view_tris=6_000),
    _o("optic_nerves", "Optic nerves", "nervous", "brain", N, (0.98, 0.90, 0.55),
       names=[r"Optic nerve \(II\)\.[lr]"], voxel_mm=0.4, order=59, view_tris=4_000),

    # ---------------------------------------------------------------- respiratory
    _o("lung_right", "Right lung", "respiratory", "lung", V, (0.95, 0.62, 0.66),
       names=[r"(Superior|Middle|Inferior) lobe of right lung"], voxel_mm=1.0, order=40, view_tris=30_000),
    _o("lung_left", "Left lung", "respiratory", "lung", V, (0.95, 0.62, 0.66),
       names=[r"(Superior|Inferior) lobe of left lung"], voxel_mm=1.0, order=40, view_tris=30_000),
    _o("airways", "Trachea & bronchi", "respiratory", "air", V, (0.85, 0.92, 0.98),
       under=[r"Tracheobronchial tree\.g"], voxel_mm=0.5, order=45, view_tris=30_000),

    # ---------------------------------------------------------------- heart
    _o("heart", "Heart", "heart", "heart", C, (0.75, 0.20, 0.22),
       under=[r"Heart\.g"], voxel_mm=0.6, close_mm=1.5, order=70, view_tris=40_000,
       fill="union"),
    _o("coronary_arteries", "Coronary arteries", "arteries", "blood", C, ART,
       under=[r"Arteries of heart\.g"], voxel_mm=0.4, order=75, view_tris=15_000),

    # ---------------------------------------------------------------- arteries
    _o("aorta", "Aorta", "arteries", "blood", C, ART,
       names=[r"Ascending aorta", r"Aortic arch", r"Thoracic aorta", r"Abdominal aorta"],
       voxel_mm=0.6, order=80, view_tris=8_000),
    _o("pulmonary_arteries", "Pulmonary arteries", "arteries", "blood", C, (0.45, 0.30, 0.85),
       names=[r"Pulmonary trunk", r"Bifurcation of pulmonary trunk"], under=[r"Pulmonary arteries\.g"],
       voxel_mm=0.5, order=80, view_tris=25_000),
    _o("neck_arm_arteries", "Carotid, subclavian & arm arteries", "arteries", "blood", C, ART,
       names=[r"Brachiocephalic trunk", r"(Right|Left) common carotid artery", r"(Internal|External) carotid artery\.[lr]",
              r"(Right|Left) subclavian artery", r"Vertebral artery\.[lr]", r"Axillary artery\.[lr]",
              r"Brachial artery\.[lr]", r"Radial artery\.[lr]", r"Ulnar artery\.[lr]"],
       voxel_mm=0.4, order=80, view_tris=20_000),
    _o("visceral_arteries", "Visceral & renal arteries", "arteries", "blood", C, ART,
       names=[r"Coeliac trunk", r"Common hepatic artery", r"Proper hepatic artery", r"Splenic artery",
              r"Left gastric artery", r"Superior mesenteric artery", r"Inferior mesenteric artery",
              r"(Right|Left) renal artery"],
       voxel_mm=0.4, order=80, view_tris=15_000),
    _o("leg_arteries", "Iliac & leg arteries", "arteries", "blood", C, ART,
       names=[r"(Common|External|Internal) iliac artery\.[lr]", r"Femoral artery\.[lr]",
              r"Deep femoral artery\.[lr]", r"Popliteal artery\.[lr]", r"(Anterior|Posterior) tibial artery\.[lr]",
              r"Fibular artery\.[lr]", r"Dorsalis pedis artery\.[lr]"],
       voxel_mm=0.4, order=80, view_tris=20_000),

    # ---------------------------------------------------------------- veins
    _o("vena_cava", "Venae cavae & brachiocephalic veins", "veins", "blood", C, VEIN,
       names=[r"Superior vena cava", r"Inferior vena cava \((thoracic|abdominal) part\)",
              r"(Right|Left) brachiocephalic vein", r"Hepatic veins", r"Azygos vein"],
       voxel_mm=0.5, order=79, view_tris=15_000),
    _o("pulmonary_veins", "Pulmonary veins", "veins", "blood", C, (0.85, 0.35, 0.55),
       under=[r"Pulmonary veins\.g"], voxel_mm=0.5, order=79, view_tris=25_000),
    _o("neck_arm_veins", "Jugular, subclavian & arm veins", "veins", "blood", C, VEIN,
       names=[r"(Internal|External) jugular vein\.[lr]", r"(Right|Left) subclavian vein", r"Axillary vein\.[lr]"],
       voxel_mm=0.4, order=79, view_tris=10_000),
    _o("portal_renal_veins", "Portal, splenic & renal veins", "veins", "blood", C, VEIN,
       names=[r"Hepatic portal vein", r"Splenic vein", r"Superior mesenteric vein", r"(Right|Left) renal vein"],
       voxel_mm=0.4, order=79, view_tris=10_000),
    _o("leg_veins", "Iliac & leg veins", "veins", "blood", C, VEIN,
       names=[r"(Common|External|Internal) iliac vein\.[lr]", r"Femoral vein\.[lr]", r"Deep femoral vein\.[lr]",
              r"Popliteal vein\.[lr]", r"Great saphenous vein\.[lr]"],
       voxel_mm=0.4, order=79, view_tris=20_000),

    # ---------------------------------------------------------------- digestive
    _o("liver", "Liver", "digestive", "liver", V, (0.55, 0.22, 0.16), names=[r"Liver"], voxel_mm=1.0,
       order=50, view_tris=25_000),
    _o("gallbladder", "Gallbladder", "digestive", "fluid", V, (0.35, 0.60, 0.25), names=[r"Gallbladder"],
       voxel_mm=0.6, order=55, view_tris=4_000),
    _o("oesophagus", "Oesophagus", "digestive", "gi_tract", V, (0.85, 0.55, 0.50), names=[r"Oesophagus"],
       voxel_mm=0.5, close_mm=1.0, order=50, view_tris=8_000),
    _o("stomach", "Stomach", "digestive", "gi_tract", V, (0.90, 0.60, 0.55), names=[r"Stomach"], voxel_mm=1.0,
       order=50, view_tris=12_000),
    _o("small_intestine", "Duodenum & small intestine", "digestive", "gi_tract", V, (0.92, 0.70, 0.60),
       names=[r"Duodenum", r"Jejunum"], voxel_mm=0.8, close_mm=1.0, order=48, view_tris=30_000),
    _o("large_intestine", "Colon & appendix", "digestive", "gi_tract", V, (0.80, 0.55, 0.45),
       names=[r"(Ascending|Transverse|Descending|Sigmoid) colon", r"Vermiform appendix"], voxel_mm=0.8,
       close_mm=1.0, order=48, view_tris=30_000),
    _o("pancreas", "Pancreas", "digestive", "pancreas", V, (0.95, 0.80, 0.45), names=[r"Pancreas"],
       voxel_mm=0.6, order=52, view_tris=8_000),
    _o("spleen", "Spleen", "digestive", "spleen", L, (0.50, 0.15, 0.30), names=[r"Spleen"], voxel_mm=0.8,
       order=52, view_tris=6_000),

    # ---------------------------------------------------------------- urinary & endocrine
    _o("kidney_right", "Right kidney", "urinary", "kidney", V, (0.60, 0.20, 0.18), names=[r"Kidney\.r"],
       voxel_mm=0.6, order=55, view_tris=8_000),
    _o("kidney_left", "Left kidney", "urinary", "kidney", V, (0.60, 0.20, 0.18), names=[r"Kidney\.l"],
       voxel_mm=0.6, order=55, view_tris=8_000),
    _o("ureters", "Ureters", "urinary", "fluid", V, (0.95, 0.85, 0.40), names=[r"Ureter\.[lr]"],
       voxel_mm=0.4, order=56, view_tris=4_000),
    _o("bladder", "Urinary bladder", "urinary", "fluid", V, (0.95, 0.85, 0.40), names=[r"Urinary bladder"],
       voxel_mm=0.8, order=55, view_tris=6_000),
    _o("adrenals", "Adrenal glands", "urinary", "soft_tissue", V, (0.95, 0.70, 0.30),
       names=[r"Suprarenal gland\.[lr]"], voxel_mm=0.5, order=57, view_tris=4_000),
    _o("thyroid", "Thyroid gland", "urinary", "thyroid", V, (0.70, 0.35, 0.50), names=[r"Thyroid gland"],
       voxel_mm=0.5, order=57, view_tris=4_000),
]

# ---------------------------------------------------------------- teeth & gums (dental lane D1, D2; gingiva G1-G4)
# Teeth: 28 Z-Anatomy teeth (no third molars), one solid each, FDI numbers from the object names
# (livmach.dental.fdi). Dentin for the whole tooth until the layers of D3 (enamel, pulp, PDL).
# Gingiva: procedural (livmach.dental.build_arch) from the teeth and the jaw bone, not from Z-Anatomy's
# "Gingiva" object (a denture-like block); order above the jaws so supracrestal source bone becomes soft tissue.
ORGANS += [
    _o("teeth_upper", "Maxillary teeth", "dental", "dentin", S, (0.96, 0.94, 0.86), under=[r"Teeth\.g"],
       exclude=[r"^Lower "], voxel_mm=0.2, order=95, view_tris=40_000),
    _o("teeth_lower", "Mandibular teeth", "dental", "dentin", S, (0.96, 0.94, 0.86), under=[r"Teeth\.g"],
       exclude=[r"^Upper "], voxel_mm=0.2, order=95, view_tris=40_000),
    _o("gingiva_upper", "Maxillary gingiva", "dental", "skin", None, (0.90, 0.50, 0.55), order=92,
       view_tris=60_000, ct_tris=400_000, procedural="gingiva:upper"),
    _o("gingiva_lower", "Mandibular gingiva", "dental", "skin", None, (0.90, 0.50, 0.55), order=92,
       view_tris=60_000, ct_tris=400_000, procedural="gingiva:lower"),
]

BY_KEY = {o["key"]: o for o in ORGANS}
