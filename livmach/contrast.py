"""Iodinated contrast for phantom exports.

A contrast phase assigns an iodine concentration (mg I per ml) to the blood of vessels and the heart, and to
organs that enhance (parenchyma). Each enhanced structure gets its own material: the base tissue plus iodine
(tissues.with_iodine), so X-ray simulators see real iodine attenuation (K-edge 33 keV), and the ground
truth shows the nominal enhancement (about +26 HU per mg I/ml at 120 kVp).

Typical values for an adult with a standard injection (~1 ml/kg of 350 mg I/ml):
  arterial        (~35 s): aorta ~350 HU, left heart / pulmonary veins bright, systemic veins barely,
                           renal cortex and spleen enhancing, liver mostly unenhanced
  portal_venous   (~70 s): arteries and veins ~160-200 HU, liver +55 HU, kidneys and spleen enhanced
"""
from . import tissues

PHASES = {
    "none": {},
    "arterial": {
        "aorta": 12.0, "neck_arm_arteries": 11.0, "visceral_arteries": 11.0, "leg_arteries": 10.0,
        "coronary_arteries": 11.0, "heart": 9.0, "pulmonary_arteries": 7.0, "pulmonary_veins": 10.0,
        "vena_cava": 2.5, "portal_renal_veins": 2.5, "neck_arm_veins": 2.0, "leg_veins": 0.5,
        "kidney_left": 4.0, "kidney_right": 4.0, "spleen": 3.0, "pancreas": 3.0, "adrenals": 2.0,
        "liver": 0.8, "small_intestine": 1.0, "large_intestine": 0.8, "stomach": 1.0,
    },
    "portal_venous": {
        "aorta": 6.0, "neck_arm_arteries": 6.0, "visceral_arteries": 6.0, "leg_arteries": 5.5,
        "coronary_arteries": 6.0, "heart": 5.5, "pulmonary_arteries": 5.5, "pulmonary_veins": 6.0,
        "vena_cava": 6.0, "portal_renal_veins": 6.5, "neck_arm_veins": 5.0, "leg_veins": 4.0,
        "kidney_left": 6.0, "kidney_right": 6.0, "spleen": 2.5, "pancreas": 2.5, "adrenals": 2.0,
        "liver": 2.2, "small_intestine": 1.5, "large_intestine": 1.2, "stomach": 1.5,
    },
}
# renal medulla vs cortex: corticomedullary phase (arterial) the medulla lags, nephrographic it catches up
MEDULLA_FACTOR = {"arterial": 0.35, "portal_venous": 1.0}
LABELS = {"none": "No contrast", "arterial": "Arterial phase (~35 s)", "portal_venous": "Portal venous phase (~70 s)"}


def tissue_overrides(organs, phase="none", dose=1.0):
    """{organ key: tissue name} for organs enhanced in `phase`; dose scales every concentration."""
    table = PHASES[phase]
    out = {}
    for o in organs:
        mg = table.get(o["key"], 0.0) * float(dose)
        if mg >= 0.05:
            out[o["key"]] = tissues.with_iodine(o["tissue"], mg)
            if o["tissue"] == "kidney":           # medulla layer of livmach.detail
                mm = mg * MEDULLA_FACTOR.get(phase, 1.0)
                if mm >= 0.05:
                    out[o["key"] + ":medulla"] = tissues.with_iodine("kidney_medulla", mm)
    return out
