"""Tissue materials of the body model.

Each tissue has a mass density (g/cm^3) and an elemental composition (mass fractions, Z -> fraction),
taken from ICRU Report 46 (adult reference tissues), rounded as published. These are what an X-ray
simulator (XCIST via ctsim) needs. `hu` is a nominal CT number at ~120 kVp, used only for the fast
built-in X-ray preview and for colouring; ctsim computes real attenuation from density + composition.

Label ids in voxel atlases are the 1-based position of a tissue in TISSUES (0 = outside the body / air).
"""

# Z: H=1 C=6 N=7 O=8 Na=11 Mg=12 P=15 S=16 Cl=17 K=19 Ca=20 Fe=26 I=53
TISSUES = {
    # name            density  nominal HU  composition (mass %)
    "air":          (0.0012, -1000, {7: 76.8, 8: 23.2}),
    "lung":         (0.26,   -740,  {1: 10.3, 6: 10.5, 7: 3.1, 8: 74.9, 11: 0.2, 15: 0.2, 16: 0.3, 17: 0.3, 19: 0.2}),
    "adipose":      (0.95,   -100,  {1: 11.4, 6: 59.8, 7: 0.7, 8: 27.8, 11: 0.1, 16: 0.1, 17: 0.1}),
    "soft_tissue":  (1.03,   30,    {1: 10.1, 6: 11.1, 7: 2.6, 8: 76.2}),        # ICRU four-component soft tissue
    "muscle":       (1.05,   50,    {1: 10.2, 6: 14.3, 7: 3.4, 8: 71.0, 11: 0.1, 15: 0.2, 16: 0.3, 17: 0.1, 19: 0.4}),
    "skin":         (1.09,   60,    {1: 10.0, 6: 20.4, 7: 4.2, 8: 64.5, 11: 0.2, 15: 0.1, 16: 0.2, 17: 0.3, 19: 0.1}),
    "blood":        (1.06,   45,    {1: 10.2, 6: 11.0, 7: 3.3, 8: 74.5, 11: 0.1, 15: 0.1, 16: 0.2, 17: 0.3, 19: 0.2, 26: 0.1}),
    "heart":        (1.05,   45,    {1: 10.4, 6: 13.9, 7: 2.9, 8: 71.8, 11: 0.1, 15: 0.2, 16: 0.2, 17: 0.2, 19: 0.3}),
    "brain":        (1.04,   35,    {1: 10.7, 6: 14.5, 7: 2.2, 8: 71.2, 11: 0.2, 15: 0.4, 16: 0.2, 17: 0.3, 19: 0.3}),
    "liver":        (1.06,   60,    {1: 10.2, 6: 13.9, 7: 3.0, 8: 71.6, 11: 0.2, 15: 0.3, 16: 0.3, 17: 0.2, 19: 0.3}),
    "spleen":       (1.06,   50,    {1: 10.3, 6: 11.3, 7: 3.2, 8: 74.1, 11: 0.1, 15: 0.3, 16: 0.2, 17: 0.2, 19: 0.3}),
    "kidney":       (1.05,   35,    {1: 10.3, 6: 13.2, 7: 3.0, 8: 72.4, 11: 0.2, 15: 0.2, 16: 0.2, 17: 0.2, 19: 0.2, 20: 0.1}),
    "pancreas":     (1.04,   40,    {1: 10.6, 6: 16.9, 7: 2.2, 8: 69.4, 11: 0.2, 15: 0.2, 16: 0.1, 17: 0.2, 19: 0.2}),
    "gi_tract":     (1.03,   35,    {1: 10.6, 6: 11.5, 7: 2.2, 8: 75.1, 11: 0.1, 15: 0.1, 16: 0.1, 17: 0.2, 19: 0.1}),
    "thyroid":      (1.05,   100,   {1: 10.4, 6: 11.9, 7: 2.4, 8: 74.5, 11: 0.2, 15: 0.1, 16: 0.1, 17: 0.2, 19: 0.1, 53: 0.1}),
    "fluid":        (1.02,   10,    {1: 11.0, 6: 0.5, 7: 1.0, 8: 86.2, 11: 0.4, 16: 0.1, 17: 0.6, 19: 0.2}),   # urine / bile
    "cartilage":    (1.10,   120,   {1: 9.6, 6: 9.9, 7: 2.2, 8: 74.4, 11: 0.5, 15: 2.2, 16: 0.9, 17: 0.3}),
    "spongiosa":    (1.18,   250,   {1: 8.5, 6: 40.4, 7: 2.8, 8: 36.7, 11: 0.1, 12: 0.1, 15: 3.4, 16: 0.2, 17: 0.2,
                                     19: 0.1, 20: 7.4, 26: 0.1}),
    "cortical_bone": (1.92,  1500,  {1: 3.4, 6: 15.5, 7: 4.2, 8: 43.5, 11: 0.1, 12: 0.2, 15: 10.3, 16: 0.3, 20: 22.5}),
    # appended (label ids of the tissues above stay stable): CT detail layers, livmach.detail
    "kidney_medulla": (1.04, 25,  {1: 10.3, 6: 13.2, 7: 3.0, 8: 72.4, 11: 0.2, 15: 0.2, 16: 0.2, 17: 0.2, 19: 0.2, 20: 0.1}),
    "feces":        (1.04,   30,    {1: 10.0, 6: 22.2, 7: 2.2, 8: 64.4, 11: 0.1, 15: 0.2, 16: 0.3, 17: 0.1, 19: 0.5}),  # ICRP 110 colon contents (approx.)
    "marrow":       (1.03,   10,    {1: 10.5, 6: 41.4, 7: 3.4, 8: 43.9, 15: 0.1, 16: 0.2, 17: 0.2, 19: 0.2, 26: 0.1}),  # ICRU 46 red marrow
    "eye_lens":     (1.07,   80,    {1: 9.6, 6: 19.5, 7: 5.7, 8: 64.6, 11: 0.1, 15: 0.1, 16: 0.3, 17: 0.1}),  # ICRU 46 eye lens
    # dental hard tissues: the same constituent-derived approximations as ctsim's tooth_enamel / tooth_dentin
    # materials (ctsim/phantom/materials); nominal HU as in ctsim/ctsim/build_dental.py
    "enamel":       (2.95,   2100,  {1: 0.60, 6: 0.50, 7: 0.16, 8: 42.68, 15: 17.76, 20: 38.30}),
    "dentin":       (2.14,   1500,  {1: 2.66, 6: 10.00, 7: 3.20, 8: 43.27, 15: 12.95, 20: 27.92}),
}

NAMES = list(TISSUES)
LABEL = {n: i + 1 for i, n in enumerate(NAMES)}          # tissue -> voxel label (0 = outside)

ELEMENT_NAMES = {1: "hydrogen", 6: "carbon", 7: "nitrogen", 8: "oxygen", 11: "sodium", 12: "magnesium",
                 15: "phosphorus", 16: "sulfur", 17: "chlorine", 18: "argon", 19: "potassium", 20: "calcium",
                 26: "iron", 53: "iodine"}

MU_WATER_PER_MM = 0.0193      # ~70 keV effective energy of a 120 kVp beam


def density(name):
    return TISSUES[name][0]


def hu(name):
    return TISSUES[name][1]


def composition(name):
    """Normalised mass fractions {Z: fraction}."""
    comp = TISSUES[name][2]
    tot = sum(comp.values())
    return {z: f / tot for z, f in comp.items()}


def mu_lut():
    """Linear attenuation (1/mm) per label for the quick X-ray preview: mu = mu_water * (1 + HU/1000)."""
    import numpy as np
    lut = np.zeros(len(NAMES) + 1, np.float32)
    for n, i in LABEL.items():
        lut[i] = MU_WATER_PER_MM * max(0.0, 1.0 + hu(n) / 1000.0)
    return lut


HU_PER_MG_IODINE = 26.0      # CT number increase per mg I / ml at 120 kVp (nominal, for ground truth only)


def with_iodine(base, mg_per_ml):
    """Register (once) and return the name of `base` tissue enhanced with mg_per_ml of iodine.
    Mass fraction of iodine = (mg/ml / 1000) / density; the rest of the composition is scaled down."""
    mg = round(float(mg_per_ml), 1)
    name = f"{base}_I{mg:g}".replace(".", "p")
    if name not in TISSUES:
        rho0, hu0, comp0 = TISSUES[base]
        rho = rho0 + mg / 1000.0
        w_i = (mg / 1000.0) / rho
        tot = sum(comp0.values())
        comp = {z: f / tot * 100.0 * (1 - w_i) for z, f in comp0.items()}
        comp[53] = comp.get(53, 0.0) + 100.0 * w_i
        TISSUES[name] = (round(rho, 5), int(round(hu0 + HU_PER_MG_IODINE * mg)), comp)
        NAMES.append(name)
        LABEL[name] = len(NAMES)
        if len(NAMES) > 255:
            raise ValueError("too many tissue materials for uint8 labels")
    return name
