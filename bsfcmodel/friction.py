"""Component friction after Sandoval and Heywood, "An Improved Friction Model
for Spark-Ignition Engines", SAE 2003-01-0725 (revision of Patton, Nitschke
and Heywood, SAE 890836). Coefficients from Sandoval's MIT thesis
(2002, dspace.mit.edu/handle/1721.1/80657), eqs 7b-11 and Table 4.2,
cross-checked against two open-source implementations. Ring mixed term 4.6e4
with (1 + 500/N), as revised in the thesis.

Units as in the source: lengths mm, speed rev/min, piston speed m/s, result kPa.
Pumping is not included: the cycle simulation computes it from the cylinder
pressure.

The reference oil is SAE 10W-30 at 90 C, about 10.6 cSt. visc_ratio = mu/mu_ref
scales the hydrodynamic terms by its square root; boundary/mixed terms do
not scale.
"""
import math

VALVETRAIN = {   # C_ff, C_rf, C_oh, C_om (Table 4.2)
    "sohc_finger": (600, 0.0227, 0.2, 42.8),
    "sohc_rocker": (400, 0.0151, 0.5, 21.4),
    "sohc_direct": (200, 0.0076, 0.5, 10.7),
    "dohc_finger": (600, 0.0227, 0.2, 25.8),
    "dohc_direct": (133, 0.0050, 0.5, 10.7),
    "ohv": (400, 0.5, 0.5, 32.1),
}
K_RING = 2.38e-2
NU_REF = 10.6   # cSt: the reference 10W-30 at 90 C


def components(g, rpm, p_ratio, visc_ratio=1.0):
    """Friction mean effective pressures (kPa) by component.
    g: dict with B, S, n_cyl, cr, main_d, main_l, n_main, rod_d, rod_l,
       cam_bearings, n_valves, lift, valvetrain, follower ('flat'/'roller'),
       aux ('patton' or kPa constant)."""
    b, s, nc, n = g["B"], g["S"], g["n_cyl"], max(rpm, 300.0)
    v = math.sqrt(visc_ratio)
    sp = 2 * s / 1000 * n / 60
    md, ml, nm = g["main_d"], g["main_l"], g["n_main"]
    seals = 1.22e5 * md / (b * b * s * nc)
    mains = 3.03e-4 * v * n * md ** 3 * ml * nm / (b * b * s * nc)
    turb = 1.35e-10 * md * md * n * n * nm / nc
    skirt = 2.94e2 * v * sp / b
    rings = 4.6e4 * (1 + 500 / n) / (b * b)
    rods = 3.03e-4 * v * n * g["rod_d"] ** 3 * g["rod_l"] * g.get("n_rod_bearings", nc) / (b * b * s * nc)
    rc = g["cr"]
    gas = 6.89 * p_ratio * (0.088 * v * rc + 0.182 * rc ** (1.33 - 2 * K_RING * sp))
    cff, crf, coh, com = VALVETRAIN[g["valvetrain"]]
    nv, lv = g["n_valves"], g["lift"]
    cam = 244 * v * n * g["cam_bearings"] / (b * b * s * nc) + 4.12
    foll = cff * (1 + 500 / n) * nv / (s * nc) if g.get("follower", "flat") == "flat" else crf * n * nv / (s * nc)
    osc = coh * v * lv ** 1.5 * math.sqrt(n) * nv / (b * s * nc) + com * (1 + 500 / n) * lv * nv / (s * nc)
    aux = 6.23 + 5.22e-3 * n - 1.79e-7 * n * n if g.get("aux", "patton") == "patton" else float(g["aux"])
    aux *= g.get("aux_scale", 1.0)   # e.g. < 1 for an engine with no water pump
    return {
        "crank bearings + seals": seals + mains + turb,
        "piston skirt": skirt,
        "rings": rings,
        "ring gas loading": gas,
        "con-rod bearings": rods,
        "camshaft + bearings": cam,
        "followers": foll,
        "valve oscillation": osc,
        "auxiliaries": aux,
    }


def fmep_pa(g, rpm, p_ratio, visc_ratio=1.0):
    return 1000.0 * sum(components(g, rpm, p_ratio, visc_ratio).values())
