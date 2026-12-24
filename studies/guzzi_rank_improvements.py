"""Which MPG improvements are worth pursuing on the Keihin setup, and does the
order survive the model's weak assumptions?

Needs out/rank_maps.pkl from guzzi_rank_maps.py. Engine maps are held at
several mixtures and combustion phasings, then interpolated, so mixture and
spark timing can be set at will and hardware variants are compared at equal
mixture. Friction, oil, road load, trip and cycle change after the map.

Spark: 10 deg fixed + 25 deg centrifugal (V35 II workshop manual). The rpm span
of the centrifugal part is taken from the Mk1 manual's 34 deg at 5,000-5,500 rpm.
CA50 = span(rpm, load) - advance, never earlier than 8 deg ATDC (best phasing).
span = D (rpm/8100)^0.2 + E (1 - load); D and E are ASSUMED and varied.

Run: guzzi_rank_improvements.py [n_worlds]. Writes out/guzzi_rank.json."""
import sys, os, json, pickle, copy, math
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "studies"))
from bsfcmodel import Vehicle, load_yaml
from bsfcmodel.cv import make_engine
from bsfcmodel.analysis import sync_ambient
from bsfcmodel.thermal import Thermal
from bsfcmodel.cycle import cycle_warmup, load_cycle
from guzzi_real_world import load

TRIMS = (0.88, 1.0, 1.1, 1.2, 1.32)
CA = (8.0, 15.0, 22.0, 30.0)
CA_KEY = ("base", "ca15", "ca22", "ca30")
OILS = {"20W-50": (160.0, 18.5), "10W-50": (118.0, 18.0), "10W-40": (95.0, 14.4)}   # typical datasheet cSt at 40/100 C
P_V35, P_V50 = 24 / 13, 23 / 14
FIELDS = ("imep", "fuel", "pmax", "p_im", "q_wall")
SWEEP = ("imep", "fuel", "pmax", "p_im", "q_wall")
MAPS = None

# the middle case: oil film, warm-up, road load as in the engine and bike files
NOM = dict(phi=1.2, flat=0, gas="base", fric=1.0, oil_plus=0.0, tau=8.5, trip=29.0, choke=3.0, amb=15.0,
           cda=0.50, crr=0.018, mass=267.0, cycle="WMTC 3-2", margin=0.85, floor=2500,
           D=43.0, E=12.0, adv0=2000.0, adv1=5250.0, spark="stock", grade="20W-50",
           primary=P_V35, film=25.0, ua=1.0, speed=1.0, valves=None,
           # gearbox and bevel: load losses, drag multiplier, warm-up multiplier, ambient at which
           # the cases reach 40 C, coldest film, tooth-friction exponent, oils; flat = old constant loss
           load_g=0.025, load_b=0.02, drag=1.0, gtau=1.0, case_amb=15.0, gfilm=10.0, mesh=0.05,
           oil_g="80W-90", oil_b="85W-140", heat_g=1.0, heat_b=1.0, flat_eta=None)
# sizes: (low, middle, high) of what the change could achieve; ASSUMED unless noted
CANDS = {
    "Ignition with load sensing":      ("spark_fix", (0.5, 0.8, 1.0)),   # share of the timing error removed
    "Faster centrifugal curve":        ("recurve", (3500, 3000, 2500)),  # rpm at which all 25 deg is in
    "V50 primary gears (12% taller)":  ("primary", (P_V50,) * 3),
    "Leaner mixture":                  ("lean", (0.05,) * 3),
    "Less drag (top box off)":         ("cda", (0.03, 0.06, 0.10)),
    "Blank off some cooling fins":     ("ua", (0.15, 0.25, 0.40)),
    "Choke off in half the time":      ("choke", (0.5,) * 3),
    "Thinner oil (10W-40)":            ("grade", ("10W-40",) * 3),
    "75W-90 in gearbox and bevel":     ("gear_oils", (("75W-90", "75W-90"),) * 3),
    "75W-90 in gearbox only":          ("gear_oils", (("75W-90", None),) * 3),
    "75W-90 in bevel only":            ("gear_oils", ((None, "75W-90"),) * 3),
    "80W-90 in bevel only":            ("gear_oils", ((None, "80W-90"),) * 3),
    "Tyre pressures up":               ("crr", (0.03, 0.056, 0.10)),     # 1.4% per psi (TRB SR 286): 2, 4, 7 psi
    "10 kg off":                       ("mass", (5, 10, 15)),
    "Inlet closes 15 deg earlier":     ("valves", ("ic35",) * 3),
    "Inlet closes 15 deg later":       ("valves", ("ic65",) * 3),
    "Overlap cut by 20 deg":           ("valves", ("ovl",) * 3),
    "Exhaust opens 10 deg later":      ("valves", ("eo43",) * 3),
    "Cheap changes together":          ("bundle", (("Thinner oil (10W-40)", "Less drag (top box off)", "Tyre pressures up",
                                                   "Choke off in half the time", "Faster centrifugal curve",
                                                   "75W-90 in gearbox only"),) * 3),   # each at its middle size
    "Reference: ride 7% slower":       ("speed", (0.93,) * 3),
    "Reference: change up at 3,000":   ("floor", (3000,) * 3),
    "Reference: change up at 3,500":   ("floor", (3500,) * 3),
    "Reference: 10 N brake drag":      ("brake", (10.0,) * 3),
}


def apply(w, name, size):
    w = dict(w); kind = CANDS[name][0]
    if kind == "spark_fix": w["spark"] = size
    elif kind == "recurve": w["adv1"] = min(size, w["adv1"]); w["adv0"] = min(1500.0, w["adv0"])
    elif kind == "lean": w["lean"] = size
    elif kind in ("cda", "crr"): w[kind] *= 1 - size
    elif kind == "ua": w["ua"] = 1 - size
    elif kind == "choke": w["choke"] *= size
    elif kind == "bundle":
        for c in size: w = apply(w, c, CANDS[c][1][1])
    elif kind == "gear_oils":
        # less drag also means less heat, so the cases run a little cooler and
        # give some of the gain back (up to 15% of the rise if all their heat is their own)
        new = (size[0] or w["oil_g"], size[1] or w["oil_b"])
        w["heat_g"], w["heat_b"] = (0.85 if a != b else 1.0 for a, b in zip(new, (w["oil_g"], w["oil_b"])))
        w["oil_g"], w["oil_b"] = new
    elif kind == "mass": w["mass"] -= size
    elif kind == "brake": w["crr"] += size / (w["mass"] * 9.81)
    else: w[kind] = size
    return w


def at_phi(key, target):
    """All fields of one hardware variant at a target mixture on the (rpm, slide) grid."""
    ph = np.array([MAPS[key, t].phi for t in TRIMS])
    out = {}
    k = np.clip((ph[1:-1] <= target).sum(0), 0, len(TRIMS) - 2)
    g = lambda a, i: np.take_along_axis(a, i[None], 0)[0]
    x = np.clip((target - g(ph, k)) / np.maximum(g(ph, k + 1) - g(ph, k), 1e-6), -0.5, 1.5)
    for f in FIELDS:
        a = np.array([getattr(MAPS[key, t], f) for t in TRIMS])
        out[f] = g(a, k) + x * (g(a, k + 1) - g(a, k))
    return out


def fuel_map(w):
    ref = MAPS["base", 1.0]
    # mixture level: the carb's own pattern (50 mph point 1.10 at trim 1) or uniform
    target = np.full_like(ref.phi, w["phi"]) if w["flat"] else ref.phi * w["phi"] / 1.10
    if w.get("lean"):
        target = np.maximum(target * (1 - w["lean"]), np.minimum(target, 1.0))   # not leaned past stoichiometric
    key = w["valves"] or w["gas"]
    fl = at_phi(key, target)
    # combustion phasing: change in IMEP and wall heat relative to 8 deg, from the base engine
    n = ref.rpms[:, None]
    adv = 10.0 + 25.0 * np.clip((n - w["adv0"]) / max(w["adv1"] - w["adv0"], 1.0), 0.0, 1.0)
    load = np.clip(fl["imep"] / 10e5, 0.0, 1.0)
    ca = np.clip(w["D"] * (n / 8100.0) ** 0.2 + w["E"] * (1 - load) - adv, 8.0, 30.0)
    if w["spark"] != "stock":
        ca = 8.0 + (ca - 8.0) * (1 - w["spark"])
    lev = [at_phi(k, target) for k in CA_KEY]
    j = np.clip(np.searchsorted(CA, ca, side="right") - 1, 0, 2)
    x = (ca - np.take(CA, j)) / (np.take(CA, j + 1) - np.take(CA, j))
    for f in ("imep", "q_wall", "pmax"):
        a = np.array([l[f] for l in lev]); g = lambda i: np.take_along_axis(a, i[None], 0)[0]
        fl[f] = fl[f] + (g(j) + x * (g(j + 1) - g(j)) - a[0])
    m = copy.copy(ref)
    for f in FIELDS: setattr(m, f, fl[f])
    m.phi, m.ca50 = target, ca
    m.fuel_closed = m.fuel[:, 0]
    # idle: same mixture level, from the sweep at the nearest trims
    tr = np.clip(w["phi"] / 1.10 * (1 - w.get("lean", 0.0)), TRIMS[0], TRIMS[-1])
    i = min(max(int(np.searchsorted(TRIMS, tr)) - 1, 0), len(TRIMS) - 2)
    y = (tr - TRIMS[i]) / (TRIMS[i + 1] - TRIMS[i])
    # idle keeps the static advance whatever the ignition: CA50 about 30 deg
    a, b = MAPS["ca30", TRIMS[i]].idle_sweep, MAPS["ca30", TRIMS[i + 1]].idle_sweep
    m.idle_sweep = [{f: p[f] + y * (q[f] - p[f]) for f in SWEEP} for p, q in zip(a, b)]
    return m


def mpg(w, n_steps=5, detail=False):
    d = load("guzzi_v35_cvk30.yaml")
    e = make_engine(d); e.cal["fric_scale"] = w["fric"]
    b = load_yaml(os.path.join(ROOT, "engines/bike_guzzi_v35.yaml"))
    b.update(mass_kg=w["mass"] - 85, rider_kg=85, cda_m2=w["cda"], crr=w["crr"], primary=w["primary"])
    if w["flat_eta"]:
        b.update(driveline=None, drivetrain_eff=w["flat_eta"])
    else:
        dl = b["driveline"]; dl.update(drag_scale=w["drag"], film_min_C=w["gfilm"], mesh_exp=w["mesh"], ref_ambient_C=w["case_amb"])
        for x, k in (("gearbox", "g"), ("bevel", "b")):
            y = dl[x]; y["load_loss"] = w["load_" + k]; y["tau_min"] *= w["gtau"]; y["oil"] = w["oil_" + k]
            y["case_C"] = w["case_amb"] + (y["case_C"] - w["case_amb"]) * w["heat_" + k]
    v = Vehicle(b)
    e.t_amb = 273.15 + w["amb"]; sync_ambient(e, v)
    c = copy.deepcopy(d["cooling"]); c["nu40_cSt"], c["nu100_cSt"] = OILS[w["grade"]]
    th = Thermal(c); rd = c["reading"]
    th.c["oil_fraction"] = (rd["sump_C"] + w["oil_plus"] - rd["ambient_C"]) / (rd["metal_C"] - rd["ambient_C"])
    th.UA0 = MAPS["UA0"] * w["ua"]
    # same metal, less cooling: hotter in the end, no quicker at the start
    th.c["warmup"].update(tau_min=w["tau"] / w["ua"], trip_km=w["trip"], choke_min=w["choke"], film_min_C=w["film"])
    m = fuel_map(w); m.min_rpm = w["floor"]
    if w["cycle"] == "rural":                      # WMTC part 2 alone: rural roads
        tr, wt = load_cycle("WMTC 3-2"); tr, wt = {2: tr[2]}, {2: 1.0}
    elif w["cycle"].startswith("steady"):          # "steady 50": level road at that mph
        tr, wt = {1: np.full(60, float(w["cycle"].split()[1]) * 1.609344)}, None
    else:
        tr, wt = load_cycle(w["cycle"])
    tr = {p: x * w["speed"] for p, x in tr.items()}
    r = cycle_warmup(e, v, th, tr, wt, m, n_steps=n_steps, margin=w["margin"])
    if detail: return r, m, e, v, th
    return r["mpg"]


def draw(rng):
    u = rng.uniform
    return dict(NOM, phi=u(1.05, 1.35), flat=int(rng.integers(2)), gas=str(rng.choice(["base", "cht", "cd"])),
                fric=u(0.6, 1.2), oil_plus=u(0, 20), tau=u(5, 12), trip=math.exp(u(math.log(8), math.log(80))),
                choke=u(1, 6), film=u(25, 50), amb=u(5, 22), cda=u(0.40, 0.60), crr=u(0.012, 0.024), mass=u(255, 290),
                load_g=u(0.015, 0.04), load_b=u(0.01, 0.03), drag=math.exp(u(math.log(0.5), math.log(2))),
                gtau=math.exp(u(math.log(0.5), math.log(2))), case_amb=u(5, 22), gfilm=u(0, 20), mesh=u(0.05, 0.22),
                oil_b=str(rng.choice(["85W-140", "80W-90"])),
                cycle=str(rng.choice(["WMTC 3-2", "rural", "WLTC 3b", "UDDS", "steady 50"])),
                margin=u(0.6, 0.85), D=u(37, 47), E=u(0, 20), adv0=u(1500, 2500), adv1=u(4500, 5500),
                grade=str(rng.choice(["20W-50", "10W-50"])))


def gains(w, sizes):
    b = mpg(w); out = {"_mpg": b}
    for c in CANDS:
        ww = apply(w, c, sizes[c])
        if CANDS[c][0] == "valves":               # valve maps exist for the plain gas model only
            out[c] = 100 * (mpg(ww) / mpg(dict(w, gas="base")) - 1)
        else:
            out[c] = 100 * (mpg(ww) / b - 1)
    return out


def init(path):
    global MAPS
    with open(path, "rb") as f: MAPS = pickle.load(f)


def world(seed):
    rng = np.random.default_rng(seed); w = draw(rng)
    sizes = {c: (rng.triangular(*sorted(s)) if isinstance(s[1], (int, float)) and s[0] != s[2] else s[1])
             for c, (k, s) in CANDS.items()}
    return dict(world=w, sizes=sizes, gain=gains(w, sizes))


def nominal(ch):
    """One change of assumption at the middle sizes; the gear-step scatter is
    averaged out over change-up floors 2,420 to 2,580 rpm."""
    fs = (-80, 0, 80)
    def avg(w): return float(np.mean([mpg(dict(w, floor=w["floor"] + f)) for f in fs]))
    w = dict(NOM, **ch); b = avg(w); out = {"_mpg": b}
    for c, (k, s) in CANDS.items():
        ref = avg(dict(w, gas="base")) if k == "valves" and w["gas"] != "base" else b
        out[c] = 100 * (avg(apply(w, c, s[1])) / ref - 1)
    return out


CASES = {"middle case": {}, "10% rich": dict(phi=1.1), "30% rich": dict(phi=1.3), "uniform mixture": dict(flat=1),
         "friction -40%": dict(fric=0.6), "breathing up": dict(gas="cd"), "wall heat +30%": dict(gas="cht"),
         "oil 15 C hotter": dict(oil_plus=15.0), "5 C air": dict(amb=5.0), "20 C air": dict(amb=20.0),
         "trip 10 km": dict(trip=10.0), "trip 10 km, 5 C air": dict(trip=10.0, amb=5.0), "trip 80 km": dict(trip=80.0), "warm-up 5 min": dict(tau=5.0),
         "oil film above 40 C": dict(film=40.0),
         "CdA 0.40": dict(cda=0.40), "CdA 0.60": dict(cda=0.60), "rural only": dict(cycle="rural"),
         "town (UDDS)": dict(cycle="UDDS"), "WLTC": dict(cycle="WLTC 3b"),
         "steady 30 mph": dict(cycle="steady 30"), "steady 50 mph": dict(cycle="steady 50"), "steady 60 mph": dict(cycle="steady 60"), "burn suits stock spark": dict(E=0.0, D=39.0),
         "slow light-load burn": dict(E=20.0), "10W-50 oil now": dict(grade="10W-50"),
         "old flat 10% loss": dict(flat_eta=0.90), "gear drag halved": dict(drag=0.5), "gear drag doubled": dict(drag=2.0),
         "gear load loss low": dict(load_g=0.015, load_b=0.01), "gear load loss high": dict(load_g=0.04, load_b=0.03),
         "cases 40 C at 9 C air": dict(case_amb=9.0), "cases 40 C at 22 C air": dict(case_amb=22.0),
         "gear warm-up twice as slow": dict(gtau=2.0), "tooth friction rises more with thin oil": dict(mesh=0.22),
         "80W-90 in bevel now": dict(oil_b="80W-90")}

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    path = os.path.join(ROOT, "out", "rank_maps.pkl")
    with ProcessPoolExecutor(4, initializer=init, initargs=(path,)) as ex:
        cs = dict(zip(CASES, ex.map(nominal, CASES.values())))
        ws = list(ex.map(world, range(n), chunksize=2))
    with open(os.path.join(ROOT, "out", "guzzi_rank.json"), "w") as f:
        json.dump(dict(cases=cs, worlds=ws), f, indent=1, default=float)
    print("Gain in mpg, %".ljust(32) + "".join(f"{c[:9]:>10s}" for c in cs))
    for c in ["_mpg"] + list(CANDS):
        print(f"{c:32s}" + "".join(f"{x[c]:10.1f}" for x in cs.values()))
    G = {c: np.array([x["gain"][c] for x in ws]) for c in CANDS}
    print(f"\n{n} random combinations: 10th, 50th, 90th percentile; share above 3%")
    for c in sorted(CANDS, key=lambda c: -np.median(G[c])):
        p = np.percentile(G[c], (10, 50, 90))
        print(f"{c:32s}{p[0]:7.1f}{p[1]:7.1f}{p[2]:7.1f}{100 * np.mean(G[c] > 3):7.0f}%")
