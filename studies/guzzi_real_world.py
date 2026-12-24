"""Stock twin VHB 26 and Keihin CVK30 with cool oil, warm-up, choke, the
oxygen-limited rich mixture and the flat transient allowance, at three
mixture levels.

Both setups are jetted to the same assumed anchors (idle phi 1.20, 50 mph
1.10, WOT 1.12), then the whole carb is richened by a fuel trim so the 50 mph
point lands near phi 1.1, 1.2 and 1.3. Nothing is fitted to a road MPG.
The Keihin uses the constant-mixture needle without air bleeds, as in the
22 December runs: the measured needle still needs a large flow scale.
Writes out/guzzi_real_world.json and prints tables."""
import sys, os, json
from concurrent.futures import ProcessPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bsfcmodel import Vehicle, load_yaml
from bsfcmodel.cv import make_engine
from bsfcmodel.analysis import calibrate_all, sync_ambient
from bsfcmodel.thermal import Thermal
from bsfcmodel.cycle import thermal_maps, cycle_warmup, cycle_thermal, load_cycle

PHIS = (1.1, 1.2, 1.3)
SPEEDS = (30, 50, 70)
WMTC, WW = load_cycle("WMTC 3-2")


def load(name):
    d = load_yaml(os.path.join(ROOT, "engines", name))
    if "cv" in d["carb"]:
        d["carb"]["cv"].update(needle_mode="ideal", bleed=False, float_head_mm=3.0, jet_proud_mm=0.0)
    return d


def build(d):
    e = make_engine(d); v = Vehicle(load_yaml(os.path.join(ROOT, "engines/bike_guzzi_v35.yaml")))
    sync_ambient(e, v)
    calibrate_all(e, v)
    return e, v


def shared_cooling(cooling=None):
    """Fins set on the stock engine and used for both setups."""
    d = load("guzzi_v35_vhb26.yaml")
    e, v = build(d)
    th = Thermal(cooling or d["cooling"])
    th.prepare(e, v)
    return e, v, th


def wmtc(e, v, th, fm, min_rpm, warm=True):
    fm.min_rpm = min_rpm
    return cycle_warmup(e, v, th, WMTC, WW, fm, warm=warm)


def run(job):
    name, rpms = job
    e0, v0, th = shared_cooling()
    stock = name == "guzzi_v35_vhb26.yaml"
    e, v = (e0, v0) if stock else build(load(name))
    out = {"UA0": th.UA0, "oil_fraction": th.c["oil_fraction"], "mix": {}}
    th.apply(e, 150.0)
    out["wot_hp"] = max(e.point(n, 1.0, iters=6)["power"] for n in range(7000, 9001, 250)) / 745.7
    for phi in PHIS:
        e.carb.trim = phi / PHIS[0]
        e._phi_last = phi
        th.apply(e, th.c["reading"]["metal_C"])
        fm = thermal_maps(e, th)["base"]
        row = {"cruise": {}, "wmtc": {}}
        for m in SPEEDS:
            c = th.cruise(e, v, m, 5)
            if c.get("ok"):
                row["cruise"][m] = dict(mpg=c["mpg"], phi=c["phi"], oil_C=c["oil_C"])
        for n in rpms:
            r = wmtc(e, v, th, fm, n)
            row["wmtc"][n] = dict(mpg=r["mpg"], oil_C=[p["oil_C"] for p in r["parts"].values()],
                                  oil_mean_C=[p["oil_mean_C"] for p in r["parts"].values()],
                                  trip_min=r["parts"][1]["trip_min"])
        if phi == PHIS[0]:
            t = th.c["transient_fuel"]
            th.c["transient_fuel"] = 0.0
            out["steps"] = dict(cool_oil=wmtc(e, v, th, fm, rpms[0], warm=False)["mpg"],
                                warm_up=wmtc(e, v, th, fm, rpms[0])["mpg"])
            th.c["transient_fuel"] = t
            f = th.c["oil_fraction"]                       # bearing oil 15 C hotter than the sump
            rd = th.c["reading"]
            th.c["oil_fraction"] = (rd["sump_C"] + 15 - rd["ambient_C"]) / (rd["metal_C"] - rd["ambient_C"])
            out["oil_plus_15"] = wmtc(e, v, th, fm, rpms[0])["mpg"]
            th.c["oil_fraction"] = f
        out["mix"][phi] = row
    return name, out


def warm_model(_):
    """The rich-mixture correction alone, on the earlier design-case cooling."""
    d = load("guzzi_v35_vhb26.yaml")
    c = {k: x for k, x in d["cooling"].items()
         if k not in ("reading", "warmup", "transient_fuel", "inner_wall_rise_C")}
    e, v, th = shared_cooling(c)
    return "warm_model", cycle_thermal(e, v, th, WMTC, WW)["mpg"]


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        a = ex.submit(run, ("guzzi_v35_vhb26.yaml", (3500, 3000)))
        b = ex.submit(run, ("guzzi_v35_cvk30.yaml", (3500, 2500, 2000)))
        c = ex.submit(warm_model, None)
        res = {"stock": a.result()[1], "keihin": b.result()[1], "stock_warm_model": c.result()[1]}
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    with open(os.path.join(ROOT, "out", "guzzi_real_world.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    s, k = res["stock"], res["keihin"]
    print(f"Fins {s['UA0']:.2f} W/K, oil fraction {s['oil_fraction']:.2f}; WOT hp stock {s['wot_hp']:.1f}, Keihin {k['wot_hp']:.1f}")
    print(f"Stock steps at phi 1.1: rich correction only {res['stock_warm_model']:.1f}; + cool oil {s['steps']['cool_oil']:.1f}; "
          f"+ warm-up and choke {s['steps']['warm_up']:.1f}; + transients {s['mix'][1.1]['wmtc'][3500]['mpg']:.1f}")
    print(f"Oil 15 C hotter at the bearings: stock {s['oil_plus_15']:.1f}, Keihin {k['oil_plus_15']:.1f}")
    print("\n phi   stock 3,500   3,000   Keihin 3,500   2,500   2,000   WMTC mpg")
    for p in PHIS:
        w = k["mix"][p]["wmtc"]
        print(f" {p:.1f}   {s['mix'][p]['wmtc'][3500]['mpg']:8.1f}   {s['mix'][p]['wmtc'][3000]['mpg']:7.1f}   {w[3500]['mpg']:10.1f}   {w[2500]['mpg']:7.1f} {w[2000]['mpg']:7.1f}")
    print("\nTop-gear cruise, warm: mpg (phi, oil C)")
    for n, r in (("stock", s), ("Keihin", k)):
        for p in PHIS:
            print(f" {n:7s}{p:.1f}  " + "  ".join(f"{m} mph {x['mpg']:5.1f} ({x['phi']:.2f}, {x['oil_C']:.0f})"
                                                for m, x in r["mix"][p]["cruise"].items()))
