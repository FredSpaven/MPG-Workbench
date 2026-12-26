"""Bantam LDT engines on WMTC class 2-1, the approval cycle for bikes under
115 km/h (71 mph).

Same bike and top gear for all. Low and high mpg come from mixture (phi 1.1 to
1.3, as in the Guzzi work), friction (four-strokes: Guzzi model or the simple
formula) and fuel lost at the exhaust port (two-strokes).
Includes choke and transient fuel as for the Guzzi. Run from the repo root:
python studies/bantam_drive_cycle.py
"""
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from bantam_ldt_engines import FOUR, LOSS, TOP, TWO, load
from bantam_like_for_like import build
from bsfcmodel.cycle import FuelMap, load_cycle, run_cycle, _combine, _mpg
from bsfcmodel.oil import walther
from bsfcmodel.vehicle import Vehicle

BANTAM_3 = [3.129, 1.68, 1.0]                 # D7 Trail Bronc: 23.47, 12.60, 7.50
BANTAM_4 = [2.843, 1.831, 1.301, 1.0]         # D14/4 workshop manual
YBR_5 = [r / 0.875 for r in (2.643, 1.778, 1.316, 1.045, 0.875)]   # 2005 service manual
# Cub, Sunbeam and C10 four-speed ratios not found: the Bantam four-speed stands in
BOX = {n: BANTAM_3 for n in TWO} | {n: BANTAM_4 for n in FOUR} | {"yamaha_ybr125": YBR_5}

# ASSUMED: 18-mile trip at the cycle's 36 km/h, warming as Dave's Guzzi does (8.5 min
# time constant to 70 C), averages about 60 C oil; choke 3 min at +30%, fading; +2% transients
OIL_C = 60
CHOKE = 1 + 0.5 * 0.30 * 3 / 48
TRANSIENT = 1.02
RIDING = dict(min_rpm=2500, idle_rpm=1200, first_gear_min_rpm=2000, launch_rpm=2500)   # ASSUMED


def bike(name, top=TOP, **change):
    d = dict(load("bike_bantam_ldt"), j_engine_kgm2=0.01, j_wheels_kgm2=0.7,   # ASSUMED
             overall_ratios=[top * r for r in BOX[name]])
    return Vehicle(dict(d, **change))


def cycle(job):
    name, kw, veh_kw, cyc = job
    e, fit = build(name, **kw)
    e.d["riding"] = RIDING
    if kw.get("sh"):
        e.oil_nu_cSt = walther(160, 18.5)(OIL_C)
    fm = FuelMap(e, rpms=list(range(1000, 9001, 500)))
    trace, w = load_cycle(cyc)
    r = _combine({p: run_cycle(fm, bike(name, **veh_kw), t) for p, t in trace.items()}, w)
    short = sum(x["missed_s"] for x in r["parts"].values())
    return _mpg(r["l100km"] * CHOKE * TRANSIENT), short


def main():
    from multiprocessing import Pool
    jobs, keys = [], []

    def add(key, name, veh_kw=None, cyc="WMTC 2-1", **kw):
        keys.append(key); jobs.append((name, kw, veh_kw or {}, cyc))

    for n in TWO:
        for phi in (1.1, 1.2, 1.3):
            for c, l in LOSS.items():
                add((n, phi, c), n, loss=l, phi=phi)
    for n in FOUR:
        for phi in (1.1, 1.2, 1.3):
            for sh in (False, True):
                add((n, phi, "Guzzi friction" if sh else "simple friction"), n, phi=phi, sh=sh)
    # credibility check: the YBR125 as sold (120 kg wet, own 9.56 top gear)
    for phi in (1.1, 1.2, 1.3):
        for sh in (False, True):
            add(("YBR125 as sold", phi, "Guzzi friction" if sh else "simple friction"),
                "yamaha_ybr125", dict(top=9.56, mass_kg=120), phi=phi, sh=sh)
    with Pool() as pool:
        res = dict(zip(keys, pool.map(cycle, jobs)))
    print("mpg (imperial) on WMTC 2-1; (s) = seconds short of power out of 1,200")
    for n in list(TWO) + list(FOUR) + ["YBR125 as sold"]:
        rows = {k: v for k, v in res.items() if k[0] == n}
        print(f"\n{n}: {min(v[0] for v in rows.values()):.0f} to {max(v[0] for v in rows.values()):.0f}")
        for c in dict.fromkeys(k[2] for k in rows):
            print(f"  {c:16s}" + "  ".join(f"phi {k[1]}: {v[0]:4.0f} ({v[1]})" for k, v in rows.items() if k[2] == c))


if __name__ == "__main__":
    main()
