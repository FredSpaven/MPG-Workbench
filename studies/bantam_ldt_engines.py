"""Bantam LDT engines: steady-speed mpg, two-strokes against four-strokes.

All engines go in the same bike (102 kg + 85 kg rider) on a common top gear,
so the differences are the engines' own. Fuel lost out of the exhaust port is
the big two-stroke unknown, so each two-stroke runs at a low, middle and high
loss. Four-strokes run at a high, middle and low friction level.
Run from the repo root: python studies/bantam_ldt_engines.py
"""
import copy
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bsfcmodel.engine import Engine
from bsfcmodel.io import load_yaml
from bsfcmodel.vehicle import Vehicle

ENG = os.path.join(os.path.dirname(__file__), "..", "engines")
MPH = (30, 40, 45)
TOP = 7.5            # overall top gear, D7 Trail Bronc
SPREAD = {"bantam_d7": 3.13, "bantam_d7_ldt2017": 3.13, "bantam_b100": 3.13,
          "yamaha_ybr125": 3.02}      # first over top gear, where published
# scavenging: fraction displaced cleanly, fraction then short-circuited
# Trapping of 0.75 to 0.85 is possible "under good conditions" (UNIDO report on small
# two-strokes, 16282), so 0.15 lost is the best case. Perfect mixing is not used as the
# worst: it leaves the D7 at 4 hp, well short of the published 7.4.
LOSS = {"high loss": (0.2, 0.30), "middle": (0.4, 0.20), "low loss": (0.6, 0.15)}
FRICTION = {"high friction": 1.3, "middle": 1.0, "low friction": 0.7}
TWO = ("bantam_d7", "bantam_d7_ldt2017", "bantam_b100")
FOUR = ("yamaha_ybr125", "triumph_t20b", "sunbeam_b2", "bsa_c10")


def load(name):
    return load_yaml(os.path.join(ENG, name + ".yaml"))


def climb_ratio(veh, torque):
    """Overall first gear for a steady 1 in 3 climb at peak torque (5% rolling
    resistance off road, both ASSUMED)."""
    a = math.atan(1 / 3)
    force = veh.mass * 9.81 * (math.sin(a) + 0.05 * math.cos(a))
    return force * veh.circ / (2 * math.pi) / veh.eta / torque


def report(name, case, e, veh, note=""):
    rows = e.full_load(range(2000, 8001, 250))
    tq = max(rows, key=lambda r: r["torque"])
    pw = max(rows, key=lambda r: r["power"])
    cells = []
    for m in MPH:
        r = veh.cruise(e, m, 1)
        if not r["ok"]:
            cells.append("        -      ")
            continue
        p = e.solve_torque(r["rpm"], r["torque"])
        cells.append(f"{r['mpg']:4.0f} " + (f"(te{p['trapping_eff']:.2f} xr{p['xres']:.2f})"
                                            if "trapping_eff" in p else f"(bsfc {r['bsfc']:.0f})"))
    first = climb_ratio(veh, tq["torque"])
    own = ""
    if name in SPREAD:
        top = first / SPREAD[name]
        r = Vehicle(dict(veh.d, overall_ratios=[top])).cruise(e, 40, 1)
        own = f", top {top:.1f}, 40 mph {r['mpg']:.0f} mpg" if r["ok"] else f", top {top:.1f}, cannot hold 40"
    return (f"{name:18s}{case:14s}{e.vd * 1e6:4.0f} cc {tq['torque']:5.1f} Nm @{tq['rpm']} "
          f"{pw['power'] / 745.7:4.1f} hp @{pw['rpm']}  " + "  ".join(cells) + f"  climb first {first:.1f}" + own + "  " + note)


def run(job):
    name, case = job
    veh = Vehicle(dict(load("bike_bantam_ldt"), overall_ratios=[TOP]))
    d = copy.deepcopy(load(name))
    if name in TWO:
        pd, sc = LOSS[case]
        d["ports"].update(displacement_frac=pd, short_circuit=sc)
        return report(name, case, Engine(d), veh)
    e = Engine(d)
    e.cal["fric_scale"] = FRICTION[case]
    note = "not fitted: no trustworthy power figure"
    if "target" in d:
        ok, x = e.calibrate(d["target"]["power_kw"], d["target"]["rpm"], "cd_scale", 0.4, 2.5)
        note = f"{'fitted' if ok else 'FIT AT LIMIT'}, valve flow x{x:.2f}"
    return report(name, case, e, veh, note)


def main():
    from multiprocessing import Pool
    jobs = [(n, c) for n in TWO for c in LOSS] + [(n, c) for n in FOUR for c in FRICTION]
    print("mpg (imperial) at", MPH, "mph, top gear", TOP)
    with Pool() as pool:
        print("\n".join(pool.map(run, jobs)))


if __name__ == "__main__":
    main()
