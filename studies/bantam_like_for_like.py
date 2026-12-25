"""Bantam LDT engines on matched inputs: does the order hold?

A  as filed: each carb type's own mixture, simple friction formula
B  the same mixture for all, simple friction
C  the same mixture, and the Guzzi's friction model on cool oil for the
   four-strokes. The two-strokes keep the simple formula: the Guzzi model
   describes plain bearings and valve gear, which they do not have.
D  stacked against the four-strokes: C at a richer mixture with 30% more
   friction, while the two-strokes keep the lean mixture, the least fuel loss,
   30% less wall heat loss and 30% less friction.
Run from the repo root: python studies/bantam_like_for_like.py
"""
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from bantam_ldt_engines import FOUR, LOSS, TOP, TWO, load
from bsfcmodel.engine import Engine
from bsfcmodel.oil import walther
from bsfcmodel.vehicle import Vehicle

OIL_C = 70               # ASSUMED bearing oil: Dave's Guzzi sump read 58 C on a 9 C day
NU = walther(160, 18.5)(OIL_C)   # 20W-50, as in the Guzzi file


def guzzi_friction(d):
    """Sandoval-Heywood with journals scaled from the V35 by bore (ASSUMED)."""
    k = d["bore_mm"] / 66.0
    n = d["n_cyl"]
    return dict(model="sandoval_heywood", geometry=dict(
        main_d=37.5 * k, main_l=16.5 * k, n_main=2, rod_d=35.0 * k, rod_l=14.5 * k,
        n_rod_bearings=n, cam_bearings=2, n_valves=2 * n, lift=d["valves"]["inlet_lift_mm"],
        valvetrain="sohc_rocker" if "YBR" in d["name"] else "ohv", follower="flat", aux_scale=0.6))


def build(name, loss=None, phi=None, sh=False, fric=1.0, cht=1.0):
    d = copy.deepcopy(load(name))
    if loss:
        d["ports"].update(displacement_frac=loss[0], short_circuit=loss[1])
    if sh:
        d["friction"] = guzzi_friction(d)
    e = Engine(d)
    if phi:
        e.carb.phi = lambda *a: phi
    if sh:
        e.oil_nu_cSt = NU
    e.cal.update(fric_scale=fric, cht=cht)
    fit = ""
    if d["cycle"] == "4s" and "target" in d:
        ok, x = e.calibrate(d["target"]["power_kw"], d["target"]["rpm"], "cd_scale", 0.4, 2.5)
        fit = "" if ok else " FIT AT LIMIT"
    return e, fit


def cell(args):
    name, kw = args
    e, fit = build(name, **kw)
    r = Vehicle(dict(load("bike_bantam_ldt"), overall_ratios=[TOP])).cruise(e, 40, 1)
    hp = max(p["power"] for p in e.full_load(range(4000, 8001, 500))) / 745.7
    if not r["ok"]:
        return f"  -  ({hp:.1f} hp){fit}"
    p = e.solve_torque(r["rpm"], r["torque"])
    return f"{r['mpg']:4.0f} (phi {r['phi']:.2f}, fmep {p['fmep'] / 1e5:.2f} bar, {r['bsfc']:.0f} g/kWh, {hp:.1f} hp){fit}"


def main():
    from multiprocessing import Pool
    jobs = []
    for n in TWO:
        for c, l in LOSS.items():
            jobs += [((n, "A " + c), (n, dict(loss=l))), ((n, "B " + c), (n, dict(loss=l, phi=1.1)))]
        jobs.append(((n, "D"), (n, dict(loss=LOSS["low loss"], phi=1.1, cht=0.7, fric=0.7))))
    for n in FOUR:
        jobs += [((n, "A"), (n, {})), ((n, "B"), (n, dict(phi=1.1))),
                 ((n, "C"), (n, dict(phi=1.1, sh=True))),
                 ((n, "D"), (n, dict(phi=1.3, sh=True, fric=1.3)))]
    print(f"mpg (imperial) at 40 mph, top gear {TOP}; oil {OIL_C} C, {NU:.0f} cSt")
    with Pool() as pool:
        for (n, c), out in zip([j[0] for j in jobs], pool.map(cell, [j[1] for j in jobs])):
            print(f"{n:18s}{c:12s}{out}")


if __name__ == "__main__":
    main()
