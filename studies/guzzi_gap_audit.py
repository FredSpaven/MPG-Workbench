"""Gap audit for the stock V35 II: where does part-load fuel go, and which
assumption, pushed to a plausible bound, moves MPG most?

One suspect at a time from the baseline. Carb anchors (phi) are refitted for
each variant (they are mixture assumptions, not jetting); the cooling fins are
sized once on the baseline and kept. Nothing is tuned to a target MPG.
Writes out/guzzi_gap_audit.json."""
import sys, os, json, copy, math
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from bsfcmodel import Engine, Vehicle, load_yaml
from bsfcmodel.analysis import calibrate_all, sync_ambient
from bsfcmodel.thermal import Thermal
from bsfcmodel.cycle import thermal_maps, cycle_thermal, load_cycle
from bsfcmodel import kernels as K
from bsfcmodel.vehicle import RHO_FUEL, KM_PER_MILE, L_PER_IMP_GAL

D0 = load_yaml(os.path.join(ROOT, "engines/guzzi_v35_vhb26.yaml"))
for _k in ("reading", "warmup", "transient_fuel", "inner_wall_rise_C"):
    D0["cooling"].pop(_k, None)   # the audit stays on the warmed-up, design-case cooling
B0 = load_yaml(os.path.join(ROOT, "engines/bike_guzzi_v35.yaml"))
SPEEDS = (30, 50, 70)
WMTC, WW = load_cycle("WMTC 3-2")
GEOM = dict(main_d=44.0, main_l=16.5, n_main=2, rod_d=39.0, rod_l=14.5, n_rod_bearings=2,
            cam_bearings=2, n_valves=4, lift=7.25, valvetrain="ohv", follower="flat")
NU_REF = 10.6   # cSt, Sandoval's 10W-30 at 90 C


def eta_bound(phi):            # lower bound: only the stoichiometric share of the fuel releases heat
    return 0.96 * min(1.0, 1.0 / phi)


def setup(d, b, th=None):
    e = Engine(d); v = Vehicle(b); sync_ambient(e, v)
    calibrate_all(e, v)
    if th is None:
        th = Thermal(d["cooling"]); th.prepare(e, v)
    return e, v, th


def breakdown(e, v, th, mph):
    c = th.cruise(e, v, mph)
    r = e.solve_torque(c["rpm"], c["torque"])
    n = r["rpm"]; k = e.vd * n / 120.0
    fuelW = r["fuel"] * K.LHV
    eta = K.eta_comb(r["phi"])
    gross = (r["imep"] + r["pmep"]) * k
    out = {"fuel": fuelW, "unburnt (rich)": fuelW * (1 - eta), "heat to walls": r["q_wall"],
           "exhaust": fuelW * eta - r["q_wall"] - gross, "pumping": r["pmep"] * k,
           "friction": r["fmep"] * k, "brake": r["bmep"] * k}
    return dict(mph=mph, rpm=n, gear=c["gear"], bmep_bar=r["bmep"] / 1e5, phi=r["phi"],
                bsfc=r["bsfc"], mpg=c["mpg"], metal_C=c["metal_C"], oil_C=c["oil_C"],
                pmep_bar=r["pmep"] / 1e5, fmep_bar=r["fmep"] / 1e5,
                share={kk: 100 * x / fuelW for kk, x in out.items() if kk != "fuel"},
                p_ratio=r["p_im"] / e.p_amb, xres=r["xres"])


def evaluate(d=D0, b=B0, th0=None, fuel_factor=None, label=""):
    e, v, th = setup(d, b, th0)
    cr = {}
    for m in SPEEDS:
        c = th.cruise(e, v, m)
        f = 1.0
        if fuel_factor:
            r = e.solve_torque(c["rpm"], c["torque"]); f = fuel_factor(r["phi"])
        cr[m] = c["mpg"] / f
    tm = thermal_maps(e, th)
    if fuel_factor:
        for fm in tm["maps"]:
            fm.fuel = fm.fuel * np.vectorize(fuel_factor)(fm.phi)
            fm.fuel_closed = fm.fuel[:, 0]
            fm.idle_fuel *= fuel_factor(e.carb.idle_phi)
    w = cycle_thermal(e, v, th, WMTC, WW, tm=tm)
    print(f"  {label:44s} " + " ".join(f"{cr[m]:6.1f}" for m in SPEEDS) + f"   WMTC {w['mpg']:6.1f}", flush=True)
    return dict(cruise=cr, wmtc=w["mpg"]), e, v, th


def ccv_penalty(e, v, th, mph, sigma=4.0):
    """Cycle-to-cycle variation: mean of the cycle over a normal spread of
    CA50 (sigma deg) at the cruise slide, against the nominal cycle.
    Returns the fuel factor at equal brake torque (gross work basis)."""
    c = th.cruise(e, v, mph)
    r0 = e.solve_torque(c["rpm"], c["torque"])
    base_ca = e.d["combustion"].get("ca50_atdc", 8.0)
    xs = np.array([-2, -1, 0, 1, 2]) * sigma
    w = np.exp(-0.5 * (xs / sigma) ** 2); w /= w.sum()
    gi = []
    for dx in xs:
        e.d["combustion"]["ca50_atdc"] = base_ca + dx
        r = e.point(c["rpm"], e.slide)
        gi.append(r["imep"] + r["pmep"])
    e.d["combustion"]["ca50_atdc"] = base_ca
    g0 = r0["imep"] + r0["pmep"]
    return g0 / float(np.dot(w, gi))


def main():
    res = {}
    print("Baseline breakdown (% of fuel energy)")
    base, e0, v0, th0 = evaluate(label="Baseline")
    rows = [breakdown(e0, v0, th0, m) for m in SPEEDS]
    for r in rows:
        print(f"  {r['mph']} mph gear {r['gear']} {r['rpm']:.0f} rpm bmep {r['bmep_bar']:.2f} bar phi {r['phi']:.2f} "
              f"BSFC {r['bsfc']:.0f}  pmep {r['pmep_bar']:.2f}  fmep {r['fmep_bar']:.2f}  pi/pa {r['p_ratio']:.2f}  xres {r['xres']:.3f}")
        print("     " + "  ".join(f"{k} {x:.1f}" for k, x in r["share"].items()))
    res["baseline"] = dict(base, breakdown=rows)

    # Friction model comparison at the cruise points (same pressures)
    from bsfcmodel.friction import components
    from bsfcmodel.thermal import walther
    nu = walther(D0["cooling"]["nu40_cSt"], D0["cooling"]["nu100_cSt"])
    fr = []
    for r in rows:
        g = dict(GEOM, B=66.0, S=50.6, n_cyl=2, cr=D0["cr"])
        comp = components(g, r["rpm"], r["p_ratio"], nu(r["oil_C"]) / NU_REF)
        fr.append(dict(mph=r["mph"], rpm=r["rpm"], chen_flynn_kPa=100 * r["fmep_bar"],
                       sh_kPa=sum(comp.values()), components=comp))
        print(f"  friction {r['mph']} mph: Chen-Flynn {100 * r['fmep_bar']:.0f} kPa, Sandoval-Heywood {sum(comp.values()):.0f} kPa "
              f"(oil {r['oil_C']:.0f} C, nu ratio {nu(r['oil_C']) / NU_REF:.2f})")
    res["friction_compare"] = fr

    def dd(**kw):
        d = copy.deepcopy(D0)
        for path, x in kw.items():
            node = d; keys = path.split("__")
            for kk in keys[:-1]:
                node = node[kk]
            node[keys[-1]] = x
        return d

    sh = dict(model="sandoval_heywood", geometry=GEOM, visc_ratio=1.0)
    # Sandoval-Heywood with 20W-50 at its reference temperature: viscous terms scale with the grade
    sh50 = dict(sh, visc_ratio=nu(D0["cooling"]["ref_oil_C"]) / NU_REF)
    variants = [
        ("Combustion eff. when rich: 0.96/phi bound", dict(fuel_factor=lambda p: K.eta_comb(p) / eta_bound(p))),
        ("Cruise mixture phi 1.10 -> 1.20", dict(d=dd(carb__circuits__cruise_phi=1.20))),
        ("Burn duration +33% (45 -> 60 deg)", dict(d=dd(combustion__burn_deg=60))),
        ("Ignition retarded: CA50 8 -> 14 ATDC", dict(d=dd(combustion__ca50_atdc=14))),
        ("Friction: Sandoval-Heywood, 10W-30 ref", dict(d=dd(friction=sh))),
        ("Friction: Sandoval-Heywood, 20W-50", dict(d=dd(friction=sh50))),
        ("Friction: Chen-Flynn x1.3", dict(d=dd(calibration__fric_scale=1.3))),
        ("Heat transfer x1.3", dict(d=dd(calibration__cht=1.3))),
        ("Transmission loss: flat 15%", dict(b=dict(B0, driveline=None, drivetrain_eff=0.85))),
        ("Road load: CdA 0.50 -> 0.60", dict(b=dict(B0, cda_m2=0.60))),
        ("Road load: Crr 0.018 -> 0.022", dict(b=dict(B0, crr=0.022))),
    ]
    print("\nOne at a time (mpg at 30/50/70 mph, WMTC)")
    res["variants"] = {}
    for name, kw in variants:
        r, *_ = evaluate(th0=th0, label=name, **kw)
        r["delta_pct"] = dict({m: 100 * (r["cruise"][m] / base["cruise"][m] - 1) for m in SPEEDS},
                              wmtc=100 * (r["wmtc"] / base["wmtc"] - 1))
        res["variants"][name] = r
    # cycle-to-cycle variation, cruise only
    f = {m: ccv_penalty(e0, v0, th0, m) for m in SPEEDS}
    print("  CCV sigma 4 deg CA50: fuel factor " + " ".join(f"{m} mph {f[m]:.3f}" for m in SPEEDS))
    res["ccv_factor"] = f
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "out", "guzzi_gap_audit.json"), "w"), indent=1, default=float)
    print("\nDeltas vs baseline (%):")
    for n, r in res["variants"].items():
        dl = r["delta_pct"]
        print(f"  {n:44s} " + " ".join(f"{dl[m]:+6.1f}" for m in SPEEDS) + f"   WMTC {dl['wmtc']:+6.1f}")


if __name__ == "__main__":
    main()
