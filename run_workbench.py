"""MPG Workbench command-line runner (the GUI comes later).

Usage: mpg-workbench [engine.yaml] [bike.yaml] [--gpx route.gpx]
Any .gpx file in the routes/ folder is also run.
Defaults to the stock Moto Guzzi V35 II on twin VHB 26 carbs.
Prints the full-throttle curve, steady top-gear cruise and the WMTC result,
and writes them to CSV files next to the executable.
"""
import os
import sys
import csv
import tempfile

# numba needs a writable cache directory when frozen into an .exe
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "mpg-workbench-cache"))

BASE = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from bsfcmodel import Engine, Vehicle, load_yaml          # noqa: E402
from bsfcmodel.cycle import FuelMap, wmtc, load_trace     # noqa: E402
from bsfcmodel.analysis import calibrate_all, sync_ambient  # noqa: E402
from bsfcmodel.thermal import Thermal                     # noqa: E402
from bsfcmodel.cycle import wmtc_thermal, thermal_maps, cycle_thermal, CYCLES, load_cycle, drive_cycle  # noqa: E402
from bsfcmodel.route import load_gpx, run_route, route_thermal  # noqa: E402
import glob                                               # noqa: E402


def main(argv):
    gpx = []
    if "--gpx" in argv:
        i = argv.index("--gpx"); gpx.append(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
    eng_path = argv[1] if len(argv) > 1 else os.path.join(BASE, "engines", "guzzi_v35_vhb26.yaml")
    bike_path = argv[2] if len(argv) > 2 else os.path.join(BASE, "engines", "bike_guzzi_v35.yaml")
    out_dir = os.path.join(os.path.dirname(os.path.abspath(sys.executable if getattr(sys, "frozen", False) else __file__)), "out")
    os.makedirs(out_dir, exist_ok=True)
    d = load_yaml(eng_path)
    e = Engine(d)
    v = Vehicle(load_yaml(bike_path))
    sync_ambient(e, v)
    tgt = d.get("target")
    if e.cmode:
        print("Calibrating the carb, about half a minute ...")
        c = calibrate_all(e, v)
        if c["power_fit_ok"] is None:
            wp = e.point(tgt["rpm"], 1.0, iters=6)["power"]
            print(f"Power not fitted (valve-flow scale {c['cd_scale']:.2f}): model gives {wp / 745.7:.1f} hp "
                  f"at {tgt['rpm']} rpm against the claimed {tgt['power_kw'] / 0.7457:.1f} hp")
        else:
            print(f"Calibrated to {tgt['power_kw']} kW @ {tgt['rpm']} rpm: valve-flow scale {c['cd_scale']:.2f} "
                  f"({'ok' if c['power_fit_ok'] else 'OUT OF RANGE'})")
        print(f"Carb anchors (assumed): idle phi {c['idle_phi']:.2f}, 50 mph cruise phi {c['cruise_phi']:.2f}, "
              f"WOT phi {c['wot_phi']:.2f}")
    elif tgt and e.d.get("calibrate_power", True):
        ok, x = e.calibrate(tgt["power_kw"], tgt["rpm"])
        print(f"Calibrated to {tgt['power_kw']} kW @ {tgt['rpm']} rpm: cht = {x:.3f} ({'ok' if ok else 'OUT OF RANGE'})")
    th = None
    if "cooling" in d and e.cmode:
        th = Thermal(d["cooling"])
        sz = th.prepare(e, v)
        rd = th.c["reading"]
        if rd:
            warm_C = rd["metal_C"]
            print(f"Cooling set from the IR readings: metal {rd['metal_C']:.0f} C, sump {rd['sump_C']:.0f} C "
                  f"at {rd['ambient_C']:.0f} C ambient")
        else:
            warm_C = 150.0
            dc = th.c["design"]
            print(f"Cooling sized so the metal reaches {th.c['metal_limit_C']:.0f} C on a {100 * dc['grade']:.0f}% climb "
                  f"at {dc['speed_kmh']:.0f} km/h in gear {dc['gear']}, two-up, {dc['ambient_C']:.0f} C "
                  f"(oil {sz['design_oil_C']:.0f} C)")
        th.apply(e, warm_C)   # full-throttle curve shown at a typical warm state
    print(f"\n{e.name}\n{v.name}\nAmbient {e.t_amb - 273.15:.0f} C\n")

    full = [e.point(n) for n in range(2000, 9501, 500)]
    print("Full throttle (WOT)")
    print(" rpm   torque Nm   power hp   BSFC g/kWh   phi")
    for r in full:
        print(f"{r['rpm']:5.0f}   {r['torque']:8.1f}   {r['power'] / 745.7:8.1f}   {r['bsfc']:10.0f}   {r['phi']:4.2f}")

    mr = d.get("riding", {}).get("min_rpm", 0)
    print(f"\nSteady cruise, highest gear at or above {mr:.0f} rpm (part throttle)")
    print(" mph  gear   rpm   BSFC g/kWh   phi   mpg (imp)")
    cruise = [th.cruise(e, v, m) if th else v.cruise(e, m) for m in (30, 40, 50, 60, 70)]
    for c in cruise:
        if c.get("ok"):
            temps = f"   metal {c['metal_C']:4.0f} C  oil {c['oil_C']:4.0f} C" if th else ""
            print(f"{c['mph']:4.0f}  {c['gear']:4d}  {c['rpm']:5.0f}   {c['bsfc']:10.0f}   {c['phi']:4.2f}  {c['mpg']:8.1f}{temps}")
        else:
            print(f"{c['mph']:4.0f}  {c['gear']:4d}  {c['rpm']:5.0f}   cannot hold this speed in this gear")

    tr = load_trace(os.path.join(BASE, "data", "wmtc_class3-2.csv"))
    tm = None
    if th:
        tm = thermal_maps(e, th)
        w = wmtc_thermal(e, v, th, tr, tm=tm)
        th.apply(e, warm_C)
    else:
        w = wmtc(FuelMap(e), v, tr)
    fm = FuelMap(e)
    print(f"\nWMTC class 3-2 (weighted 25/50/25); fixed shift rule, min {mr:.0f} rpm")
    for p, x in w["parts"].items():
        gt = " ".join(f"{t:.0f}" for t in x["gear_time_s"])
        temps = f"  metal {x['metal_C']:.0f} C, oil {x['oil_C']:.0f} C" if "metal_C" in x else ""
        print(f"  part {p}: {x['km']:5.2f} km  {x['l100km']:5.2f} l/100 km  {x['mpg']:6.1f} mpg   s in N,1-5: {gt}{temps}")
    if th and th.c["warmup"]:
        wu = th.c["warmup"]
        print(f"  from a cold start over {wu['trip_km']:.0f} km, choke included, "
              f"plus {100 * th.c['transient_fuel']:.0f}% for transients")
    print(f"  weighted: {w['l100km']:.2f} l/100 km, {w['mpg']:.1f} mpg (imp); {w['shifts']} gear changes")

    print("\nOther drive cycles (same bike and rules; flywheel inertia and 0.5 s shifts included)")
    print(" cycle         km    l/100 km    mpg   source")
    for name, c in CYCLES.items():
        trc, wts = load_cycle(name)
        r = cycle_thermal(e, v, th, trc, wts, tm=tm) if th else drive_cycle(fm, v, name)
        km = sum(x["km"] for x in r["parts"].values())
        print(f" {name:11s} {km:5.1f}   {r['l100km']:8.2f}  {r['mpg']:6.1f}   {c['note']}")

    routes = gpx + sorted(glob.glob(os.path.join(os.path.dirname(out_dir), "routes", "*.gpx")))
    if routes:
        print("\nLogged routes (GPX, with road grade)")
        print(" route                         km   climb m   mpg")
    for path in routes:
        try:
            rt = load_gpx(path)
        except Exception as ex:   # a bad file should not stop the run
            print(f" {os.path.basename(path)}: could not read ({ex})"); continue
        r = route_thermal(e, v, th, rt, tm=tm) if th else run_route(fm, v, rt)
        warn = f"   {len(rt['gaps'])} gaps over 30 s" if rt["gaps"] else ""
        print(f" {os.path.basename(path)[:28]:28s} {rt['km']:6.1f}   {rt['climb_m']:6.0f}  {r['mpg']:6.1f}{warn}")
    if e.cmode:
        if fm.lean_points:
            print(f"\nLEAN BOUNDARY: {len(fm.lean_points)} map points leaner than phi 1.00 (rpm, slide, phi):")
            for p_ in fm.lean_points[:20]:
                print(f"  {p_[0]:5.0f}  {p_[1]:4.2f}  {p_[2]:4.2f}")
        else:
            print("\nNo map point with positive torque is leaner than phi 1.00.")

    with open(os.path.join(out_dir, "full_load.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["rpm", "torque_Nm", "power_kW", "bsfc_g_kWh"])
        for r in full:
            wr.writerow([r["rpm"], round(r["torque"], 2), round(r["power"] / 1000, 3), round(r["bsfc"], 1)])
    print(f"\nCSV written to {out_dir}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    finally:
        # the .exe pauses itself; run.bat has its own pause
        if getattr(sys, "frozen", False) and len(sys.argv) == 1:
            input("\nPress Enter to close.")
