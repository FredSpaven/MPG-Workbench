"""MPG Workbench command-line runner (the GUI comes later).

Usage: mpg-workbench [engine.yaml] [bike.yaml]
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


def main(argv):
    eng_path = argv[1] if len(argv) > 1 else os.path.join(BASE, "engines", "guzzi_v35_vhb26.yaml")
    bike_path = argv[2] if len(argv) > 2 else os.path.join(BASE, "engines", "bike_guzzi_v35.yaml")
    out_dir = os.path.join(os.path.dirname(os.path.abspath(sys.executable if getattr(sys, "frozen", False) else __file__)), "out")
    os.makedirs(out_dir, exist_ok=True)
    d = load_yaml(eng_path)
    e = Engine(d)
    tgt = d.get("target")
    if tgt:
        ok, x = e.calibrate(tgt["power_kw"], tgt["rpm"])
        print(f"Calibrated to {tgt['power_kw']} kW @ {tgt['rpm']} rpm: cht = {x:.3f} ({'ok' if ok else 'OUT OF RANGE'})")
    v = Vehicle(load_yaml(bike_path))
    print(f"\n{e.name}\n{v.name}\n")

    full = [e.point(n) for n in range(2000, 9501, 500)]
    print("Full throttle (WOT)")
    print(" rpm   torque Nm   power hp   BSFC g/kWh")
    for r in full:
        print(f"{r['rpm']:5.0f}   {r['torque']:8.1f}   {r['power'] / 745.7:8.1f}   {r['bsfc']:10.0f}")

    mr = d.get("riding", {}).get("min_rpm", 0)
    print(f"\nSteady cruise, highest gear at or above {mr:.0f} rpm (part throttle)")
    print(" mph  gear   rpm   BSFC g/kWh   mpg (imp)")
    cruise = [v.cruise(e, m) for m in (30, 40, 50, 60, 70)]
    for c in cruise:
        if c.get("ok"):
            print(f"{c['mph']:4.0f}  {c['gear']:4d}  {c['rpm']:5.0f}   {c['bsfc']:10.0f}   {c['mpg']:8.1f}")
        else:
            print(f"{c['mph']:4.0f}  {c['gear']:4d}  {c['rpm']:5.0f}   cannot hold this speed in this gear")

    w = wmtc(FuelMap(e), v, load_trace(os.path.join(BASE, "data", "wmtc_class3-2.csv")))
    print(f"\nWMTC class 3-2 (weighted 25/50/25); fixed shift rule, min {mr:.0f} rpm")
    for p, x in w["parts"].items():
        gt = " ".join(f"{t:.0f}" for t in x["gear_time_s"])
        print(f"  part {p}: {x['km']:5.2f} km  {x['l100km']:5.2f} l/100 km  {x['mpg']:6.1f} mpg   s in N,1-5: {gt}")
    print(f"  weighted: {w['l100km']:.2f} l/100 km, {w['mpg']:.1f} mpg (imp)")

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
