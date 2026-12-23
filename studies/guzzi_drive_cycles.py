"""Drive-cycle comparison for the stock V35 II, with and without transients.
Thermal model on, 15 C ambient. Fuel maps are built once at three metal
temperatures and reused, so each variant is cheap.
Prints a table and writes out/guzzi_drive_cycles.json."""
import sys, os, json, copy
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bsfcmodel import Engine, Vehicle, load_yaml
from bsfcmodel.analysis import calibrate_all, sync_ambient
from bsfcmodel.thermal import Thermal
from bsfcmodel.cycle import CYCLES, load_cycle, thermal_maps, cycle_thermal

d = load_yaml(os.path.join(ROOT, "engines/guzzi_v35_vhb26.yaml"))
b = load_yaml(os.path.join(ROOT, "engines/bike_guzzi_v35.yaml"))
e = Engine(d); v = Vehicle(b); sync_ambient(e, v)
calibrate_all(e, v)
th = Thermal(d["cooling"]); th.prepare(e, v)
tm = thermal_maps(e, th)

VARIANTS = [
    ("Quasi-steady (old)",          b, dict(transients=False)),
    ("Inertia per gear, no shifts", b, dict(shift_s=0.0)),
    ("Inertia + 0.5 s shifts",      b, dict()),
    ("  flywheel J x0.5",           dict(b, j_engine_kgm2=0.5 * b["j_engine_kgm2"]), dict()),
    ("  flywheel J x1.5",           dict(b, j_engine_kgm2=1.5 * b["j_engine_kgm2"]), dict()),
    ("  shifts 1.0 s",              b, dict(shift_s=1.0)),
]
out = {}
for cyc in CYCLES:
    trace, weights = load_cycle(cyc)
    out[cyc] = {}
    for name, bb, kw in VARIANTS:
        r = cycle_thermal(e, Vehicle(bb), th, trace, weights, tm=tm, **kw)
        km = sum(p["km"] for p in r["parts"].values())
        out[cyc][name] = dict(mpg=r["mpg"], l100km=r["l100km"], shifts=r["shifts"],
                              shifts_per_km=r["shifts"] / km,
                              parts={p: dict(mpg=x["mpg"], metal_C=x["metal_C"], shifts=x["shifts"])
                                     for p, x in r["parts"].items()})

names = [n for n, _, _ in VARIANTS]
print(f"{'':30s}" + "".join(f"{c:>12s}" for c in CYCLES))
for n in names:
    row = "".join(f"{out[c][n]['mpg']:12.1f}" for c in CYCLES)
    print(f"{n:30s}{row}")
print(f"{'shifts per km':30s}" + "".join(f"{out[c]['Inertia + 0.5 s shifts']['shifts_per_km']:12.2f}" for c in CYCLES))
base = "Inertia + 0.5 s shifts"
print("\nChange from quasi-steady (%):")
for c in CYCLES:
    q = out[c]["Quasi-steady (old)"]["mpg"]
    print(f"  {c:10s} " + "  ".join(f"{n.strip()}: {100 * (out[c][n]['mpg'] / q - 1):+.1f}" for n in names[1:]))
os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "out", "guzzi_drive_cycles.json"), "w"), indent=1)
