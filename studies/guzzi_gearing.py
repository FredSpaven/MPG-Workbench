"""Gearing study: stock V35 primary (13/24) vs the V50 primary (14/23), and a
sweep of the primary ratio to find the best-MPG overall gearing, for three
setups:
  stock twin VHB 26, 3,500 rpm minimum (Dave's riding limit)
  single VHB 26 on the long Y-manifold, 2,500 rpm minimum (Dave: use 2,500 for
      either carb on the Y, for a fair comparison)
  Keihin CVK30 on the Y-manifold, 2,500 rpm minimum
Each setup is calibrated once at stock gearing (jetting is hardware: it does
not move when the gears change), the thermal model is sized once on the stock
engine and shared, and only the ratios change. A primary change scales every
gear by the same factor; gearbox and bevel are unchanged (V35/V50 manual).
Steady speeds use the highest gear at or above the setup's minimum rpm.
Writes out/guzzi_gearing.json and prints tables."""
import sys, os, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bsfcmodel import Engine, Vehicle, load_yaml
from bsfcmodel.cv import EngineCV
from bsfcmodel.analysis import calibrate_all, sync_ambient
from bsfcmodel.thermal import Thermal
from bsfcmodel.cycle import thermal_maps, wmtc_thermal
from bsfcmodel.vehicle import KM_PER_MILE

MPH = (30, 50, 70)
P_STOCK = 24 / 13          # V35 primary, 13/24 (workshop manual V35/V50)
P_V50 = 23 / 14            # V50 primary, 14/23 (same manual)
SWEEP = [P_STOCK * s for s in (1.05, 1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65)] + [P_V50]

b = load_yaml(os.path.join(ROOT, "engines/bike_guzzi_v35.yaml"))
SETUPS = [
    ("stock twin VHB 26 (3,500 min)", Engine, "engines/guzzi_v35_vhb26.yaml", 3500),
    ("single VHB 26 on Y (2,500 min)", EngineCV, "engines/guzzi_v35_vhb26_y.yaml", 2500),
    ("Keihin CVK30 on Y (2,500 min)", EngineCV, "engines/guzzi_v35_cvk30.yaml", 2500),
]


def vehicle(primary):
    d = dict(b); d["primary"] = primary
    return Vehicle(d)


def top_speed(e, v, th):
    """Highest steady speed in top gear on the level, thermal state at 70 mph."""
    th.cruise(e, v, 70, len(v.ratios))
    rows = [e.point(n, 1.0, iters=6) for n in range(4000, 9501, 250)]
    return v.top_speed(rows)


res = {}
th = None
for name, cls, path, min_rpm in SETUPS:
    d = load_yaml(os.path.join(ROOT, path))
    d.setdefault("riding", {})["min_rpm"] = min_rpm
    e = cls(d); v0 = vehicle(P_STOCK); sync_ambient(e, v0)
    calibrate_all(e, v0)
    if th is None:                       # size fins on the stock engine, share
        th = Thermal(d["cooling"]); th.size(e, v0)
    tm = thermal_maps(e, th)
    rows = {}
    for p in SWEEP:
        v = vehicle(p); sync_ambient(e, v)
        w = wmtc_thermal(e, v, th, tm=tm)
        cr = {}
        for m in MPH:
            g = v.cruise_gear(e, m)
            x = th.cruise(e, v, m, g)
            cr[m] = dict(gear=g, rpm=x["rpm"], mpg=x.get("mpg") if x.get("ok") else None)
        miss = sum(x.get("missed_s", 0) for x in w["parts"].values())
        rows[round(p, 4)] = dict(primary=p, top_overall=p * b["gearbox"][-1] * b["final"],
                                 mph_per_1000=1000 / (p * b["gearbox"][-1] * b["final"]) * b["tyre_circ_m"] * 60 / 1000 / KM_PER_MILE,
                                 wmtc=w["mpg"], missed_s=miss, shifts=w["shifts"], cruise=cr)
        print(f"{name:32s} primary {p:.3f}  WMTC {w['mpg']:5.1f}  missed {miss:3d}s  "
              + "  ".join(f"{m}:{cr[m]['mpg'] or float('nan'):5.1f}(g{cr[m]['gear']})" for m in MPH), flush=True)
    vs = top_speed(e, vehicle(P_STOCK), th); vv = top_speed(e, vehicle(P_V50), th)
    res[name] = dict(rows=rows, top_mph_stock=vs, top_mph_v50=vv)
    print(f"  top speed in 5th: stock {vs:.0f} mph, V50 {vv:.0f} mph", flush=True)

os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
with open(os.path.join(ROOT, "out", "guzzi_gearing.json"), "w") as f:
    json.dump(res, f, indent=1, default=float)
