"""Change studies for the stock V35 II on the crank-angle slide-carb model.
The stock setup is calibrated once (assumed carb anchors + 35 CV); every
variant keeps that calibration, so only the named change moves.
Writes out/guzzi_carb_changes.json and prints a table."""
import sys, os, copy, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bsfcmodel import Engine, Vehicle, load_yaml
from bsfcmodel.analysis import calibrate_all
from bsfcmodel.cycle import FuelMap, wmtc

d0 = load_yaml(os.path.join(ROOT, "engines/guzzi_v35_vhb26.yaml"))
b0 = load_yaml(os.path.join(ROOT, "engines/bike_guzzi_v35.yaml"))
v0 = Vehicle(b0)
base = Engine(d0)
cal = calibrate_all(base, v0)
CARB_FIT = {k: getattr(base.carb, k) for k in ("kappa_pilot", "main_scale", "needle_ann_ref_mm2", "needle_d0_mm")}
ENG_CAL = dict(base.cal)
print("calibration", {k: (round(float(x), 4) if isinstance(x, float) else x) for k, x in cal.items()})


def build(d=None, carb=None):
    e = Engine(d or d0)
    e.cal.update(ENG_CAL)
    for k, x in CARB_FIT.items():
        setattr(e.carb, k, x)
    e.carb.fit_needle = False
    for k, x in (carb or {}).items():
        setattr(e.carb, k, x)
    return e


def run(e, b=b0):
    v = Vehicle(b)
    c30, c60 = v.cruise(e, 30), v.cruise(e, 60)
    fm = FuelMap(e)
    w = wmtc(fm, v)
    return dict(mpg30=c30["mpg"], phi30=c30["phi"], mpg60=c60["mpg"], phi60=c60["phi"],
                wmtc=w["mpg"], lean=len([p for p in fm.lean_points if p[0] >= 2500]))


def vd(**kw):
    d = copy.deepcopy(d0); d["valves"].update(kw); return d


cases = [
    ("Main jet 102 -> 98", dict(carb=dict(main_jet=98))),
    ("Main jet 102 -> 106", dict(carb=dict(main_jet=106))),
    ("Needle clip one notch leaner", dict(carb=dict(clip=2))),
    ("Needle clip one notch richer", dict(carb=dict(clip=4))),
    ("Pilot jet 45 -> 40", dict(carb=dict(pilot_jet=40))),
    ("Pilot jet 45 -> 50", dict(carb=dict(pilot_jet=50))),
    ("Cutaway 4 -> 3 mm (richer)", dict(carb=dict(cutaway_mm=3.0))),
    ("Cutaway 4 -> 5 mm (leaner)", dict(carb=dict(cutaway_mm=5.0))),
    ("All fuel 5% less (trim)", dict(carb=dict(trim=0.95))),
    ("Gearing 10% taller (input pair)", dict(bike=dict(b0, primary=b0["primary"] * 0.9))),
    ("Gearing 20% taller (input pair)", dict(bike=dict(b0, primary=b0["primary"] * 0.8))),
    ("Early IC (35 ABDC)", dict(d=vd(ic_abdc=35))),
    ("Late IC (70 ABDC)", dict(d=vd(ic_abdc=70))),
    ("Less overlap (IO 10, EC 7)", dict(d=vd(io_btdc=10, ec_atdc=7))),
    ("More overlap (IO 26, EC 23)", dict(d=vd(io_btdc=26, ec_atdc=23))),
]

res = {"calibration": {k: float(x) if isinstance(x, (int, float)) else x for k, x in cal.items() if x is not None}}
r0 = run(build()); res["baseline"] = r0
print(f"{'Baseline':34s} 30mph {r0['mpg30']:6.1f} (phi {r0['phi30']:.2f})  60mph {r0['mpg60']:6.1f} (phi {r0['phi60']:.2f})  WMTC {r0['wmtc']:6.1f}  lean pts {r0['lean']}")
res["cases"] = {}
for name, kw in cases:
    r = run(build(kw.get("d"), kw.get("carb")), kw.get("bike", b0))
    dlt = {k: 100 * (r[k] / r0[k] - 1) for k in ("mpg30", "mpg60", "wmtc")}
    res["cases"][name] = dict(r, delta_pct=dlt)
    print(f"{name:34s} 30mph {dlt['mpg30']:+5.1f}% (phi {r['phi30']:.2f})  60mph {dlt['mpg60']:+5.1f}% (phi {r['phi60']:.2f})  WMTC {dlt['wmtc']:+5.1f}%  lean pts {r['lean']}")
os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
with open(os.path.join(ROOT, "out", "guzzi_carb_changes.json"), "w") as f:
    json.dump(res, f, indent=1, default=float)
