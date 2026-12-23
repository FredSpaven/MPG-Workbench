"""Keihin CVK30 on the long Y-manifold vs stock twin VHB 26, and the effect
of raising the CV needle 0.5 mm.

Both setups are jetted to the same assumed anchors (idle phi 1.20, 50 mph
top-gear cruise 1.10, WOT at 8,100 rpm 1.12). Thermal model on, 15 C,
fin conductance sized once on the stock engine and shared. Variants keep
their base calibration, so only the named change moves.
Writes out/guzzi_keihin_vs_stock.json and prints tables."""
import sys, os, copy, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bsfcmodel import Engine, Vehicle, load_yaml
from bsfcmodel.cv import EngineCV
from bsfcmodel.analysis import calibrate_all, sync_ambient
from bsfcmodel.thermal import Thermal
from bsfcmodel.cycle import thermal_maps, wmtc_thermal

FAST = "--fast" in sys.argv
MPH = (25, 30, 40, 50, 60, 70)
FIT_KEYS = ("kappa_pilot", "main_scale", "needle_ann_ref_mm2", "needle_d0_mm", "needle_flow")

b = load_yaml(os.path.join(ROOT, "engines/bike_guzzi_v35.yaml"))
d_vhb = load_yaml(os.path.join(ROOT, "engines/guzzi_v35_vhb26.yaml"))
d_cv = load_yaml(os.path.join(ROOT, "engines/guzzi_v35_cvk30.yaml"))
d_sy = load_yaml(os.path.join(ROOT, "engines/guzzi_v35_vhb26_y.yaml"))
NO_NEEDLE = "--no-needle" in sys.argv


def setup(cls, d):
    e = cls(d); v = Vehicle(b); sync_ambient(e, v)
    cal = calibrate_all(e, v)
    return e, v, cal


def wot(e):
    rows = [e.point(n, 1.0, iters=6) for n in range(2000, 9001, 500)]
    pk = max(rows, key=lambda r: r["power"]); tq = max(rows, key=lambda r: r["torque"])
    return dict(peak_hp=pk["power"] / 745.7, peak_hp_rpm=pk["rpm"], peak_nm=tq["torque"],
                peak_nm_rpm=tq["rpm"],
                curve=[dict(rpm=r["rpm"], nm=r["torque"], hp=r["power"] / 745.7, phi=r["phi"]) for r in rows])


def cruise(e, v, th):
    out = {}
    for m in MPH:
        x = th.cruise(e, v, m, 5)                    # top gear, so both setups are compared at the same rpm
        if x.get("ok"):
            r = e.point(x["rpm"], e.slide, iters=6)
            out[m] = dict(mpg=x["mpg"], phi=x["phi"], rpm=x["rpm"], bsfc=x["bsfc"],
                          xres=r["xres"], pmep_bar=r["pmep"] / 1e5, lift_mm=r.get("lift_mm"))
    return out


def cycle(e, v, th, min_rpm=None):
    dd = e.d.setdefault("riding", {})
    saved = dd.get("min_rpm")
    if min_rpm:
        dd["min_rpm"] = min_rpm
    tm = thermal_maps(e, th)
    r = wmtc_thermal(e, v, th, tm=tm)
    dd["min_rpm"] = saved
    return r["mpg"]


res = {}
e0, v0, cal0 = setup(Engine, d_vhb)
wot0 = wot(e0)    # before the thermal model touches the oil state, so both setups compare at the file's fixed viscosity
th = Thermal(d_vhb["cooling"]); th.prepare(e0, v0)
res["stock"] = dict(cal=cal0, wot=wot0, cruise=cruise(e0, v0, th),
                    wmtc_3500=cycle(e0, v0, th))
print("stock done", res["stock"]["wmtc_3500"])

e1, v1, cal1 = setup(EngineCV, d_cv)
FIT1 = {k: getattr(e1.carb, k) for k in FIT_KEYS}
res["keihin"] = dict(cal=cal1, wot=wot(e1), cruise=cruise(e1, v1, th),
                     wmtc_3500=cycle(e1, v1, th, 3500), wmtc_2000=cycle(e1, v1, th, 2000))
print("keihin done", res["keihin"]["wmtc_3500"], res["keihin"]["wmtc_2000"])

e2, v2, cal2 = setup(EngineCV, d_sy)
res["vhb_y"] = dict(cal=cal2, wot=wot(e2), cruise=cruise(e2, v2, th),
                    wmtc_3500=cycle(e2, v2, th, 3500), wmtc_2000=cycle(e2, v2, th, 2000))
print("single VHB on Y done", res["vhb_y"]["wmtc_3500"], res["vhb_y"]["wmtc_2000"])


def variant(base_d, fit, carb_changes, recal=False):
    d = copy.deepcopy(base_d)
    d["carb"]["cv"].update(carb_changes.get("base", {}))
    e, v = EngineCV(d), Vehicle(b); sync_ambient(e, v)
    if recal:
        calibrate_all(e, v)
        fit = {k: getattr(e.carb, k) for k in FIT_KEYS}
    else:
        for k, x in fit.items():
            setattr(e.carb, k, x)
        e.s_idle = e.idle_point(e.d["riding"]["idle_rpm"])["slide"]
    e.carb.fit_needle = False
    base = dict(cruise=cruise(e, v, th), wmtc_2000=None if FAST else cycle(e, v, th, 2000))
    e.carb.needle_raise_mm = 0.5
    e._phi_last = 1.1
    raised = dict(cruise=cruise(e, v, th), wmtc_2000=None if FAST else cycle(e, v, th, 2000))
    return dict(base=base, raised=raised, fit=fit)


JS = os.path.join(ROOT, "out", "guzzi_keihin_vs_stock.json")
if NO_NEEDLE and os.path.exists(JS):
    res["needle"] = json.load(open(JS))["needle"]
else:
  res["needle"] = {
    "measured taper (Dave)": variant(d_cv, FIT1, {}),
    "ideal needle shape (earlier answer)": variant(d_cv, FIT1, {"base": dict(raise_from_taper=False)}),
    "spring 30% softer": variant(d_cv, FIT1, {"base": dict(lift_start_kpa=0.245, lift_full_kpa=0.63)}, recal=True),
    "spring 30% stiffer": variant(d_cv, FIT1, {"base": dict(lift_start_kpa=0.455, lift_full_kpa=1.17)}, recal=True),
}

os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
with open(os.path.join(ROOT, "out", "guzzi_keihin_vs_stock.json"), "w") as f:
    json.dump(res, f, indent=1, default=float)

s, k = res["stock"], res["keihin"]
print(f"\nWOT: stock {s['wot']['peak_hp']:.1f} hp @ {s['wot']['peak_hp_rpm']}, {s['wot']['peak_nm']:.1f} Nm @ {s['wot']['peak_nm_rpm']}")
print(f"     keihin {k['wot']['peak_hp']:.1f} hp @ {k['wot']['peak_hp_rpm']}, {k['wot']['peak_nm']:.1f} Nm @ {k['wot']['peak_nm_rpm']}")
print("\nTop gear  stock mpg (phi)   keihin mpg (phi)   change")
for m in MPH:
    a, c = s["cruise"].get(m), k["cruise"].get(m)
    if a and c:
        print(f"{m:3d} mph   {a['mpg']:6.1f} ({a['phi']:.2f})    {c['mpg']:6.1f} ({c['phi']:.2f})   {100 * (c['mpg'] / a['mpg'] - 1):+5.1f}%")
    elif c:
        print(f"{m:3d} mph     --              {c['mpg']:6.1f} ({c['phi']:.2f})")
print(f"\nWMTC: stock (3,500 rpm rule) {s['wmtc_3500']:.1f}; keihin 3,500 rule {k['wmtc_3500']:.1f}; keihin 2,000 rule {k['wmtc_2000']:.1f}")
print("\nNeedle raised 0.5 mm:")
for name, r in res["needle"].items():
    row = []
    for m in (25, 30, 40, 50, 60, 70):
        a, c = r["base"]["cruise"].get(m), r["raised"]["cruise"].get(m)
        if a and c:
            row.append(f"{m} mph {100 * (c['mpg'] / a['mpg'] - 1):+5.1f}% (phi {a['phi']:.2f}->{c['phi']:.2f})")
    w = ""
    if r["base"]["wmtc_2000"]:
        w = f"  WMTC {100 * (r['raised']['wmtc_2000'] / r['base']['wmtc_2000'] - 1):+5.1f}%"
    print(f"  {name:32s} " + "  ".join(row) + w)
