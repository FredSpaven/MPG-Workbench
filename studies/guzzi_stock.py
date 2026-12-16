"""Blind estimates and change studies for the Guzzi V35 Mk2 on stock VHB 26 carbs.
Writes out/guzzi_stock_results.json and PNG plots."""
import sys, os, json, copy, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bsfcmodel import Engine, Vehicle, load_yaml
from bsfcmodel.io import _merge
from bsfcmodel.analysis import dyno, bsfc_map, cruise_table, plot_bsfc_map, CRUISE_MPH

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out")
os.makedirs(OUT, exist_ok=True)

# LEGACY: this study uses the earlier table carb (phi by load band), kept for
# comparison. The crank-angle circuit carb studies are in guzzi_carb_changes.py.
def _table_carb(d):
    d = dict(d)
    d["carb"] = {"type": "dellorto_vhb", "bore_mm": 26, "n_cyl_fed": 1, "duty": 0.35}
    d["intake"] = {"runner_len_mm": 320, "runner_d_mm": 28, "loss_k": 1.0}
    d.pop("calibration", None)
    return d
base_d = _table_carb(load_yaml(os.path.join(ROOT, "engines/guzzi_v35_vhb26.yaml")))
bike_d = load_yaml(os.path.join(ROOT, "engines/bike_guzzi_v35.yaml"))
TARGET = base_d["target"]


def engine(d, cal=None, phi_offset=0.0):
    e = Engine(d)
    if cal is None:
        e.calibrate(TARGET["power_kw"], TARGET["rpm"])
    else:
        e.cal.update(cal)
    e.carb.phi_offset = phi_offset
    return e


def mpgs(e, bike=bike_d):
    v = Vehicle(bike)
    rows = cruise_table(e, v)
    return {r["mph"]: (round(r["mpg"], 1) if r.get("ok") else None) for r in rows}, rows


def peak(e):
    rows = dyno(e, list(range(2500, 10001, 250)))
    pk = max(rows, key=lambda r: r["power"])
    tq = max(rows, key=lambda r: r["torque"])
    return rows, dict(peak_hp=round(pk["power"] / 745.7, 1), peak_hp_rpm=pk["rpm"],
                      peak_nm=round(tq["torque"], 1), peak_nm_rpm=tq["rpm"])


res = {}
# ---------------------------------------------------------------- baseline
e0 = engine(base_d)
cal0 = dict(e0.cal)
full0, pk0 = peak(e0)
m0, rows0 = mpgs(e0)
v0 = Vehicle(bike_d)
res["baseline"] = dict(cal=cal0, peak=pk0, mpg=m0, top_speed_mph=round(v0.top_speed(full0), 1),
                       cruise=[{k: (round(float(x), 3) if isinstance(x, (int, float)) else x) for k, x in r.items()} for r in rows0])
print("baseline", pk0, m0)

# ---------------------------------------------------------------- uncertainty of the blind estimate
sens = {}
def run_unc(name, d=None, bike=None, phi_offset=0.0, recal=True):
    e = engine(d or base_d, None if recal else cal0, phi_offset)
    m, _ = mpgs(e, bike or bike_d)
    sens[name] = m
    print("unc", name, m)

for nm, path, val in [("inlet valve 28 mm", ("valves", "inlet_d_mm"), 28.0),
                      ("inlet valve 32 mm", ("valves", "inlet_d_mm"), 32.0),
                      ("lift 6.5 mm", ("valves", "inlet_lift_mm"), 6.5),
                      ("lift 8.5 mm", ("valves", "inlet_lift_mm"), 8.5),
                      ("CR 10.1", ("cr",), 10.1),
                      ("CR 10.8", ("cr",), 10.8)]:
    d = copy.deepcopy(base_d)
    if len(path) == 1:
        d[path[0]] = val
    else:
        d[path[0]][path[1]] = val
    run_unc(nm, d)
for nm, a in [("friction -30%", 0.7), ("friction +30%", 1.3)]:
    d = copy.deepcopy(base_d)
    for k in ("A", "C"):
        d["friction"][k] *= a
    # hold the calibration: refitting would let the heat-transfer knob absorb
    # the friction change and hide its effect (Inner Critic, 2026-12-16)
    run_unc(nm, d, recal=False)
for nm, cda in [("CdA 0.40", 0.40), ("CdA 0.60", 0.60)]:
    b = dict(bike_d); b["cda_m2"] = cda
    run_unc(nm, bike=b, recal=False)
for nm, po in [("mixture 5% leaner", -0.05), ("mixture 5% richer", 0.05)]:
    run_unc(nm, phi_offset=po, recal=False)

GROUP = {"inlet valve 28 mm": "Inlet valve size", "inlet valve 32 mm": "Inlet valve size",
         "lift 6.5 mm": "Valve lift", "lift 8.5 mm": "Valve lift", "CR 10.1": "Compression ratio",
         "CR 10.8": "Compression ratio", "friction -30%": "Friction", "friction +30%": "Friction",
         "CdA 0.40": "Drag area (CdA)", "CdA 0.60": "Drag area (CdA)",
         "mixture 5% leaner": "Cruise mixture", "mixture 5% richer": "Cruise mixture"}
MODEL_FORM = 0.10   # model-structure error at part load (survey estimate)
band = {}
for mph in CRUISE_MPH:
    b = m0[mph]
    if b is None:
        continue
    # pair up low/high runs per factor, take the larger deviation
    pairs = {}
    for nm, m in sens.items():
        key = GROUP[nm]
        dev = abs((m[mph] or b) - b) / b
        pairs[key] = max(pairs.get(key, 0.0), dev)
    tot = math.sqrt(sum(v * v for v in pairs.values()) + MODEL_FORM ** 2)
    band[mph] = dict(mpg=b, low=round(b * (1 - tot), 0), high=round(b * (1 + tot), 0),
                     pct=round(100 * tot, 0), factors={k: round(100 * v, 1) for k, v in pairs.items()})
res["uncertainty"] = band
res["sensitivity_runs"] = sens

# ---------------------------------------------------------------- change studies (same calibration)
studies = {}
def study(name, group, d=None, bike=None, phi_offset=0.0, carb=None):
    e = engine(d or base_d, cal0, phi_offset)
    if carb:
        for k, v in carb.items():
            setattr(e.carb, k, v)
    e._wot_cache.clear()
    full, pk = peak(e)
    m, rows = mpgs(e, bike or bike_d)
    veh = Vehicle(bike or bike_d)
    dm = {mph: (round(100 * (m[mph] / m0[mph] - 1), 1) if m[mph] and m0[mph] else None) for mph in m}
    studies[name] = dict(group=group, peak=pk, mpg=m, delta_pct=dm,
                         top_speed_mph=round(veh.top_speed(full), 1))
    print("study", name, pk, dm)
    return full

def with_valves(**kw):
    d = copy.deepcopy(base_d)
    d["valves"].update(kw)
    return d

# gearing
for nm, f in [("Top gear 10% taller", 0.9), ("Top gear 15% taller", 0.85), ("Top gear 20% taller", 0.8), ("Top gear 10% shorter", 1.1)]:
    b = copy.deepcopy(bike_d); b["final"] = bike_d["final"] * f
    study(nm, "Gearing", bike=b)
# mixture
for nm, po in [("Cruise mixture 5% leaner", -0.05), ("Cruise mixture 10% leaner", -0.10), ("Cruise mixture 5% richer (worn needle jet)", 0.05)]:
    study(nm, "Carburation", phi_offset=po)
# carb size / type
study("VHB 24 carbs (Mk1 size)", "Carburation", carb=dict(bore_mm=24))
study("PHBH 28 carbs", "Carburation", carb=dict(type="dellorto_vhb", bore_mm=28))
# valve timing
study("Inlet cam retarded 6 deg (IO 12 BTDC, IC 56 ABDC)", "Valve timing", d=with_valves(io_btdc=12, ic_abdc=56))
study("Inlet cam advanced 6 deg (IO 24 BTDC, IC 44 ABDC)", "Valve timing", d=with_valves(io_btdc=24, ic_abdc=44))
study("Less overlap (IO 10 BTDC, EC 7 ATDC)", "Valve timing", d=with_valves(io_btdc=10, ec_atdc=7))
study("More overlap (IO 26 BTDC, EC 23 ATDC)", "Valve timing", d=with_valves(io_btdc=26, ec_atdc=23))
study("Late inlet closing (IC 70 ABDC)", "Valve timing", d=with_valves(ic_abdc=70))
study("Early inlet closing (IC 35 ABDC)", "Valve timing", d=with_valves(ic_abdc=35))
study("Later exhaust opening (EO 43 BBDC)", "Valve timing", d=with_valves(eo_bbdc=43))
# compression
dcr = copy.deepcopy(base_d); dcr["cr"] = 11.3
study("Compression 11.3:1 (about 0.8 up)", "Compression", d=dcr)
res["studies"] = studies

with open(os.path.join(OUT, "guzzi_stock_results.json"), "w") as f:
    json.dump(res, f, indent=1, default=float)

# ---------------------------------------------------------------- plots
mp = bsfc_map(e0)
fig, ax = plt.subplots(figsize=(8, 5.5))
cs = plot_bsfc_map(ax, mp, full0, rows0)
fig.colorbar(cs, label="BSFC (g/kWh)")
ax.legend(loc="upper left")
ax.set_title("Moto Guzzi V35 Mk2, stock twin VHB 26: BSFC map (model estimate)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "guzzi_stock_bsfc_map.png"), dpi=120)

fig, ax1 = plt.subplots(figsize=(8, 4.5))
ax2 = ax1.twinx()
n = [r["rpm"] for r in full0]
ax1.plot(n, [r["torque"] for r in full0], color="#1f77b4", lw=2, label="Torque")
ax2.plot(n, [r["power"] / 745.7 for r in full0], color="#d62728", lw=2, label="Power")
ax2.plot([TARGET["rpm"]], [TARGET["power_kw"] / 0.7457], "k*", ms=12, label="Calibration point (35 CV @ 8100)")
ax1.set_xlabel("Engine speed (rpm)"); ax1.set_ylabel("Brake torque (Nm)", color="#1f77b4")
ax2.set_ylabel("Brake power (hp)", color="#d62728")
ax1.set_ylim(0, 40); ax2.set_ylim(0, 40)
ax2.legend(loc="lower right"); ax1.grid(alpha=0.3)
ax1.set_title("Moto Guzzi V35 Mk2, stock: estimated full-throttle dyno curve (at the crank)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "guzzi_stock_dyno.png"), dpi=120)
print("done")
