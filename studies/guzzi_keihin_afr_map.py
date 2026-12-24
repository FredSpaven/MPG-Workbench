"""Keihin CVK30 mixture map in AFR (phi on the same scale) over rpm and
linear twist-grip, three ways:
  A  constant-mixture needle, no air bleeds (what the MPG figures use)
  B  Dave's measured needle, air bleeds, arched slide, with the fitted
     needle-flow and full-throttle fuel factors
  C  as B but with both factors set to 1 (raw prediction; pilot outlet still
     fitted to idle, since the pilot screw area is unknown)
Writes out/guzzi_keihin_afr_map.png and .json; --plot-only re-plots."""
import sys, os, json
from concurrent.futures import ProcessPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
from bsfcmodel import Vehicle, load_yaml
from bsfcmodel.cv import EngineCV
from bsfcmodel.analysis import calibrate_all, sync_ambient
from bsfcmodel.vehicle import KM_PER_MILE

AFR_ST = 14.6
RPMS = list(range(1500, 9001, 500))
OPEN = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.23, 0.26, 0.30, 0.35, 0.40,
        0.45, 0.50, 0.575, 0.65, 0.725, 0.80, 0.90, 1.0]
JS = os.path.join(ROOT, "out", "guzzi_keihin_afr_map.json")
CASES = {
    "A": ("Constant-mixture needle, no bleeds (used for MPG)",
          dict(needle_mode="ideal", bleed=False, float_head_mm=3.0, jet_proud_mm=0.0), False),
    "B": ("Measured needle, stepped jet, proud-jet suction, bleeds, arched slide (fitted)", {}, False),
    "C": ("Measured needle, no fitting (raw)", {}, True),
}


def road_load(e, v):
    pts = []
    for n in range(2000, 7001, 250):
        vel = n / 60.0 / v.ratios[-1] * v.circ
        tq = v.road_power(vel) / v.eta / (n * 2 * np.pi / 60.0)
        e.solve_slide(n, tq)
        pts.append((n, e.slide, vel * 3.6 / KM_PER_MILE))
    return pts


def job(key):
    title, upd, raw = CASES[key]
    d = load_yaml(os.path.join(ROOT, "engines/guzzi_v35_cvk30.yaml"))
    d["carb"]["cv"].update(upd)
    e = EngineCV(d); v = Vehicle(load_yaml(os.path.join(ROOT, "engines/bike_guzzi_v35.yaml")))
    sync_ambient(e, v); calibrate_all(e, v)
    cb = e.carb
    fit = dict(needle_flow=cb.needle_flow, main_scale=cb.main_scale, kappa_pilot=cb.kappa_pilot,
               needle_ann_ref_mm2=cb.needle_ann_ref_mm2)
    if raw:
        cb.needle_flow = 1.0; cb.main_scale = 1.0
    cb.fit_needle = False
    phi = np.full((len(OPEN), len(RPMS)), np.nan); tq = phi.copy()
    for j, n in enumerate(RPMS):
        e._phi_last = 1.1
        for i, s in enumerate(OPEN):
            r = e.point(n, s, iters=4)
            phi[i, j] = r["phi"]; tq[i, j] = r["torque"]
    return key, dict(title=title, fit=fit, raw=raw, phi=phi.tolist(), torque=tq.tolist(), road=road_load(e, v))


if "--plot-only" in sys.argv and os.path.exists(JS):
    data = json.load(open(JS))
else:
    with ProcessPoolExecutor(3) as ex:
        data = dict(ex.map(job, list(CASES)))
    os.makedirs(os.path.dirname(JS), exist_ok=True)
    json.dump(data, open(JS, "w"))

# colour scale: phi levels, labelled in AFR as well; diverging about stoichiometric
LEV = [0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 1.4, 1.6, 2.0]
cmap = LinearSegmentedColormap.from_list("div", ["#174f99", "#8fbcf0", "#e8e8e8", "#f0a08f", "#b8322a", "#5c1410"])
cols = [cmap(k) for k in np.interp(LEV[:-1], [0.7, 1.0, 1.2, 1.4, 2.0], [0.0, 0.42, 0.62, 0.8, 1.0])]
from matplotlib.colors import ListedColormap
lc = ListedColormap(cols); lc.set_under("#0b2a55"); lc.set_over("#3a0a07")
norm = BoundaryNorm(LEV, lc.N)
X, Y = np.meshgrid(RPMS, OPEN)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#888"})
fig = plt.figure(figsize=(15.5, 5.0), constrained_layout=True)
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.62])
axs = [fig.add_subplot(gs[0, k]) for k in range(3)]
for ax, key in zip(axs, "ABC"):
    s = data[key]; phi = np.array(s["phi"]); tq = np.array(s["torque"])
    cs = ax.contourf(X, Y, phi, levels=LEV, cmap=lc, norm=norm, extend="both")
    cl = ax.contour(X, Y, phi, levels=[1.0, 1.2], colors=["#111", "#555"], linewidths=[1.3, 0.7])
    ax.clabel(cl, fmt={1.0: "14.6", 1.2: "12.2"}, fontsize=7)
    ax.contourf(X, Y, tq, levels=[-1e9, 0.0], colors="none", hatches=["////"])
    rl = s["road"]
    if key == "C":
        lean = np.nanmax(np.where(tq > 0, phi, np.nan))
        ax.text(5250, 0.6, f"Leaner than AFR 21 everywhere it pulls\n(at the model's floor, phi 0.4 = AFR 36,\nover most of it). No road-load line:\nit can't hold road speed this lean.",
                ha="center", va="center", fontsize=7.5, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#888"))
        rl = []
    ax.plot([p[0] for p in rl], [p[1] for p in rl], color="#111", lw=2, ls="--")
    for want in ((30, 50, 70) if rl else ()):
        p = min(rl, key=lambda q: abs(q[2] - want))
        if abs(p[2] - want) < 3:
            ax.plot(p[0], p[1], "o", ms=5, mfc="white", mec="#111")
            ax.annotate(f"{want} mph", (p[0], p[1]), xytext=(4, 5), textcoords="offset points", fontsize=7.5,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.axvline(2500, color="#333", lw=1, ls=":")
    ax.text(2550, 0.97, "2,500 rpm floor", fontsize=7, va="top", color="#333")
    ticks = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    ax.set_yticks(ticks); ax.set_yticklabels([f"{100 * t:g}" for t in ticks])
    ax.set_ylim(0, 1); ax.set_xlim(RPMS[0], RPMS[-1]); ax.set_xlabel("Engine speed (rpm)")
    f = s["fit"]
    if key == "A":
        note = f"fitted: needle size (cruise), fuel x{f['main_scale']:.2f} (full throttle), pilot (idle)"
    elif key == "B":
        note = f"fitted: needle flow x{f['needle_flow']:.2f} (cruise), fuel x{f['main_scale']:.2f} (full throttle), pilot (idle)"
    else:
        note = "needle flow and fuel x1.00;\npilot outlet fitted (idle)"
    ax.set_title(f"{key}. {s['title']}\n{note}", fontsize=8.5, loc="left")
axs[0].set_ylabel("Twist grip (% of travel, linear cable; butterfly 8-90 deg)")
for ax in axs[1:]:
    ax.set_yticklabels([])
cb = fig.colorbar(cs, ax=axs, shrink=0.92, pad=0.01, ticks=LEV)
cb.ax.set_yticklabels([f"{p:g}  ({AFR_ST / p:.1f})" for p in LEV])
cb.set_label("phi  (AFR in brackets; 14.6 = stoichiometric, lower AFR = richer)")
fig.text(0.0, -0.06, "Same anchors for all: idle phi 1.20, 50 mph cruise 1.10, 8,100 rpm full throttle 1.12 (assumed). Black line: AFR 14.6; grey: 12.2. "
         "Thick dashed: top-gear road load. Hatched: overrun. B and C use Dave's needle profile read 3.2 mm down the stepped jet, nozzle 2.5 mm proud (suction Cp -0.6, OD 5 mm assumed), 7 mm slide gap at the arch top, arch 15.7 x 1.5 mm (from photos), "
         "measured spring, 46 g, bleeds 0.8 mm main air jet (0.6-1.0 by eye), 1.2 mm pilot air jet.\nSteady running only: no accelerator pump, no wall film. "
         "Model output, not measurement. AI input: generated by Claude (Anthropic) from the MPG Workbench model.", fontsize=7, color="#444")
fig.savefig(os.path.join(ROOT, "out", "guzzi_keihin_afr_map.png"), dpi=200, bbox_inches="tight")
for key in "ABC":
    s = data[key]; phi = np.array(s["phi"]); tq = np.array(s["torque"])
    print(key, s["fit"], "road:", [(round(p[2]), round(float(np.interp(p[1], OPEN, phi[:, RPMS.index(p[0])])) if p[0] in RPMS else -1, 2)) for p in s["road"]][::2])
