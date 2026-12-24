"""Mixture map: equivalence ratio (phi) over engine speed and throttle
opening, stock twin VHB 26 and Keihin CVK30 side by side on one colour
scale. Writes out/guzzi_mixture_map.png and .json.
Throttle opening is the slide-lift fraction on the VHB and the butterfly
opening fraction on the Keihin, so the two y-axes are not the same twist-grip
position. Both axes are drawn on a square-root scale to spread the small
openings where the bike cruises."""
import sys, os, json, math
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
from bsfcmodel import Engine, Vehicle, load_yaml
from bsfcmodel.cv import EngineCV
from bsfcmodel.analysis import calibrate_all, sync_ambient
from bsfcmodel.vehicle import KM_PER_MILE

RPMS = list(range(1500, 9001, 250))
OPEN = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.115, 0.13, 0.145, 0.16, 0.18,
        0.20, 0.225, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.575, 0.65, 0.725, 0.80, 0.90, 1.0]
LEVELS = [0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 1.4, 1.6, 2.0]
b = load_yaml(os.path.join(ROOT, "engines/bike_guzzi_v35.yaml"))
SETUPS = [("Stock twin Dell'Orto VHB 26", Engine, "guzzi_v35_vhb26.yaml", "slide lift"),
          ("Single VHB 26, long Y-manifold", EngineCV, "guzzi_v35_vhb26_y.yaml", "slide lift"),
          ("Keihin CVK30, long Y-manifold", EngineCV, "guzzi_v35_cvk30.yaml", "butterfly opening")]
# Throttle position = share of twist-grip travel. ASSUMED linear cable on both: the VHB slide
# is lifted directly by the cable; the Keihin butterfly is turned by a constant-radius pulley,
# so plate angle runs linearly from the closed stop (8 deg, ASSUMED) to fully open (90 deg).
THR_CLOSED = 8.0


def grid(e):
    phi = np.full((len(OPEN), len(RPMS)), np.nan); tq = np.full_like(phi, np.nan); bsfc = np.full_like(phi, np.nan)
    for j, n in enumerate(RPMS):
        e._phi_last = 1.1
        for i, s in enumerate(OPEN):
            r = e.point(n, s, iters=4)
            phi[i, j] = r["phi"]; tq[i, j] = r["torque"]; bsfc[i, j] = r["bsfc"]
    return phi, tq, bsfc


def road_load(e, v):
    pts = []
    for n in range(2000, 7001, 250):
        vel = n / 60.0 / v.ratios[-1] * v.circ
        tq = v.engine_power(v.road_power(vel), vel, len(v.ratios)) / (n * 2 * math.pi / 60.0)
        r = e.solve_slide(n, tq)
        pts.append((n, e.slide, vel * 3.6 / KM_PER_MILE, tq))
    return pts


data = {}
JS = os.path.join(ROOT, "out", "guzzi_mixture_map.json")
PLOT_ONLY = "--plot-only" in sys.argv and os.path.exists(JS)
for title, cls, f, ylab in ([] if PLOT_ONLY else SETUPS):
    d = load_yaml(os.path.join(ROOT, "engines", f))
    e = cls(d); v = Vehicle(b); sync_ambient(e, v); calibrate_all(e, v)
    phi, tq, bsfc = grid(e)
    data[title] = dict(phi=phi.tolist(), torque=tq.tolist(), bsfc=bsfc.tolist(), vd=e.vd, road=road_load(e, v), ylab=ylab,
                       min_rpm=d["riding"]["min_rpm"])
    print(title, "done")

if PLOT_ONLY:
    data = json.load(open(JS))["setups"]
else:
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    json.dump(dict(rpm=RPMS, opening=OPEN, levels=LEVELS, setups=data), open(JS, "w"))

# diverging: blue (lean) - neutral grey at phi 1.0 - red (rich)
cmap = LinearSegmentedColormap.from_list("lean_rich", ["#0b3f87", "#257de0", "#efefef", "#ec4647", "#7d1516"])
n_lean = LEVELS.index(1.0); n_rich = len(LEVELS) - 1 - n_lean
cols = [cmap(0.5 * k / n_lean) for k in range(n_lean)] + [cmap(0.5 + 0.5 * (k + 1) / n_rich) for k in range(n_rich)]
from matplotlib.colors import ListedColormap
lc = ListedColormap(cols); lc.set_over(cmap(1.0)); lc.set_under(cmap(0.0))
norm = BoundaryNorm(LEVELS, lc.N)

plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#888", "axes.labelcolor": "#222",
                     "xtick.color": "#444", "ytick.color": "#444"})
fig, axs = plt.subplots(1, len(SETUPS), figsize=(5.4 * len(SETUPS), 4.8), sharex=True, constrained_layout=True)
X, Y = np.meshgrid(RPMS, OPEN)
for ax, (title, _, _, _) in zip(axs, SETUPS):
    s = data[title]
    phi = np.array(s["phi"]); tq = np.array(s["torque"])
    cs = ax.contourf(X, Y, phi, levels=LEVELS, cmap=lc, norm=norm, extend="both")
    ax.contour(X, Y, phi, levels=[1.0], colors="#111", linewidths=1.2)
    # overrun (no positive torque): hatched, mixture there is burnt but drives nothing
    ax.contourf(X, Y, tq, levels=[-1e9, 0.0], colors="none", hatches=["////"])
    ax.contour(X, Y, tq, levels=[0.0], colors="#555", linewidths=0.6)
    rl = s["road"]
    ax.plot([p[0] for p in rl], [p[1] for p in rl], color="#111", lw=2, ls="--")
    for n, sl, mph, _ in rl:
        if n in (2500, 3500, 4500, 5500, 6500):
            ax.annotate(f"{mph:.0f} mph", (n, sl), xytext=(3, 5), textcoords="offset points", fontsize=7.5, color="#111",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    ax.axvline(s["min_rpm"], color="#555", lw=1, ls=":")
    ax.text(s["min_rpm"] + 60, 0.93, f"lowest riding rpm\n{s['min_rpm']:,}", fontsize=7.5, color="#222", va="top",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.set_yscale("function", functions=(np.sqrt, np.square))
    ticks = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{100 * t:g}" for t in ticks])
    if s["ylab"] == "butterfly opening":
        ax2 = ax.twinx()
        ax2.set_yscale("function", functions=(np.sqrt, np.square))
        ax2.set_ylim(0, 1); ax2.set_yticks(ticks)
        ax2.set_yticklabels([f"{THR_CLOSED + t * (90 - THR_CLOSED):.0f}" for t in ticks])
        ax2.set_ylabel("Butterfly angle (deg from closed bore)", color="#444")
    ax.set_ylim(0, 1); ax.set_xlim(RPMS[0], RPMS[-1])
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xlabel("Engine speed (rpm)")
    ax.set_ylabel(f"Throttle position (% of twist-grip travel; {s['ylab']})")
cb = fig.colorbar(cs, ax=axs, shrink=0.9, pad=0.01)
cb.set_label("Equivalence ratio phi (1.0 = stoichiometric; above 1 rich)")
fig.text(0.0, -0.06, "Black line: phi 1.0 (lean boundary). Dashed: top-gear road load, level road. Hatched: overrun (no positive torque). "
         "Model output, jetting fitted to assumed anchors (idle 1.20, 50 mph 1.10, WOT 1.12).\n"
         "Throttle position assumes a linear cable: slide lift on the VHBs, butterfly angle (8 deg closed to 90 deg open) on the Keihin. "
         "AI input: generated by Claude (Anthropic) from the MPG Workbench model.", fontsize=7, color="#444")
fig.savefig(os.path.join(ROOT, "out", "guzzi_mixture_map.png"), dpi=200, bbox_inches="tight")
print("saved")
