"""Higher-level runs: dyno curve, BSFC map, cruise table, variant comparison."""
import copy
import math
import numpy as np

from .engine import Engine, P_AMB
from .vehicle import Vehicle

CRUISE_MPH = (30, 40, 50, 60, 70)


def build(engine_dict, calibrate_to=None, cal=None):
    e = Engine(engine_dict)
    if cal:
        e.cal.update(cal)
    elif calibrate_to:
        e.calibrate(calibrate_to["power_kw"], calibrate_to["rpm"])
    return e


def dyno(e, rpms=None):
    rpms = rpms or list(range(2000, 10001, 500))
    return [e.point(n) for n in rpms]


def bsfc_map(e, rpms=None, fracs=None):
    rpms = rpms or list(range(1500, 9501, 500))
    fracs = fracs or [0.25, 0.32, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    return e.map(rpms, fracs)


def cruise_table(e, veh, mphs=CRUISE_MPH, gear=None):
    return [veh.cruise(e, m, gear) for m in mphs]


def mpg_summary(rows):
    return {r["mph"]: (r["mpg"] if r.get("ok") else float("nan")) for r in rows}


def plot_dyno(rows, ax_t, ax_p, label=None, **kw):
    n = [r["rpm"] for r in rows]
    ax_t.plot(n, [r["torque"] for r in rows], label=label, **kw)
    ax_p.plot(n, [r["power"] / 745.7 for r in rows], label=label, **kw)


def plot_bsfc_map(ax, map_rows, full_rows, cruise_rows=None, vd=None):
    import matplotlib.tri as mtri
    x = np.array([r["rpm"] for r in map_rows])
    y = np.array([r["torque"] for r in map_rows])
    z = np.array([r["bsfc"] for r in map_rows])
    ok = np.isfinite(z) & (y > 0.5) & (z < 900)
    tri = mtri.Triangulation(x[ok], y[ok])
    levels = [240, 250, 260, 270, 280, 300, 325, 350, 400, 450, 500, 600, 700]
    cs = ax.tricontourf(tri, z[ok], levels=levels, cmap="viridis_r", extend="both")
    cl = ax.tricontour(tri, z[ok], levels=levels, colors="k", linewidths=0.4)
    ax.clabel(cl, fmt="%d", fontsize=7)
    ax.plot([r["rpm"] for r in full_rows], [r["torque"] for r in full_rows], "k-", lw=2, label="Full throttle")
    if cruise_rows:
        pts = [(c["rpm"], c["torque"], c["mph"]) for c in cruise_rows if c.get("ok")]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "wo-", mec="k", label="Top-gear cruise")
        for p in pts:
            ax.annotate(f"{p[2]} mph", (p[0], p[1]), textcoords="offset points", xytext=(4, -10), fontsize=7)
    ax.set_xlabel("Engine speed (rpm)")
    ax.set_ylabel("Brake torque (Nm)")
    return cs
