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


def calibrate_all(e, veh=None, anchor_mph=50, n_rounds=2, verbose=False):
    """Full calibration of an engine with a circuit carb:
      1. carb anchors (idle, cruise, WOT mixture)   - see Engine.calibrate_carb
      2. full-throttle power at the target rpm, fitted with the valve-flow
         scale (cd_scale); heat transfer stays at the engine file's value.
         The lumped runner has no wave ram, so cd_scale ends up above 1:
         it stands in for missing breathing physics, not a real valve Cd.
    repeated, since each step moves the other a little. For a table carb
    only step 2 runs, with the heat-transfer knob as before."""
    d = e.d
    tgt = d.get("target")
    if not e.cmode:
        if tgt and d.get("calibrate_power", True):
            e.calibrate(tgt["power_kw"], tgt["rpm"])
        return {}
    riding = d.get("riding", {})
    idle = riding.get("idle_rpm", 1100)
    rated = tgt["rpm"] if tgt else d.get("rated_rpm", 6000)
    c_rpm = c_tq = None
    if veh is not None:
        from .vehicle import KM_PER_MILE
        v = anchor_mph * KM_PER_MILE / 3.6
        g = veh.cruise_gear(e, anchor_mph)
        c_rpm = veh.rpm(v, g)
        c_tq = veh.engine_power(veh.road_power(v), v, g) / (c_rpm * 2 * math.pi / 60.0)
    out = {}
    n_rounds = d.get("calibration_rounds", n_rounds)
    for _ in range(n_rounds):
        out = e.calibrate_carb(idle, rated, c_rpm, c_tq)
        if tgt and d.get("calibrate_power", True):
            ok, x = e.calibrate(tgt["power_kw"], tgt["rpm"], knob="cd_scale", lo=0.6, hi=2.5)
            out.update(cd_scale=x, power_fit_ok=ok)
        else:
            out.update(cd_scale=e.cal.get("cd_scale", 1.0), power_fit_ok=None)
        if verbose:
            print(out)
    out.update(anchor_rpm=c_rpm, anchor_torque=c_tq)
    return out


def sync_ambient(e, veh):
    """Drag uses the same air density as the engine's ambient."""
    veh.rho_air = e.p_amb / (287.0 * e.t_amb)
    if veh.driveline:
        veh.driveline.set_state(e.t_amb - 273.15)
