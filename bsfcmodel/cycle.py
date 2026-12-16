"""Drive-cycle fuel consumption: speed trace + gearing + engine fuel map.

Method (deliberately simple, quasi-static, 1 s steps):
  wheel force = rolling + aero + (mass x inertia factor) x acceleration
  gear        = fixed rule, not the WMTC gearshift prescription: highest gear
                that keeps rpm >= the setup's minimum riding rpm and can supply
                the torque within 85% of WOT; first gear with clutch slip below
  fuel        = interpolated from an engine map of fuel rate vs (rpm, torque);
                overrun (negative torque) uses the closed-throttle fuel rate,
                because a carburettor keeps feeding through its idle circuit
  stopped     = idle fuel rate in neutral
"""
import csv
import math
import os
import numpy as np

from .vehicle import G, RHO_AIR, RHO_FUEL, L_PER_IMP_GAL, KM_PER_MILE

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
WMTC_WEIGHTS = {1: 0.25, 2: 0.50, 3: 0.25}   # class 3 weighting, Reg. (EU) 134/2014 Annex II eq. 2-54


def load_trace(path=None, parts=None):
    """Returns {part: np.array of speeds (km/h) at 1 s}. Default is WMTC
    stage 2 class 3-2 (Reg. (EU) 134/2014, Annex VI App. 6, Tables Ap6-7..26)."""
    path = path or os.path.join(DATA, "wmtc_class3-2.csv")
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            p = int(r.get("part", 1))
            out.setdefault(p, []).append((float(r["t_s"]), float(r["speed_kmh"])))
    res = {}
    for p, rows in out.items():
        if parts and p not in parts:
            continue
        rows.sort()
        t = np.array([x[0] for x in rows]); v = np.array([x[1] for x in rows])
        tt = np.arange(t[0], t[-1] + 1)
        res[p] = np.interp(tt, t, v)
    return res


class FuelMap:
    """Fuel rate (kg/s) as a function of rpm and brake torque, built once."""

    def __init__(self, engine, rpms=None, fracs=None, idle_rpm=None):
        riding = engine.d.get("riding", {})
        idle_rpm = idle_rpm or riding.get("idle_rpm", 1100)
        self.min_rpm = riding.get("min_rpm", 2500)
        self.first_min_rpm = riding.get("first_gear_min_rpm", self.min_rpm)
        self.launch_rpm = riding.get("launch_rpm", self.first_min_rpm)
        self.rpms = np.array(rpms or list(range(1000, 9501, 250)), float)
        fracs = fracs or engine.load_grid()
        rows = engine.map(list(self.rpms), fracs)
        nf = len(fracs)
        self.tq = np.array([r["torque"] for r in rows]).reshape(-1, nf)
        self.fuel = np.array([r["fuel"] for r in rows]).reshape(-1, nf)
        self.phi = np.array([r["phi"] for r in rows]).reshape(-1, nf)
        # heat into the metal (gas-side + friction), for the thermal model
        self.heat = np.array([r.get("q_wall", 0.0) + r.get("p_fric", 0.0) for r in rows]).reshape(-1, nf)
        self.loads = np.array(fracs, float)
        # interpolation needs torque rising with load in each rpm row; where the
        # model gives a dip (e.g. a lean pocket), keep the lower-load point
        for i in range(len(self.rpms)):
            for j in range(1, nf):
                if self.tq[i, j] <= self.tq[i, j - 1]:
                    self.tq[i, j] = self.tq[i, j - 1] + 1e-3
        self.tq_max = self.tq[:, -1]
        self.fuel_closed = self.fuel[:, 0]
        self.idle_rpm = idle_rpm
        self.lean_points = [(float(self.rpms[i]), fracs[j], float(self.phi[i, j]))
                            for i in range(len(self.rpms)) for j in range(nf)
                            if self.phi[i, j] < 1.0 and self.tq[i, j] > 0.0]
        if getattr(engine, "s_idle", None) is not None:
            ri = engine.point(idle_rpm, engine.s_idle)
            self.idle_fuel = ri["fuel"]
            self.idle_heat = ri.get("q_wall", 0.0) + ri.get("p_fric", 0.0)
        else:
            self.idle_fuel = float(np.interp(idle_rpm, self.rpms, self.fuel_closed))
            self.idle_heat = float(np.interp(idle_rpm, self.rpms, self.heat[:, 0]))

    def _row(self, rpm):
        return float(np.interp(rpm, self.rpms, np.arange(len(self.rpms))))

    def max_torque(self, rpm):
        return float(np.interp(rpm, self.rpms, self.tq_max))

    def rate(self, rpm, torque, arr=None):
        arr = self.fuel if arr is None else arr
        x = self._row(rpm); i = int(min(math.floor(x), len(self.rpms) - 2)); w = x - i
        vals = []
        for k in (i, i + 1):
            tq, fu = self.tq[k], arr[k]
            if torque <= tq[0]:
                vals.append(fu[0])            # overrun or below lightest map load
            else:
                vals.append(float(np.interp(torque, tq, fu)))   # clipped at WOT
        return (1 - w) * vals[0] + w * vals[1]


def run_cycle(fmap, veh, trace, shift_rpm=None, launch_rpm=None, margin=0.85,
              inertia_factor=1.05):
    """Fuel and distance over one speed trace (np.array km/h at 1 s).
    shift_rpm / launch_rpm default to the engine file's riding.min_rpm and
    riding.launch_rpm (the lowest rpm the setup will pull cleanly from)."""
    shift_rpm = shift_rpm or fmap.min_rpm
    launch_rpm = launch_rpm or fmap.launch_rpm
    v = trace / 3.6
    a = np.gradient(v)
    fuel = 0.0; dist = 0.0; missed = 0; gear_time = np.zeros(len(veh.ratios) + 1)
    heat = 0.0
    for vi, ai in zip(v, a):
        dist += vi
        if vi < 0.1:
            fuel += fmap.idle_fuel; gear_time[0] += 1
            heat += fmap.idle_heat
            continue
        f_wheel = veh.mass * G * veh.crr + 0.5 * veh.rho_air * veh.cda * vi * vi + veh.mass * inertia_factor * ai
        p_wheel = f_wheel * vi
        p_eng = p_wheel / veh.eta if p_wheel > 0 else p_wheel * veh.eta
        chosen = None
        for g in range(len(veh.ratios), 0, -1):
            n = veh.rpm(vi, g)
            floor = shift_rpm if g > 1 else fmap.first_min_rpm
            if n < floor or n > fmap.rpms[-1]:
                continue
            tq = p_eng / (n * 2 * math.pi / 60)
            if tq <= margin * fmap.max_torque(n) or g == 1:
                chosen = (g, n, tq); break
        if chosen is None:
            # below the first-gear floor: slip the clutch at launch_rpm
            n = max(veh.rpm(vi, 1), launch_rpm)
            # clutch passes torque, not power: engine torque = wheel torque / ratio
            tq = f_wheel * veh.circ / (2 * math.pi) / veh.ratios[0] / (veh.eta if f_wheel > 0 else 1 / veh.eta)
            chosen = (1, n, tq)
        g, n, tq = chosen
        if tq > fmap.max_torque(n):
            missed += 1
        gear_time[g] += 1
        fuel += fmap.rate(n, tq)
        heat += fmap.rate(n, tq, fmap.heat)
    litres = fuel / RHO_FUEL
    km = dist / 1000.0
    l100 = litres / km * 100 if km > 0 else float("nan")
    mpg = 100.0 / l100 / KM_PER_MILE * L_PER_IMP_GAL
    return dict(km=km, litres=litres, l100km=l100, mpg=mpg, missed_s=missed,
                gear_time_s=gear_time.tolist(), mean_heat_W=heat / len(v))


def wmtc(fmap, veh, trace=None, **kw):
    """WMTC class 3-2, three parts, weighted 25/50/25 on l/100 km."""
    trace = trace or load_trace()
    parts = {p: run_cycle(fmap, veh, tr, **kw) for p, tr in trace.items()}
    l100 = sum(WMTC_WEIGHTS[p] * parts[p]["l100km"] for p in parts)
    mpg = 100.0 / l100 / KM_PER_MILE * L_PER_IMP_GAL
    return dict(parts=parts, l100km=l100, mpg=mpg)


def wmtc_thermal(engine, veh, thermal, trace=None, metal_grid=(60.0, 110.0, 170.0)):
    """WMTC with the air-cooled thermal model. Each part runs at the steady
    metal temperature where its average heat input meets the fins' average
    cooling over that part's speed trace (time constant of minutes).
    Fuel maps are built at a few metal temperatures and interpolated."""
    trace = trace or load_trace()
    amb = engine.t_amb - 273.15
    maps = []
    for T in metal_grid:
        thermal.apply(engine, T)
        maps.append(FuelMap(engine))
    parts = {}
    for p, tr in trace.items():
        ua_mean = float(np.mean([thermal.ua(x / 3.6) for x in tr]))
        runs = [run_cycle(fm, veh, tr) for fm in maps]
        # residual f(T) = T - amb - heat(T)/UA, linear between grid points
        Ts = np.array(metal_grid)
        res = np.array([T - amb - r["mean_heat_W"] / ua_mean for T, r in zip(Ts, runs)])
        if res[0] >= 0:
            Tm = Ts[0]
        elif res[-1] <= 0:
            Tm = Ts[-1]
        else:
            k = int(np.searchsorted(res, 0.0)) - 1
            Tm = Ts[k] + (Ts[k + 1] - Ts[k]) * (-res[k]) / (res[k + 1] - res[k])
        l100 = float(np.interp(Tm, Ts, [r["l100km"] for r in runs]))
        km = runs[0]["km"]
        parts[p] = dict(runs[0], l100km=l100, mpg=100.0 / l100 / KM_PER_MILE * L_PER_IMP_GAL,
                        metal_C=float(Tm), oil_C=thermal.oil_C(float(Tm), amb),
                        clipped=bool(res[0] >= 0 or res[-1] <= 0))
    l100 = sum(WMTC_WEIGHTS[p] * parts[p]["l100km"] for p in parts)
    return dict(parts=parts, l100km=l100, mpg=100.0 / l100 / KM_PER_MILE * L_PER_IMP_GAL)
