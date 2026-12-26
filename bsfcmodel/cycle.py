"""Drive-cycle fuel consumption: speed trace + gearing + engine fuel map.

Method (quasi-static, 1 s steps):
  wheel force = rolling + aero + grade + equivalent mass x acceleration;
                equivalent mass = vehicle + wheel inertia + engine-side
                inertia (crank, flywheel, clutch) x overall ratio squared,
                so it is largest in first gear
  gear change = the clutch is out for shift_s seconds: closed-throttle fuel,
                no drive; the work not delivered is made up in the
                next driven second. A downshift also pays to spin the flywheel up, unless
                the bike is on overrun. Upshifts lose the flywheel energy
                (already paid for during the acceleration)
  gear        = fixed rule, not the WMTC gearshift prescription: highest gear
                that keeps rpm >= the setup's minimum riding rpm and can supply
                the torque within 85% of WOT; first gear with clutch slip below
  fuel        = interpolated from an engine map of fuel rate vs (rpm, torque);
                overrun (negative torque) uses the closed-throttle fuel rate,
                because a carburettor keeps feeding through its idle circuit
  stopped     = idle fuel rate in neutral
"""
import copy
import csv
import math
import os
import numpy as np

from .vehicle import G, RHO_AIR, RHO_FUEL, L_PER_IMP_GAL, KM_PER_MILE

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
WMTC_WEIGHTS = {1: 0.25, 2: 0.50, 3: 0.25}   # class 3 weighting, Reg. (EU) 134/2014 Annex II eq. 2-54

# Comparison cycles. weights None = whole-cycle result (total fuel / total distance).
CYCLES = {
    "WMTC 3-2":  dict(file="wmtc_class3-2.csv", weights=WMTC_WEIGHTS,
                      note="motorcycle type approval, Reg. (EU) 134/2014"),
    "WMTC 2-1":  dict(file="wmtc_class2-1.csv", weights={1: 0.30, 2: 0.70},
                      note="same test for bikes under 115 km/h, Reg. (EU) 134/2014 eq. 2-53"),
    "WLTC 3b":   dict(file="wltc_class3b.csv", weights=None,
                      note="WLTP car cycle, UN GTR 15 (via JRC wltp package)"),
    "ECE-15 x4": dict(file="ece15x4.csv", weights=None,
                      note="old ECE R40 urban test, max 50 km/h"),
    "UDDS":      dict(file="udds.csv", weights=None,
                      note="US urban cycle (FTP-72), via NREL FASTSim"),
}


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
        # kept so that with_oil can redo the friction without new cycles
        self.pmax = np.array([r["pmax"] for r in rows]).reshape(-1, nf)
        self.p_im = np.array([r["p_im"] for r in rows]).reshape(-1, nf)
        self.imep = np.array([r["imep"] for r in rows]).reshape(-1, nf)
        self.q_wall = np.array([r.get("q_wall", 0.0) for r in rows]).reshape(-1, nf)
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

    def add_idle_sweep(self, engine, s_max=0.12, step=0.01):
        """Closely spaced points at idle speed, so idle fuel can follow the oil temperature."""
        self.idle_sweep = [engine.point(self.idle_rpm, s, iters=5) for s in np.arange(0.0, s_max + 1e-9, step)]

    def with_oil(self, engine, thermal, oil_C):
        """The same map with friction at another oil temperature. Gas work and
        fuel per slide opening do not depend on the oil, so only the
        friction is recalculated."""
        m = copy.copy(self)
        w = thermal.c.get("warmup") or {}
        T = max(oil_C, w.get("film_min_C", -50.0))
        engine.oil_nu_cSt = thermal.nu(T); engine.visc_factor = thermal.visc_factor(T)

        def fmep(pmax, p_im, rpm):
            engine._p_ratio = p_im / engine.p_amb
            return engine.fmep(pmax, rpm)
        fm = np.array([[fmep(self.pmax[i, j], self.p_im[i, j], n) for j in range(self.tq.shape[1])]
                       for i, n in enumerate(self.rpms)])
        m.tq = (self.imep - fm) * engine.vd / (4.0 * math.pi)
        for j in range(1, m.tq.shape[1]):
            m.tq[:, j] = np.maximum(m.tq[:, j], m.tq[:, j - 1] + 1e-3)
        m.tq_max = m.tq[:, -1]
        m.heat = self.q_wall + fm * engine.vd * self.rpms[:, None] / 120.0
        bm = [r["imep"] - fmep(r["pmax"], r["p_im"], self.idle_rpm) for r in self.idle_sweep]
        k = next((i for i, x in enumerate(bm) if x >= 0.0), len(bm) - 1)
        a = self.idle_sweep[max(k - 1, 0)]; b = self.idle_sweep[k]
        x = 1.0 if k == 0 or bm[k] < 0 else -bm[k - 1] / (bm[k] - bm[k - 1])
        m.idle_fuel = a["fuel"] + x * (b["fuel"] - a["fuel"])
        fi = fmep(b["pmax"], b["p_im"], self.idle_rpm)
        m.idle_heat = a["q_wall"] + x * (b["q_wall"] - a["q_wall"]) + fi * engine.vd * self.idle_rpm / 120.0
        return m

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


def _mpg(l100):
    return 100.0 / l100 / KM_PER_MILE * L_PER_IMP_GAL if l100 > 0 else float("nan")


def run_cycle(fmap, veh, trace, shift_rpm=None, launch_rpm=None, margin=0.85,
              grade=None, transients=True, shift_s=None, max_idle_s=None):
    """Fuel and distance over one speed trace (np.array km/h at 1 s).
    grade: optional array (rise/run) of the same length.
    transients False gives the old treatment: no shift events and a flat
    5% inertia allowance. max_idle_s caps each stop (engine switched off
    after that), for logged routes.
    No transient fuel here; the thermal model's transient_fuel adds a flat
    share to the cycle result."""
    shift_rpm = shift_rpm or fmap.min_rpm
    launch_rpm = launch_rpm or fmap.launch_rpm
    shift_s = veh.shift_s if shift_s is None else shift_s
    v = np.asarray(trace, float) / 3.6
    a = np.gradient(v)
    gr = np.zeros_like(v) if grade is None else np.asarray(grade, float)
    fuel = 0.0; dist = 0.0; missed = 0; gear_time = np.zeros(len(veh.ratios) + 1)
    heat = 0.0; shifts = 0; stop_s = 0; debt = 0.0
    seq = []
    g_prev = 0
    for vi, ai, gi in zip(v, a, gr):
        dist += vi
        if vi < 0.1:
            stop_s += 1
            g_prev = 0
            debt = 0.0
            if max_idle_s is None or stop_s <= max_idle_s:
                fuel += fmap.idle_fuel; gear_time[0] += 1
                heat += fmap.idle_heat
            continue
        stop_s = 0
        f_res = veh.mass * G * (veh.crr + gi) + 0.5 * veh.rho_air * veh.cda * vi * vi

        def wheel_force(g, slipping=False):
            m = veh.m_eq(g, slipping) if transients else veh.mass * 1.05
            return f_res + m * ai

        chosen = None
        for g in range(len(veh.ratios), 0, -1):
            n = veh.rpm(vi, g)
            floor = shift_rpm if g > 1 else fmap.first_min_rpm
            if n < floor or n > fmap.rpms[-1]:
                continue
            fw = wheel_force(g)
            pw = fw * vi
            p_eng = veh.engine_power(pw, vi, g)
            tq = p_eng / (n * 2 * math.pi / 60)
            if tq <= margin * fmap.max_torque(n) or g == 1:
                chosen = (g, n, tq, p_eng); break
        if chosen is None and veh.rpm(vi, 1) >= fmap.first_min_rpm:
            # no gear within the torque margin (hard acceleration at speed):
            # take the gear with the most wheel force in range; shortfall is
            # carried or counted as missed
            best = None
            for g in range(len(veh.ratios), 0, -1):
                n = veh.rpm(vi, g)
                floor = shift_rpm if g > 1 else fmap.first_min_rpm
                if n < floor or n > fmap.rpms[-1]:
                    continue
                f_av = fmap.max_torque(n) * veh.ratios[g - 1]
                if best is None or f_av > best[0]:
                    fw = wheel_force(g)
                    pw = fw * vi
                    p_eng = veh.engine_power(pw, vi, g)
                    best = (f_av, (g, n, p_eng / (n * 2 * math.pi / 60), p_eng))
            if best:
                chosen = best[1]
        if chosen is None:
            # below the first-gear floor: slip the clutch at launch_rpm
            n = max(veh.rpm(vi, 1), launch_rpm)
            fw = wheel_force(1, slipping=True)
            # clutch passes torque, not power: engine torque = wheel torque / ratio
            tq = veh.engine_power(fw * vi, vi, 1) / (veh.rpm(vi, 1) * 2 * math.pi / 60)
            chosen = (1, n, tq, tq * n * 2 * math.pi / 60)
        g, n, tq, p_eng = chosen
        if tq > fmap.max_torque(n):
            missed += 1
        gear_time[g] += 1
        w = n * 2 * math.pi / 60
        if p_eng <= 0:
            # braking or overrun: speed not gained earlier no longer has to be made up
            debt = 0.0
        if transients and debt > 0:
            # work the clutch-out period did not deliver is made up now
            p_eng += debt; debt = 0.0
            tq = p_eng / w
        on = 1.0
        if transients and g_prev and g != g_prev and shift_s > 0:
            shifts += 1
            w_old = veh.rpm(vi, g_prev) * 2 * math.pi / 60
            if g < g_prev and p_eng > 0:
                # downshift under drive: the engine spins its own flywheel up
                debt += 0.5 * veh.j_engine * (w * w - w_old * w_old)
            n_mid = 0.5 * (n + veh.rpm(vi, g_prev))
            on = max(1.0 - shift_s, 0.0)
            f_step = min(shift_s, 1.0) * fmap.rate(n_mid, -1.0) + on * fmap.rate(n, tq)
        else:
            f_step = fmap.rate(n, tq)
        if transients and p_eng > 0:
            # carry what was not delivered: clutch out, or beyond full throttle
            # (counted once; before 23 Dec 2026 a shift at full throttle counted
            # the excess twice, and the debt could grow into minutes of false
            # full throttle)
            debt += p_eng - on * min(tq, max(fmap.max_torque(n), 0.0)) * w
        fuel += f_step
        heat += fmap.rate(n, tq, fmap.heat)
        g_prev = g
        seq.append(g)
    litres = fuel / RHO_FUEL
    km = dist / 1000.0
    l100 = litres / km * 100 if km > 0 else float("nan")
    return dict(km=km, litres=litres, l100km=l100, mpg=_mpg(l100), missed_s=missed,
                gear_time_s=gear_time.tolist(), mean_heat_W=heat / len(v),
                shifts=shifts, gear_seq=seq)


def _combine(parts, weights):
    if weights:
        l100 = sum(weights[p] * parts[p]["l100km"] for p in parts)
    else:
        l100 = sum(x["l100km"] * x["km"] for x in parts.values()) / sum(x["km"] for x in parts.values())
    return dict(parts=parts, l100km=l100, mpg=_mpg(l100),
                shifts=sum(x.get("shifts", 0) for x in parts.values()))


def load_cycle(name):
    c = CYCLES[name]
    return load_trace(os.path.join(DATA, c["file"])), c["weights"]


def drive_cycle(fmap, veh, name="WMTC 3-2", **kw):
    """Any cycle in CYCLES on one fuel map."""
    trace, weights = load_cycle(name)
    return _combine({p: run_cycle(fmap, veh, tr, **kw) for p, tr in trace.items()}, weights)


def wmtc(fmap, veh, trace=None, **kw):
    """WMTC class 3-2, three parts, weighted 25/50/25 on l/100 km."""
    trace = trace or load_trace()
    return _combine({p: run_cycle(fmap, veh, tr, **kw) for p, tr in trace.items()}, WMTC_WEIGHTS)


def thermal_maps(engine, thermal, metal_grid=(60.0, 110.0, 170.0)):
    """Fuel maps at a few metal temperatures, for cycle_thermal. Build once,
    reuse across cycles: this is the slow step. With a warm-up in the engine
    file one map is enough: wall temperature hardly moves MPG, and
    FuelMap.with_oil redoes the friction."""
    if thermal.c["warmup"]:
        thermal.apply(engine, (thermal.c["reading"] or {}).get("metal_C", 110.0))
        fm = FuelMap(engine)
        fm.add_idle_sweep(engine)
        return dict(base=fm)
    maps = []
    for T in metal_grid:
        thermal.apply(engine, T)
        maps.append(FuelMap(engine))
    return dict(grid=tuple(metal_grid), maps=maps)


def cycle_thermal(engine, veh, thermal, trace, weights=None, tm=None, grades=None, **kw):
    """Drive cycle with the air-cooled thermal model. Each part runs at the
    steady metal temperature where its average heat input meets the fins'
    average cooling over that part (time constant of minutes)."""
    tm = tm or thermal_maps(engine, thermal)
    if thermal.c["warmup"]:
        return cycle_warmup(engine, veh, thermal, trace, weights, tm["base"], grades, **kw)
    amb = engine.t_amb - 273.15
    Ts = np.array(tm["grid"])
    parts = {}
    for p, tr in trace.items():
        gr = None if grades is None else grades[p]
        ua_mean = float(np.mean([thermal.ua(x / 3.6) for x in tr]))
        runs = [run_cycle(fm, veh, tr, grade=gr, **kw) for fm in tm["maps"]]
        # residual f(T) = T - amb - heat(T)/UA, linear between grid points
        res = np.array([T - amb - r["mean_heat_W"] / ua_mean for T, r in zip(Ts, runs)])
        if res[0] >= 0:
            Tm = Ts[0]
        elif res[-1] <= 0:
            Tm = Ts[-1]
        else:
            k = int(np.searchsorted(res, 0.0)) - 1
            Tm = Ts[k] + (Ts[k + 1] - Ts[k]) * (-res[k]) / (res[k + 1] - res[k])
        l100 = float(np.interp(Tm, Ts, [r["l100km"] for r in runs]))
        parts[p] = dict(runs[0], l100km=l100, mpg=_mpg(l100),
                        metal_C=float(Tm), oil_C=thermal.oil_C(float(Tm), amb),
                        clipped=bool(res[0] >= 0 or res[-1] <= 0))
    return _combine(parts, weights)


def cycle_warmup(engine, veh, thermal, trace, weights, fmap, grades=None, n_steps=8,
                 warm=True, trip_km=None, **kw):
    """Drive cycle ridden as part of a trip of trip_km from a cold start.
    Each part has a steady temperature (heat in = fin cooling); fuel is
    averaged over the warm-up curve towards it. The trip lasts trip_km (the
    engine file's unless given) at the cycle's own average speed. warm=False gives the fully warmed-up result."""
    c = thermal.c; w = c["warmup"]
    amb = engine.t_amb - 273.15
    weight = weights or {p: float(len(tr)) for p, tr in trace.items()}
    v_mean = sum(weight[p] * float(np.mean(tr)) for p, tr in trace.items()) / sum(weight.values()) / 3.6
    t_trip = 1000.0 * (trip_km or w["trip_km"]) / v_mean
    dl = veh.driveline
    parts = {}
    for p, tr in trace.items():
        if dl:
            dl.set_state(amb)          # steady state with warm gear cases
        gr = None if grades is None else grades[p]
        ua = float(np.mean([thermal.ua(x / 3.6) for x in tr]))
        metal = 100.0
        for _ in range(8):
            r = run_cycle(fmap.with_oil(engine, thermal, thermal.oil_C(metal, amb)), veh, tr, grade=gr, **kw)
            new = amb + r["mean_heat_W"] / ua
            done = abs(new - metal) < 0.5
            metal = new
            if done:
                break
        steady = thermal.oil_C(metal, amb)
        l_warm = l100 = r["l100km"]
        oil_mean = steady
        if warm:
            ts = (np.arange(n_steps) + 0.5) / n_steps * t_trip
            oils = [amb + (steady - amb) * thermal.warm_share(t) for t in ts]
            ls = []
            for t, T in zip(ts, oils):
                if dl:
                    dl.set_state(amb, t)
                ls.append(run_cycle(fmap.with_oil(engine, thermal, T), veh, tr, grade=gr, **kw)["l100km"])
            l100 = float(np.mean(ls))
            oil_mean = float(np.mean(oils))
            # choke: extra fuel fading linearly to zero over choke_min
            l100 *= 1.0 + 0.5 * w["choke_fuel"] * min(60.0 * w["choke_min"] / t_trip, 1.0)
        l100 *= 1.0 + c["transient_fuel"]
        parts[p] = dict(r, l100km=l100, mpg=_mpg(l100), l100km_warm=l_warm, metal_C=float(metal),
                        oil_C=float(steady), oil_mean_C=oil_mean, trip_min=t_trip / 60.0)
    if dl:
        dl.set_state(amb)
    return _combine(parts, weights)


def wmtc_thermal(engine, veh, thermal, trace=None, metal_grid=(60.0, 110.0, 170.0), tm=None, **kw):
    """WMTC class 3-2 with the thermal model (see cycle_thermal)."""
    tm = tm or thermal_maps(engine, thermal, metal_grid)
    return cycle_thermal(engine, veh, thermal, trace or load_trace(), WMTC_WEIGHTS, tm=tm, **kw)
