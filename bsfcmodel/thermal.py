"""Air-cooled engine thermal model: one metal node (head and barrel), oil
temperature tied to it, and friction scaled by oil viscosity.

  heat in   = gas-to-wall heat (Woschni, from the cycle) + friction power
  heat out  = UA(v) * (T_metal - T_ambient),  UA = UA0 * (v_eff / 20 m/s)^0.7
              (forced convection over fins, exponent after Biermann and
              Pinkel, NACA Report 726; v_eff has a floor for still air)
  T_oil     = T_amb + oil_fraction * (T_metal - T_amb)
  friction  = FMEP_warm * [(1 - a) + a * sqrt(nu(T_oil) / nu(T_ref))]
              (viscous share a; square-root law after Patton, Nitschke and
              Heywood, SAE 890836)

UA0 is sized so the metal reaches its limit in a harsh design case. Head
and sump IR readings replace UA0 and oil_fraction when given (fit_readings).
With a `reading` block in the engine file, UA0 and oil_fraction come from IR
readings after a ride instead of the design case, the gas-side wall runs
inner_wall_rise_C above the fins, and drive cycles include the warm-up:
  T(t) = T_amb + (T_steady - T_amb) * (1 - exp(-t / tau))  for metal and oil
  friction oil temperature is not taken below film_min_C (films self-heat)
  choke = extra fuel at the start, fading linearly to nothing
Not modelled: rain, exhaust-port heat (folded into the sizing),
separate head/barrel/piston temperatures.
"""
import copy
import math
import numpy as np

from .vehicle import G, KM_PER_MILE

DEFAULTS = dict(
    oil_grade="20W-50",           # PLACEHOLDER until Dave confirms
    nu40_cSt=160.0, nu100_cSt=18.5,   # typical 20W-50 datasheet values
    ref_oil_C=95.0,               # oil temperature the warm friction constants represent (ASSUMED)
    viscous_share=0.6,            # share of friction that scales with viscosity (ASSUMED)
    oil_fraction=0.55,            # oil rise / metal rise above ambient (ASSUMED; sump IR to replace)
    metal_limit_C=200.0,          # mean metal temperature in the design case (ASSUMED)
    v_exp=0.7, v_ref=20.0, v_still=2.0,
    inner_wall_rise_C=0.0,        # gas-side wall above fin temperature
    reading=None,                 # dict(ambient_C, metal_C, sump_C, speed_mph)
    warmup=None,                  # dict(trip_km, tau_min, film_min_C, choke_min, choke_fuel)
    transient_fuel=0.0,           # flat extra fuel share in drive cycles for carb and engine transients
    design=dict(ambient_C=40.0, grade=0.08, extra_kg=85.0, speed_kmh=60.0, gear=3),
)


def walther(nu40, nu100):
    """ASTM D341 fit: log10(log10(nu + 0.7)) = A - B log10(T_K)."""
    t1, t2 = math.log10(313.15), math.log10(373.15)
    y1, y2 = math.log10(math.log10(nu40 + 0.7)), math.log10(math.log10(nu100 + 0.7))
    B = (y1 - y2) / (t2 - t1)
    A = y1 + B * t1
    return lambda T_C: 10 ** (10 ** (A - B * math.log10(T_C + 273.15))) - 0.7


class Thermal:
    def __init__(self, cfg=None):
        c = dict(DEFAULTS)
        c.update(cfg or {})
        if cfg and "design" in cfg:
            c["design"] = dict(DEFAULTS["design"], **cfg["design"])
        self.c = c
        self.nu = walther(c["nu40_cSt"], c["nu100_cSt"])
        self.UA0 = c.get("UA0_W_K")

    # -------------------------------------------------------------- pieces
    def ua(self, v):
        c = self.c
        return self.UA0 * (max(v, c["v_still"]) / c["v_ref"]) ** c["v_exp"]

    def oil_C(self, metal_C, amb_C):
        return amb_C + self.c["oil_fraction"] * (metal_C - amb_C)

    def visc_factor(self, oil_C):
        a = self.c["viscous_share"]
        return (1 - a) + a * math.sqrt(self.nu(oil_C) / self.nu(self.c["ref_oil_C"]))

    def apply(self, engine, metal_C):
        amb = engine.t_amb - 273.15
        engine.wall_T_K = metal_C + self.c["inner_wall_rise_C"] + 273.15
        oil = self.oil_C(metal_C, amb)
        engine.visc_factor = self.visc_factor(oil)   # used by the Chen-Flynn friction option
        engine.oil_nu_cSt = self.nu(oil)             # used by Sandoval-Heywood

    def metal_from(self, q_in, v, amb_C):
        return amb_C + q_in / self.ua(v)

    # -------------------------------------------------------------- steady points
    def steady(self, engine, rpm, torque, v, iters=6, metal_C=120.0):
        """Steady operating point with temperatures in balance."""
        amb = engine.t_amb - 273.15
        r = None
        for _ in range(iters):
            self.apply(engine, metal_C)
            r = engine.solve_torque(rpm, torque)
            if r is None:
                return None, metal_C
            new = self.metal_from(r["q_wall"] + r["p_fric"], v, amb)
            if abs(new - metal_C) < 1.0:
                metal_C = new
                break
            metal_C = 0.5 * metal_C + 0.5 * new
        self.apply(engine, metal_C)
        return r, metal_C

    def design_point(self, engine, veh):
        """Road load for the design case: grade, extra mass, ambient."""
        dc = self.c["design"]
        v = dc["speed_kmh"] / 3.6
        m = veh.mass + dc["extra_kg"]
        th = math.atan(dc["grade"])
        rho = 101325.0 / (287.0 * (273.15 + dc["ambient_C"]))
        f = m * G * (veh.crr * math.cos(th) + math.sin(th)) + 0.5 * rho * veh.cda * v * v
        n = veh.rpm(v, dc["gear"])
        tq = f * v / veh.eta / (n * 2 * math.pi / 60.0)
        return v, n, tq

    def size(self, engine, veh):
        """Choose UA0 so the metal sits at its limit in the design case."""
        dc = self.c["design"]
        eng = copy.copy(engine)
        saved = engine.t_amb
        engine.t_amb = 273.15 + dc["ambient_C"]
        v, n, tq = self.design_point(engine, veh)
        lim = self.c["metal_limit_C"]
        self.UA0 = 1.0
        self.apply(engine, lim)
        r = engine.solve_torque(n, tq)
        engine.t_amb = saved
        if r is None:
            raise ValueError("design case is beyond full throttle in that gear")
        q = r["q_wall"] + r["p_fric"]
        self.UA0 = q / ((lim - dc["ambient_C"]) * (max(v, self.c["v_still"]) / self.c["v_ref"]) ** self.c["v_exp"])
        return dict(UA0_W_K=self.UA0, design_rpm=n, design_torque=tq, design_heat_W=q,
                    design_oil_C=self.oil_C(lim, dc["ambient_C"]))

    def fit_readings(self, engine, veh):
        """UA0 and oil_fraction from IR readings after a ride. The heat input is
        taken at a steady speed standing for the last ten minutes or so."""
        rd = self.c["reading"]
        saved = engine.t_amb
        engine.t_amb = 273.15 + rd["ambient_C"]
        self.c["oil_fraction"] = (rd["sump_C"] - rd["ambient_C"]) / (rd["metal_C"] - rd["ambient_C"])
        self.apply(engine, rd["metal_C"])
        c = veh.cruise(engine, rd["speed_mph"])
        r = engine.point(c["rpm"], engine.slide)
        engine.t_amb = saved
        q = r["q_wall"] + r["p_fric"]
        v = rd["speed_mph"] * KM_PER_MILE / 3.6
        self.UA0 = q / ((rd["metal_C"] - rd["ambient_C"]) * (max(v, self.c["v_still"]) / self.c["v_ref"]) ** self.c["v_exp"])
        return dict(UA0_W_K=self.UA0, oil_fraction=self.c["oil_fraction"], heat_W=q)

    def prepare(self, engine, veh):
        """Fit to the readings if the engine file has them, else size for the design case."""
        return self.fit_readings(engine, veh) if self.c["reading"] else self.size(engine, veh)

    def warm_share(self, t_s):
        """Share of the steady temperature rise reached t_s seconds after a cold start."""
        return 1.0 - math.exp(-t_s / (60.0 * self.c["warmup"]["tau_min"]))

    # -------------------------------------------------------------- vehicle-level
    def cruise(self, engine, veh, mph, gear=None):
        v = mph * KM_PER_MILE / 3.6
        metal = 120.0
        out = None
        for _ in range(5):
            self.apply(engine, metal)
            out = veh.cruise(engine, mph, gear)
            if not out.get("ok"):
                return out
            r = engine.point(out["rpm"], engine.slide) if engine.cmode else None
            q = (r["q_wall"] + r["p_fric"]) if r else 0.0
            new = self.metal_from(q, v, engine.t_amb - 273.15)
            if abs(new - metal) < 1.0:
                metal = new
                break
            metal = 0.5 * metal + 0.5 * new
        self.apply(engine, metal)
        out = veh.cruise(engine, mph, gear)
        amb = engine.t_amb - 273.15
        out.update(metal_C=metal, oil_C=self.oil_C(metal, amb), visc_factor=engine.visc_factor)
        return out
