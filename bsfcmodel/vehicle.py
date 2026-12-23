"""Vehicle road load and steady-speed fuel use."""
import math

from .driveline import Driveline

G = 9.81
RHO_AIR = 1.204
RHO_FUEL = 0.745          # kg/l petrol
L_PER_IMP_GAL = 4.54609
KM_PER_MILE = 1.609344


class Vehicle:
    def __init__(self, d):
        self.d = dict(d)
        self.name = d["name"]
        self.mass = d["mass_kg"] + d.get("rider_kg", 85.0)
        self.cda = d["cda_m2"]
        self.crr = d["crr"]
        self.eta = d.get("drivetrain_eff", 0.90)    # flat loss, used only without a driveline block
        self.driveline = Driveline(d["driveline"]) if d.get("driveline") else None
        self.circ = d["tyre_circ_m"]
        self.rho_air = d.get("rho_air", RHO_AIR)   # air density for drag
        # rotating inertia (kg m^2): both wheels with tyres and discs; engine
        # side = crank, flywheel and clutch, referred to crank speed
        self.j_wheels = d.get("j_wheels_kgm2", 0.9)
        self.j_engine = d.get("j_engine_kgm2", 0.03)
        self.shift_s = d.get("shift_s", 0.5)        # clutch-out time per gear change
        if "overall_ratios" in d:
            self.ratios = list(d["overall_ratios"])  # engine rev per wheel rev
        else:
            self.ratios = [d["primary"] * g * d["final"] for g in d["gearbox"]]

    def m_eq(self, gear, slipping=False):
        """Equivalent translating mass in a gear (kg). With the clutch
        slipping the engine is not tied to the wheel."""
        r = self.circ / (2 * math.pi)
        m = self.mass + self.j_wheels / r ** 2
        if not slipping and gear:
            m += self.j_engine * self.ratios[gear - 1] ** 2 / r ** 2
        return m

    def road_power(self, v):
        """Power at the wheel (W) for steady speed v (m/s) on the level."""
        return (self.mass * G * self.crr + 0.5 * self.rho_air * self.cda * v * v) * v

    def engine_power(self, p_wheel, v, gear):
        """Engine power (W) that gives p_wheel at the tyre at v (m/s) in a gear.
        Negative p_wheel is overrun: losses then help to slow the bike."""
        if self.driveline is None:
            return p_wheel / self.eta if p_wheel > 0 else p_wheel * self.eta
        return self.driveline.split(p_wheel, *self.shaft_rpm(v, gear))["engine"]

    def shaft_rpm(self, v, gear):
        """Cardan, gearbox input and clutch shaft speeds."""
        n = self.rpm(v, gear)
        return v / self.circ * 60.0 * self.d["final"], n / self.d["primary"], n

    def rpm(self, v, gear):
        return v / self.circ * 60.0 * self.ratios[gear - 1]

    def cruise_gear(self, engine, mph):
        """Highest gear that keeps the engine at or above its minimum riding
        rpm (engine file, riding.min_rpm); first gear if none does."""
        v = mph * KM_PER_MILE / 3.6
        min_rpm = engine.d.get("riding", {}).get("min_rpm", 0)
        for g in range(len(self.ratios), 0, -1):
            if self.rpm(v, g) >= min_rpm:
                return g
        return 1

    def cruise(self, engine, mph, gear=None):
        """Steady-speed operating point in the given gear (default: highest
        gear above the engine's minimum riding rpm).
        Returns dict with rpm, torque, bsfc, l/100km, mpg (imperial), or None
        if the engine cannot hold the speed in that gear."""
        gear = gear or self.cruise_gear(engine, mph)
        v = mph * KM_PER_MILE / 3.6
        n = self.rpm(v, gear)
        p_eng = self.engine_power(self.road_power(v), v, gear)
        tq = p_eng / (n * 2 * math.pi / 60.0)
        r = engine.solve_torque(n, tq)
        if r is None:
            return dict(mph=mph, gear=gear, rpm=n, power_req_kw=p_eng / 1000, ok=False)
        fuel_lps = r["fuel"] / RHO_FUEL                    # l/s
        l100 = fuel_lps / v * 1000.0 * 100.0
        mpg = (100.0 / l100) / KM_PER_MILE * L_PER_IMP_GAL if l100 > 0 else float("nan")
        return dict(mph=mph, gear=gear, rpm=n, power_req_kw=p_eng / 1000, torque=tq,
                    bsfc=r["bsfc"], phi=r["phi"], p_im=r["p_im"], l100km=l100,
                    mpg=mpg, ok=True)

    def top_speed(self, full_load_rows, gear=None):
        """Highest speed where engine power in the gear meets road load."""
        gear = gear or len(self.ratios)
        best = 0.0
        for r in full_load_rows:
            v = r["rpm"] / 60.0 / self.ratios[gear - 1] * self.circ
            if r["power"] >= self.engine_power(self.road_power(v), v, gear):
                best = max(best, v)
        return best * 3.6 / KM_PER_MILE
