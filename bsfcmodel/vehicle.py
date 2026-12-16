"""Vehicle road load and steady-speed fuel use."""
import math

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
        self.eta = d["drivetrain_eff"]
        self.circ = d["tyre_circ_m"]
        if "overall_ratios" in d:
            self.ratios = list(d["overall_ratios"])  # engine rev per wheel rev
        else:
            self.ratios = [d["primary"] * g * d["final"] for g in d["gearbox"]]

    def road_power(self, v):
        """Power at the wheel (W) for steady speed v (m/s) on the level."""
        return (self.mass * G * self.crr + 0.5 * RHO_AIR * self.cda * v * v) * v

    def rpm(self, v, gear):
        return v / self.circ * 60.0 * self.ratios[gear - 1]

    def cruise(self, engine, mph, gear=None):
        """Steady-speed operating point in the given gear (top by default).
        Returns dict with rpm, torque, bsfc, l/100km, mpg (imperial), or None
        if the engine cannot hold the speed in that gear."""
        gear = gear or len(self.ratios)
        v = mph * KM_PER_MILE / 3.6
        n = self.rpm(v, gear)
        p_eng = self.road_power(v) / self.eta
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
            if r["power"] * self.eta >= self.road_power(v):
                best = max(best, v)
        return best * 3.6 / KM_PER_MILE
