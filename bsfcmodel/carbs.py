"""Carburettor library: mixture maps and flow restriction.

Every number here is an assumption from typical period practice, not a
measurement. Equivalence ratio phi = (F/A) / (F/A)stoich; above 1 is rich.
Change these tables when you have jetting or exhaust-gas data.
"""
import math
from dataclasses import dataclass

# type: (phi at full throttle, phi at part-load cruise, phi at idle,
#        discharge coefficient at full bore, signal enrichment coefficient,
#        reference venturi velocity m/s)
# signal enrichment: fixed-venturi slide carbs meter less precisely when the
# venturi air speed is low (oversized carb at cruise), so phi rises by
#   k_sig * max(0, 1 - v_venturi / v_ref).  CV carbs hold the venturi speed up.
CARB_TYPES = {
    "amal_monobloc":   dict(wot=1.15, cruise=1.08, idle=1.25, cd=0.85, k_sig=0.08, v_ref=60.0),
    "amal_concentric": dict(wot=1.13, cruise=1.06, idle=1.22, cd=0.86, k_sig=0.07, v_ref=60.0),
    "mikuni_vm":       dict(wot=1.12, cruise=1.05, idle=1.20, cd=0.87, k_sig=0.06, v_ref=60.0),
    "dellorto_vhb":    dict(wot=1.12, cruise=1.05, idle=1.20, cd=0.85, k_sig=0.06, v_ref=60.0),
    "keihin_cvk":      dict(wot=1.10, cruise=0.98, idle=1.15, cd=0.80, k_sig=0.02, v_ref=60.0),
    "zenith_fixed":    dict(wot=1.12, cruise=1.05, idle=1.20, cd=0.82, k_sig=0.05, v_ref=60.0),
}


@dataclass
class Carb:
    type: str
    bore_mm: float
    n_cyl_fed: int = 1          # cylinders drawing through this carb
    duty: float = 0.35          # fraction of crank time the carb flows
    manifold_k: float = 0.0     # extra loss coefficient (velocity heads) of the manifold
    manifold_d_mm: float = 0.0  # runner bore for the manifold loss velocity
    phi_offset: float = 0.0     # user trim on mixture (e.g. +0.05 = 5% richer)

    @property
    def spec(self):
        return CARB_TYPES[self.type]

    @property
    def area(self):
        return math.pi / 4.0 * (self.bore_mm / 1000.0) ** 2

    def pressure_drop(self, mdot_mean_carb, rho):
        """Mean pressure drop (Pa) across carb + manifold for a mean mass flow
        through the carb (kg/s). Pulsating flow concentrated in a fraction
        `duty` of the cycle raises the mean drop by 1/duty."""
        if mdot_mean_carb <= 0:
            return 0.0
        cda = self.spec["cd"] * self.area
        dp = mdot_mean_carb ** 2 / (2.0 * rho * cda ** 2 * self.duty)
        if self.manifold_k > 0 and self.manifold_d_mm > 0:
            a_run = math.pi / 4.0 * (self.manifold_d_mm / 1000.0) ** 2
            m_run = mdot_mean_carb / self.n_cyl_fed
            # each runner flows only during its own cylinder's intake (~0.35)
            dp += self.manifold_k * m_run ** 2 / (2.0 * rho * a_run ** 2 * 0.35)
        return dp

    def venturi_velocity(self, mdot_mean_carb, rho):
        return mdot_mean_carb / (rho * self.area * self.duty)

    def phi(self, load_ratio, mdot_mean_carb, rho):
        """Equivalence ratio at a given load ratio (manifold pressure / full
        throttle manifold pressure) and carb flow."""
        s = self.spec
        lr = max(0.0, min(1.0, load_ratio))
        if lr >= 0.85:
            base = s["cruise"] + (s["wot"] - s["cruise"]) * (lr - 0.85) / 0.15
        elif lr >= 0.35:
            base = s["cruise"]
        else:
            base = s["idle"] + (s["cruise"] - s["idle"]) * (lr - 0.2) / 0.15 if lr > 0.2 else s["idle"]
        v = self.venturi_velocity(mdot_mean_carb, rho)
        base += s["k_sig"] * max(0.0, 1.0 - v / s["v_ref"]) * (1.0 if lr < 0.85 else 0.0)
        return base + self.phi_offset
