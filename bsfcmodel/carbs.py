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


# ---------------------------------------------------------------------------
# Circuit model of a slide carburettor, evaluated inside the crank-angle loop.
# Geometry here; the instantaneous metering is in kernels.cycle4 (carb mode).
# One carb per cylinder for now (n_cyl_fed = 1). A shared carb feeding two
# runners through a Y-junction (the Keihin setup) needs both cylinders in
# one kernel call with a junction volume between the carb and the runners;
# the carb geometry methods here are written to be reused for that. CV
# carbs will add the piston force balance (diaphragm, spring) to set lift.

def segment_area(d, h):
    """Open area (m2) of a round bore of diameter d below a flat slide at lift h."""
    r = d / 2.0
    h = max(0.0, min(h, d))
    return r * r * math.acos((r - h) / r) - (r - h) * math.sqrt(max(2 * r * h - h * h, 0.0))


@dataclass
class SlideCarb:
    """Dell'Orto-style slide carb. Jet sizes in Dell'Orto units (1/100 mm),
    other lengths in mm. Values marked PLACEHOLDER in the engine file await
    the workshop manual."""
    bore_mm: float
    pilot_jet: float = 45.0
    main_jet: float = 102.0
    needle_jet_mm: float = 2.60
    needle_d0_mm: float = 2.50          # straight-section diameter
    needle_straight_mm: float = 10.0    # length of straight section below the clip datum
    needle_taper: float = 0.035         # diameter reduction per mm of lift (mm/mm)
    clip: int = 3
    clip_ref: int = 3
    notch_mm: float = 1.0
    cutaway_mm: float = 4.0
    slide_stop_mm: float = 0.0          # minimum lift set by the slide-stop screw
    cd_gap: float = 0.65                # small openings
    cd_gap_open: float = 0.85           # slide fully up (clear bore)
    needle_mode: str = "ideal"          # "ideal" while the needle is unknown, "profile" for a real taper
    needle_ann_ref_mm2: float = 0.5     # ideal mode: annulus at s_ref, fitted to cruise_phi
    s_ref: float = 0.25
    ideal_straight_mm: float = 0.0      # ideal mode: needle straight section (lift at which taper starts)
    cd_jet: float = 0.75
    float_head_mm: float = 3.0
    kappa_pilot: float = 0.1            # pilot flow factor (air bleed), fitted to idle_phi
    cruise_phi: float = 1.10            # anchor for the needle diameter while jetting is unknown
    fit_needle: bool = True             # fit needle_d0_mm to cruise_phi (placeholder jetting)
    main_scale: float = 1.0             # needle/main flow scale, fitted to wot_phi
    trim: float = 1.0                   # overall fuel trim (all circuits)
    idle_phi: float = 1.20
    wot_phi: float = 1.12
    n_cyl_fed: int = 1
    type: str = "slide_circuit"
    phi_offset: float = 0.0             # unused here; kept for interface compatibility

    @property
    def area(self):
        return math.pi / 4.0 * (self.bore_mm / 1000.0) ** 2

    def lift_mm(self, s):
        """Slide lift for opening s (0..1). The slide stop (throttle stop
        screw) sets a minimum lift."""
        return max(max(0.0, min(1.0, s)) * self.bore_mm, self.slide_stop_mm)

    def gap_cda(self, s):
        """Effective controlling gap (outlet edge of the slide) plus a small
        leak past the slide (ASSUMED 1 mm2)."""
        h = self.lift_mm(s)
        return self._cd(s) * (segment_area(self.bore_mm / 1000.0, h / 1000.0) + 1e-6)

    def _cd(self, s):
        s = max(0.0, min(1.0, s))
        return self.cd_gap + (self.cd_gap_open - self.cd_gap) * s

    def needle_cda(self, s):
        """Flow area over the needle jet, under the cutaway side of the slide:
        lift plus cutaway depth. A bigger cutaway lowers the needle signal."""
        h = min(self.lift_mm(s) + self.cutaway_mm, self.bore_mm)
        return self._cd(s) * (segment_area(self.bore_mm / 1000.0, h / 1000.0) + 1e-6)

    def _needle_lift(self, s):
        return max(self.lift_mm(s) + (self.clip - self.clip_ref) * self.notch_mm, 0.0)

    def annulus_m2(self, s):
        """Needle-jet annulus. 'ideal': a needle shaped so the needle circuit
        alone holds a constant mixture with lift (annulus proportional to
        the flow area over the jet); a clip notch shifts it by notch_mm.
        'profile': straight section then linear taper."""
        if self.needle_mode == "ideal":
            def a_needle(h_mm):
                h = min(h_mm + self.cutaway_mm, self.bore_mm)
                return segment_area(self.bore_mm / 1000.0, h / 1000.0) + 1e-6
            # straight section: below ideal_straight_mm of lift the annulus is fixed
            ref = a_needle(max(self.lift_mm(self.s_ref), self.ideal_straight_mm))
            x = max(self._needle_lift(s), self.ideal_straight_mm)
            return self.needle_ann_ref_mm2 * 1e-6 * a_needle(x) / ref
        dn = self.needle_jet_mm / 1000.0
        d = self.needle_d_mm(s) / 1000.0
        return max(math.pi / 4.0 * (dn * dn - d * d), 1e-12)

    def needle_d_mm(self, s):
        x = self.lift_mm(s) + (self.clip - self.clip_ref) * self.notch_mm
        if x <= self.needle_straight_mm:
            return self.needle_d0_mm
        return max(self.needle_d0_mm - self.needle_taper * (x - self.needle_straight_mm), 0.5)

    def main_cda(self, s):
        """Needle annulus and main jet in series (m2, includes Cd and scales)."""
        a_ann = self.annulus_m2(s)
        a_mj = math.pi / 4.0 * (self.main_jet / 1e5) ** 2
        a_ser = 1.0 / math.sqrt(1.0 / a_ann ** 2 + 1.0 / a_mj ** 2)
        return self.cd_jet * a_ser * self.main_scale * self.trim

    def pilot_cda(self):
        return self.cd_jet * math.pi / 4.0 * (self.pilot_jet / 1e5) ** 2 * self.trim

    def float_head_pa(self):
        return 740.0 * 9.81 * self.float_head_mm / 1000.0
