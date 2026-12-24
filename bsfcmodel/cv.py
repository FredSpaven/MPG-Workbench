"""Constant-vacuum (CV) carburettor feeding a twin through a Y-manifold.

CVCarb holds the carb geometry and fitted unknowns; EngineCV runs the
twin-cylinder kernel (kernels_twin.cycle4_twin_cv) and reuses Engine's
calibration, idle search and torque solvers. The control input is the
butterfly opening s (0 = closed stop, 1 = wide open); the piston lift
follows the airflow.

Every number marked ASSUMED in the engine file is a placeholder until Dave
measures it (diaphragm, spring, needle).
"""
import math
from dataclasses import dataclass

import numpy as np

from . import kernels_twin as KT
from .engine import Engine
from .carbs import segment_area, SlideCarb


@dataclass
class CVCarb:
    bore_mm: float = 30.0
    # butterfly
    thr_closed_deg: float = 8.0      # plate angle at the closed stop (from the bore normal)
    shaft_mm: float = 5.0
    thr_leak_mm2: float = 1.0        # leak past the closed plate
    cd_thr: float = 0.80
    # venturi and CV piston
    cd_venturi: float = 0.85
    diaphragm_d_mm: float = 50.0     # effective diameter
    lift_start_kpa: float = 0.35     # venturi depression at which the piston starts to rise
    lift_full_kpa: float = 0.90      # depression for full lift
    lift_min_mm: float = 2.0         # piston resting on its stop
    lift_max_mm: float = 22.0
    slide_arch_width_mm: float = 0.0  # arched bottom edge (0 = flat); lift is measured at the top of the arch
    slide_arch_depth_mm: float = 0.0
    needle_metering_depth_mm: float = 0.0  # stepped needle jet: metering bore starts this far below the jet top
    jet_od_mm: float = 5.0           # needle-jet nozzle OD, for the proud-jet signal
    jet_proud_mm: float = 0.0        # nozzle height above the bore floor (0 = no extra signal)
    jet_tip_cp: float = 0.0          # -Cp at the nozzle's open end (free end of a short wall-mounted cylinder)
    meter_forward_only: bool = False  # diagnostic: no fuel metered on reverse flow
    tau_ms: float = 25.0             # piston response (damping hole)
    # fuel circuits (Keihin jet numbers are flow-rated, so jets are given in mm here)
    pilot_jet_mm: float = 0.38
    main_jet_mm: float = 1.20
    needle_mode: str = "ideal"
    needle_ann_ref_mm2: float = 0.5  # ideal mode: annulus at lift_ref_mm, fitted to cruise_phi
    lift_ref_mm: float = 5.0
    needle_raise_mm: float = 0.0     # shim under the needle clip: + = needle raised = richer
    needle_jet_mm: float = 2.60      # profile mode
    needle_d0_mm: float = 2.50
    needle_straight_mm: float = 6.0
    needle_taper: float = 0.030
    raise_from_taper: bool = False   # ideal shape, but needle_raise_mm acts through the measured taper
    needle_profile: tuple = ()      # needle_mode 'table': ((mm below jet top, diameter mm), ...) with the piston down
    needle_flow: float = 1.0         # measured-needle mode: flow factor on the annulus (air bleed, Cd), fitted to cruise_phi
    cd_jet: float = 0.75
    float_head_mm: float = 3.0
    # air bleeds (bleed = False keeps the older single-orifice circuits)
    bleed: bool = False
    main_air_jet_mm: float = 0.8     # air jet feeding the emulsion tube
    emulsion_holes: int = 8
    emulsion_hole_mm: float = 0.7
    pilot_air_jet_mm: float = 1.2
    cd_air: float = 0.75
    bleed_head_mm: float = 3.0       # fuel level to the lowest emulsion hole (bleed mode)
    # measured spring (optional; when spring_rate_n_m is set it replaces lift_start/full_kpa)
    spring_rate_n_m: float = 0.0
    spring_rest_force_n: float = 0.0  # force with the piston on its stop
    moving_mass_g: float = 0.0
    kappa_pilot: float = 0.1
    main_scale: float = 1.0
    fit_needle: bool = True
    idle_phi: float = 1.20
    cruise_phi: float = 1.10
    wot_phi: float = 1.12
    n_cyl_fed: int = 2
    type: str = "cv_twin"
    trim: float = 1.0

    @property
    def area(self):
        return math.pi / 4.0 * (self.bore_mm / 1000.0) ** 2

    def thr_cda(self, s):
        """Butterfly flow area: thin plate in a round bore,
        A = A_bore (1 - cos(theta) / cos(theta0)), capped by the shaft."""
        s = max(0.0, min(1.0, s))
        t0 = math.radians(self.thr_closed_deg)
        th = t0 + s * (math.pi / 2.0 - t0)
        a = self.area * (1.0 - math.cos(th) / math.cos(t0))
        a_max = self.area - self.bore_mm * self.shaft_mm * 1e-6
        return self.cd_thr * (min(a, a_max) + self.thr_leak_mm2 * 1e-6)

    def spring(self):
        """Diaphragm area, force at zero lift and rate, from the start/full
        depressions (the spring and piston weight are what set them)."""
        ad = math.pi / 4.0 * (self.diaphragm_d_mm / 1000.0) ** 2
        if self.spring_rate_n_m > 0.0:
            # force at h = 0 (the kernel's lift origin is the bore floor, the stop is at lift_min)
            k = self.spring_rate_n_m
            f0 = self.spring_rest_force_n + self.moving_mass_g / 1000.0 * 9.81 - k * self.lift_min_mm / 1000.0
            return ad, f0, k
        f0 = ad * self.lift_start_kpa * 1000.0
        k = ad * (self.lift_full_kpa - self.lift_start_kpa) * 1000.0 / (self.lift_max_mm / 1000.0)
        return ad, f0, k

    def needle_annulus_mm2(self, h_mm):
        """For reporting: needle annulus at a piston lift."""
        P = np.zeros(KT.W_NPAR)
        self._fill(P, 1.0)
        return KT.needle_annulus(P, h_mm / 1000.0) * 1e6

    def _fill(self, P, s):
        P[KT.W_ATHR] = self.thr_cda(s)
        P[KT.W_BORE] = self.bore_mm / 1000.0
        P[KT.W_CDV] = self.cd_venturi
        ad, f0, k = self.spring()
        P[KT.W_AD] = ad; P[KT.W_F0] = f0; P[KT.W_KSPR] = k
        P[KT.W_HMIN] = self.lift_min_mm / 1000.0; P[KT.W_HMAX] = self.lift_max_mm / 1000.0
        P[KT.W_TAU] = self.tau_ms / 1000.0
        P[KT.W_APJ] = self.cd_jet * math.pi / 4.0 * (self.pilot_jet_mm / 1000.0) ** 2 * self.trim
        P[KT.W_KPIL] = self.kappa_pilot
        P[KT.W_AMJ] = math.pi / 4.0 * (self.main_jet_mm / 1000.0) ** 2
        P[KT.W_HFL] = 740.0 * 9.81 * self.float_head_mm / 1000.0
        P[KT.W_NMODE] = {"ideal": 0.0, "profile": 1.0, "table": 2.0}[self.needle_mode]
        if self.needle_mode == "table":
            tab = sorted(self.needle_profile)[:8]
            for i, (x, dn) in enumerate(tab):
                P[KT.W_NTX + i] = x / 1000.0; P[KT.W_NTD + i] = dn / 1000.0
            P[KT.W_NTN] = len(tab)
        P[KT.W_NREF] = self.needle_ann_ref_mm2 * 1e-6
        P[KT.W_HREF] = self.lift_ref_mm / 1000.0
        P[KT.W_SHIM] = self.needle_raise_mm / 1000.0
        P[KT.W_NJ] = self.needle_jet_mm / 1000.0
        P[KT.W_ND0] = self.needle_d0_mm / 1000.0
        P[KT.W_NSTR] = self.needle_straight_mm / 1000.0
        P[KT.W_NTAP] = self.needle_taper
        P[KT.W_MSC] = self.main_scale * self.trim
        P[KT.W_CDJ] = self.cd_jet
        P[KT.W_NFAC] = self.needle_flow
        P[KT.W_SHG] = 1.0 if self.raise_from_taper else 0.0
        P[KT.W_CVMODE] = 1.0
        P[KT.W_ARW] = self.slide_arch_width_mm / 1000.0
        P[KT.W_ARD] = self.slide_arch_depth_mm / 1000.0
        P[KT.W_NMD] = self.needle_metering_depth_mm / 1000.0
        P[KT.W_JOD] = self.jet_od_mm / 1000.0
        P[KT.W_JPR] = self.jet_proud_mm / 1000.0
        P[KT.W_CPT] = self.jet_tip_cp
        P[KT.W_FWD] = 1.0 if self.meter_forward_only else 0.0
        P[KT.W_BLD] = 1.0 if self.bleed else 0.0
        a_aj = math.pi / 4.0 * (self.main_air_jet_mm / 1000.0) ** 2
        a_h = self.emulsion_holes * math.pi / 4.0 * (self.emulsion_hole_mm / 1000.0) ** 2
        P[KT.W_AAM] = self.cd_air / math.sqrt(1.0 / a_aj ** 2 + 1.0 / a_h ** 2)
        P[KT.W_HBL] = 740.0 * 9.81 * self.bleed_head_mm / 1000.0
        P[KT.W_AAP] = self.cd_air * math.pi / 4.0 * (self.pilot_air_jet_mm / 1000.0) ** 2


class SlideCarbY(SlideCarb):
    """One slide carb (Dell'Orto VHB style) feeding both cylinders through the
    Y-manifold: same circuits and fitted unknowns as SlideCarb, run in the
    twin kernel with the slide lift fixed by the throttle."""
    lift_min_mm = 0.0

    def _fill(self, P, s):
        P[KT.W_CVMODE] = 0.0
        P[KT.W_ATHR] = 1.0                         # no butterfly: the slide is the throttle
        P[KT.W_BORE] = self.bore_mm / 1000.0
        P[KT.W_CDV] = self._cd(s)
        P[KT.W_H0] = self.lift_mm(s) / 1000.0
        P[KT.W_CUT] = self.cutaway_mm / 1000.0
        P[KT.W_HMIN] = 0.0; P[KT.W_HMAX] = self.bore_mm / 1000.0
        P[KT.W_TAU] = 0.025; P[KT.W_AD] = 0.0; P[KT.W_F0] = 0.0; P[KT.W_KSPR] = 0.0
        P[KT.W_APJ] = self.pilot_cda()
        P[KT.W_KPIL] = self.kappa_pilot
        P[KT.W_AMJ] = math.pi / 4.0 * (self.main_jet / 1e5) ** 2
        P[KT.W_HFL] = self.float_head_pa()
        if self.needle_mode != "ideal":
            raise ValueError("SlideCarbY supports the ideal needle only")
        P[KT.W_NMODE] = 0.0
        P[KT.W_NREF] = self.needle_ann_ref_mm2 * 1e-6
        P[KT.W_HREF] = (max(self.lift_mm(self.s_ref), self.ideal_straight_mm) + self.cutaway_mm) / 1000.0
        P[KT.W_SHIM] = (self.clip - self.clip_ref) * self.notch_mm / 1000.0
        P[KT.W_MSC] = self.main_scale * self.trim
        P[KT.W_CDJ] = self.cd_jet
        P[KT.W_SHG] = 0.0; P[KT.W_NFAC] = 1.0


class EngineCV(Engine):
    """Twin with one CV carb on a Y-manifold. Engine file keys:
    carb.cv (CVCarb fields), intake.branch_len_mm / branch_d_mm / branch_k,
    intake.common_len_mm / common_d_mm / common_k, firing_offset_deg."""

    def __init__(self, d):
        c = dict(d["carb"])
        if "circuits" in c:
            carb = SlideCarbY(bore_mm=c["bore_mm"], **c["circuits"])
            carb.n_cyl_fed = 2
        else:
            carb = CVCarb(bore_mm=c.get("bore_mm", 30.0), **c.get("cv", {}))
        super().__init__(d, carb=carb)
        self.cmode = True
        self._lift_last = carb.lift_min_mm / 1000.0
        self.last = {}

    def _paramsW(self, rpm, phi, p_ex, burn):
        d = self.d; v = d["valves"]; c = d["combustion"]; it = d["intake"]
        P = np.zeros(KT.W_NPAR)
        P[KT.W_B] = self.B; P[KT.W_S] = self.S; P[KT.W_L] = self.L; P[KT.W_CR] = self.cr
        P[KT.W_DI] = v["inlet_d_mm"] / 1000; P[KT.W_DE] = v["exhaust_d_mm"] / 1000
        P[KT.W_LI] = v["inlet_lift_mm"] / 1000; P[KT.W_LE] = v["exhaust_lift_mm"] / 1000
        widen = v.get("widen_deg", 0.0)
        P[KT.W_IO] = v["io_btdc"] + widen; P[KT.W_IC] = v["ic_abdc"] + widen
        P[KT.W_EO] = v["eo_bbdc"] + widen; P[KT.W_EC] = v["ec_atdc"] + widen
        cds = self.cal["cd_scale"]
        P[KT.W_CDI] = v.get("cd_inlet", 0.65) * cds
        P[KT.W_CDE] = v.get("cd_exhaust", 0.70) * cds
        P[KT.W_API] = v.get("port_frac", 0.80) * math.pi / 4 * (v["inlet_d_mm"] / 1000) ** 2 * cds
        P[KT.W_APE] = v.get("port_frac", 0.80) * math.pi / 4 * (v["exhaust_d_mm"] / 1000) ** 2 * cds
        P[KT.W_RPM] = rpm
        P[KT.W_TIM] = self.t_amb + d.get("intake_heating_K", 20.0)
        P[KT.W_PEX] = p_ex; P[KT.W_PHI] = phi
        P[KT.W_CHT] = self.cal["cht"]; P[KT.W_TW] = self.wall_T_K
        P[KT.W_BURN] = burn; P[KT.W_WA] = c.get("wiebe_a", 5.0); P[KT.W_WM] = c.get("wiebe_m", 2.0)
        P[KT.W_HEADF] = d.get("head_area_factor", 1.15)
        P[KT.W_CA50] = self.ca50(rpm)
        P[KT.W_DTH] = 0.25; P[KT.W_NCYC] = 40; P[KT.W_TEX] = 800.0
        P[KT.W_LB] = it["branch_len_mm"] / 1000; P[KT.W_DB] = it["branch_d_mm"] / 1000
        P[KT.W_KB] = it.get("branch_k", 0.5)
        P[KT.W_LC] = it["common_len_mm"] / 1000; P[KT.W_DC] = it["common_d_mm"] / 1000
        P[KT.W_KC] = it.get("common_k", 1.0)
        P[KT.W_OFF] = d.get("firing_offset_deg", 270.0)
        P[KT.W_PAMB] = self.p_amb
        P[KT.W_H0] = self._lift_last
        self.carb._fill(P, self.slide)
        return P

    def _point_carb(self, rpm, slide, iters=4):
        iters = max(iters, 4)
        self.slide = max(0.0, min(1.0, slide))
        phi = getattr(self, "_phi_last", 1.1)
        p_ex = self.p_amb + 0.04e5
        cyc_s = rpm / 60.0 * self.cycles_per_rev
        r = None
        for i in range(iters):
            burn = self.burn_deg(rpm, self._xres, phi)
            r = KT.cycle4_twin_cv(self._paramsW(rpm, phi, p_ex, burn))
            self._imep_last = r[0]
            self._xres = 0.5 * self._xres + 0.5 * min(max(r[6], 0.02), 0.6)
            dlift = abs(r[13] - self._lift_last) if isinstance(self.carb, CVCarb) else 0.0
            self._lift_last = r[13]
            phi_new = r[9]
            mdot_cyl = max(r[7], 1e-9) * cyc_s
            p_ex = self.exhaust_p(mdot_cyl * self.n_cyl)
            done = abs(phi_new - phi) < 0.003 and dlift < 2e-4 and i > 0
            phi = phi_new
            if done:
                break
        self._phi_last = phi
        imep = r[0]
        self._p_ratio = r[10] / self.p_amb
        fm = self.fmep(r[3], rpm)
        bmep = imep - fm
        torque = bmep * self.vd / (4.0 * math.pi)
        power = torque * rpm * 2 * math.pi / 60.0
        fuel = r[5] * cyc_s * self.n_cyl
        bsfc = fuel * 3.6e9 / power if power > 50 else float("nan")
        from . import kernels as K
        return dict(rpm=rpm, slide=self.slide, p_im=r[10], phi=phi, imep=imep, fmep=fm,
                    bmep=bmep, torque=torque, power=power, fuel=fuel, bsfc=bsfc,
                    pmax=r[3], xres=r[6], air_trapped=r[4] * cyc_s * self.n_cyl,
                    vol_eff=r[7] / (self.p_amb / (287.0 * self.t_amb) * self.vd_cyl * (1 + phi / 14.6)),
                    pmep=r[2], backflow=r[11], pilot_share=r[12],
                    lift_mm=r[13] * 1000.0, dp_venturi_kpa=r[14] / 1000.0,
                    air_split=r[17] / max(r[18], 1e-12), fuel_balance=r[19], cycles=r[20],
                    q_wall=r[8] * fuel * K.LHV * K.eta_comb(phi),
                    p_fric=fm * self.vd * rpm / 120.0)

    def load_grid(self):
        # butterfly openings; area rises roughly with s^2 near closed
        return [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.13, 0.16, 0.20, 0.25,
                0.30, 0.40, 0.50, 0.65, 0.80, 1.0]

    def calibrate_carb(self, idle_rpm, rated_rpm, cruise_rpm=None, cruise_torque=None, n_iter=3):
        """As Engine.calibrate_carb, except that with a measured needle
        (profile mode) the needle position stays as given and the cruise
        anchor fits the needle-circuit flow factor instead."""
        cb = self.carb
        if cb.needle_mode == "ideal":
            return super().calibrate_carb(idle_rpm, rated_rpm, cruise_rpm, cruise_torque, n_iter)
        fit = cb.fit_needle
        cb.fit_needle = False
        for _ in range(n_iter):
            if fit and cruise_rpm:
                lo, hi = 0.02, 5.0
                for _k in range(18):
                    cb.needle_flow = (lo * hi) ** 0.5
                    r = self.solve_slide(cruise_rpm, cruise_torque)
                    if r["phi"] > cb.cruise_phi:
                        hi = cb.needle_flow
                    else:
                        lo = cb.needle_flow
            out = super().calibrate_carb(idle_rpm, rated_rpm, cruise_rpm, cruise_torque, n_iter=1)
        cb.fit_needle = fit
        out["needle_flow"] = cb.needle_flow
        return out


def make_engine(d):
    """Engine or EngineCV, from the engine file."""
    if "cv" in d.get("carb", {}) or "branch_len_mm" in d.get("intake", {}):
        return EngineCV(d)
    return Engine(d)
