"""Engine definition, operating-point solver and calibration."""
import math
import copy
import numpy as np

from . import kernels as K
from .carbs import Carb, SlideCarb

P_AMB = 101325.0
T_AMB = 293.15
RHO_AMB = P_AMB / (K.R_GAS * T_AMB)


class Engine:
    """Built from a plain dict (loaded from YAML). See engines/*.yaml."""

    def __init__(self, d, carb=None):
        self.d = copy.deepcopy(d)
        self.name = d["name"]
        self.stroke_type = d["cycle"]          # "4s" or "2s"
        self.n_cyl = d.get("n_cyl", 1)
        self.B = d["bore_mm"] / 1000.0
        self.S = d["stroke_mm"] / 1000.0
        self.L = d.get("rod_mm", 2.0 * d["stroke_mm"]) / 1000.0
        self.cr = d["cr"]
        self.vd_cyl = math.pi / 4 * self.B ** 2 * self.S
        self.vd = self.vd_cyl * self.n_cyl
        c = dict(d.get("carb", {}))
        self.cmode = "circuits" in c
        if carb is not None:
            self.carb = carb
        elif self.cmode:
            self.carb = SlideCarb(bore_mm=c["bore_mm"], n_cyl_fed=c.get("n_cyl_fed", 1), **c["circuits"])
        else:
            self.carb = Carb(**c)
        self.slide = 1.0
        self.cal = dict(d.get("calibration", {}))
        self.cal.setdefault("cht", 1.0)
        self.cal.setdefault("fric_scale", 1.0)
        self.cal.setdefault("cd_scale", 1.0)
        self.visc_factor = 1.0       # friction multiplier from oil viscosity (thermal model)
        self.wall_T_K = d.get("wall_T_K", 450.0)
        amb = d.get("ambient", {})
        self.t_amb = 273.15 + amb.get("T_C", T_AMB - 273.15)
        self.p_amb = amb.get("p_kPa", P_AMB / 1000.0) * 1000.0
        self._xres = 0.08
        self._wot_cache = {}

    # ------------------------------------------------------------ helpers
    @property
    def cycles_per_rev(self):
        return 0.5 if self.stroke_type == "4s" else 1.0

    def fmep(self, pmax, rpm):
        f = self.d["friction"]
        if f.get("model") == "sandoval_heywood":
            from .friction import fmep_pa, NU_REF as NU_REF_SH
            g = dict(f["geometry"], B=self.B * 1000, S=self.S * 1000, n_cyl=self.n_cyl, cr=self.cr)
            pr = getattr(self, "_p_ratio", 1.0)
            # viscosity enters the hydrodynamic terms directly: from the thermal
            # model's oil temperature when it runs, else the file's fixed ratio
            nu = getattr(self, "oil_nu_cSt", None)
            vr = nu / NU_REF_SH if nu else f.get("visc_ratio", 1.0)
            return fmep_pa(g, rpm, pr, vr) * self.cal["fric_scale"]
        sp = 2.0 * self.S * rpm / 60.0
        fm_bar = (f["A"] + f.get("B", 0.006) * pmax / 1e5 + f["C"] * sp + f.get("Q", 0.0) * sp ** 2)
        return fm_bar * 1e5 * self.cal["fric_scale"] * self.visc_factor

    def ca50(self, rpm):
        """Crank angle of 50% burnt. With a `spark` block it follows the
        ignition: CA50 = burn span - advance, not earlier than the best
        phasing ca50_atdc. Load is the previous pass's IMEP over full_imep_bar."""
        c = self.d["combustion"]
        best = c.get("ca50_atdc", 8.0)
        s = c.get("spark")
        if not s:
            return best
        adv = s["static_deg"] + s["auto_deg"] * min(max((rpm - s["start_rpm"]) / (s["full_rpm"] - s["start_rpm"]), 0.0), 1.0)
        load = min(max(getattr(self, "_imep_last", 3e5) / (s["full_imep_bar"] * 1e5), 0.0), 1.0)
        span = s["span_deg"] * (rpm / 8100.0) ** 0.2 + s["light_load_deg"] * (1.0 - load)
        return min(max(span - adv, best), s["latest_ca50"])

    def burn_deg(self, rpm, xres, phi):
        c = self.d["combustion"]
        b = c["burn_deg"] * (rpm / 3000.0) ** 0.2
        b *= 1.0 + 1.5 * max(xres - 0.08, 0.0)
        b *= 1.0 + 3.0 * (phi - 1.1) ** 2
        return min(b, 120.0)

    def exhaust_p(self, mdot):
        ex = self.d.get("exhaust", {})
        dp_rated = ex.get("dp_rated_bar", 0.06) * 1e5
        m_ref = self.d.get("ref_mdot", None)
        if m_ref is None:
            rpm_r = self.d.get("rated_rpm", 6000)
            m_ref = RHO_AMB * self.vd * rpm_r / 60.0 * self.cycles_per_rev * 0.85
            self.d["ref_mdot"] = m_ref
        return self.p_amb + 0.02e5 + dp_rated * (mdot / m_ref) ** 2

    # ------------------------------------------------------------ kernels
    def _params4(self, rpm, p_im, phi, p_ex, burn):
        d = self.d; v = d["valves"]; c = d["combustion"]
        P = np.zeros(K.F_NPAR)
        P[K.F_B] = self.B; P[K.F_S] = self.S; P[K.F_L] = self.L; P[K.F_CR] = self.cr
        P[K.F_DI] = v["inlet_d_mm"] / 1000; P[K.F_DE] = v["exhaust_d_mm"] / 1000
        P[K.F_LI] = v["inlet_lift_mm"] / 1000; P[K.F_LE] = v["exhaust_lift_mm"] / 1000
        # timings given at a check lift are widened to zero-lift events
        widen = v.get("widen_deg", 0.0)
        P[K.F_IO] = v["io_btdc"] + widen; P[K.F_IC] = v["ic_abdc"] + widen
        P[K.F_EO] = v["eo_bbdc"] + widen; P[K.F_EC] = v["ec_atdc"] + widen
        cds = self.cal["cd_scale"]
        P[K.F_CDI] = v.get("cd_inlet", 0.65) * cds
        P[K.F_CDE] = v.get("cd_exhaust", 0.70) * cds
        P[K.F_API] = v.get("port_frac", 0.80) * math.pi / 4 * (v["inlet_d_mm"] / 1000) ** 2 * cds
        P[K.F_APE] = v.get("port_frac", 0.80) * math.pi / 4 * (v["exhaust_d_mm"] / 1000) ** 2 * cds
        P[K.F_RPM] = rpm; P[K.F_PIM] = p_im
        P[K.F_TIM] = self.t_amb + d.get("intake_heating_K", 20.0)
        P[K.F_PEX] = p_ex; P[K.F_PHI] = phi
        P[K.F_CHT] = self.cal["cht"]; P[K.F_TW] = self.wall_T_K
        P[K.F_BURN] = burn; P[K.F_WA] = c.get("wiebe_a", 5.0); P[K.F_WM] = c.get("wiebe_m", 2.0)
        P[K.F_HEADF] = d.get("head_area_factor", 1.15)
        P[K.F_CA50] = self.ca50(rpm)
        P[K.F_DTH] = 0.25; P[K.F_NCYC] = 4; P[K.F_TEX] = 800.0
        it = d.get("intake", {})
        P[K.F_RLEN] = it.get("runner_len_mm", 200.0) / 1000
        P[K.F_RDIA] = it.get("runner_d_mm", 0.9 * v["inlet_d_mm"]) / 1000
        P[K.F_RK] = it.get("loss_k", 1.0)
        if self.cmode:
            cb = self.carb
            P[K.F_CMODE] = 1.0; P[K.F_PAMB] = self.p_amb
            P[K.F_AGAP] = cb.gap_cda(self.slide)
            P[K.F_APJ] = cb.pilot_cda(); P[K.F_KPIL] = cb.kappa_pilot
            P[K.F_AME] = cb.main_cda(self.slide); P[K.F_HFL] = cb.float_head_pa()
            P[K.F_ANEED] = cb.needle_cda(self.slide)
        return P

    def _params2(self, rpm, p_im, phi, p_ex, burn):
        d = self.d; pt = d["ports"]; c = d["combustion"]
        P = np.zeros(K.T_NPAR)
        P[K.T_B] = self.B; P[K.T_S] = self.S; P[K.T_L] = self.L; P[K.T_CR] = self.cr
        P[K.T_EXO] = pt["exhaust_open_atdc"]; P[K.T_TRO] = pt["transfer_open_atdc"]
        P[K.T_INO] = pt["inlet_half_dur"]
        P[K.T_WEX] = pt["exhaust_width_frac"] * self.B
        P[K.T_WTR] = pt["transfer_width_frac"] * self.B
        P[K.T_WIN] = pt["inlet_width_frac"] * self.B
        P[K.T_HIN] = pt.get("inlet_height_mm", 25.0) / 1000
        P[K.T_VCCB] = self.vd_cyl / (pt["crankcase_cr"] - 1.0)
        P[K.T_CDP] = pt.get("cd_port", 0.65) * self.cal["cd_scale"]
        P[K.T_RPM] = rpm; P[K.T_PIM] = p_im
        P[K.T_TIM] = T_AMB + d.get("intake_heating_K", 25.0)
        P[K.T_PEX] = p_ex; P[K.T_PHI] = phi
        P[K.T_CHT] = self.cal["cht"]; P[K.T_TW] = d.get("wall_T_K", 480.0)
        P[K.T_BURN] = burn; P[K.T_WA] = c.get("wiebe_a", 5.0); P[K.T_WM] = c.get("wiebe_m", 2.0)
        P[K.T_HEADF] = d.get("head_area_factor", 1.2)
        P[K.T_CA50] = c.get("ca50_atdc", 9.0)
        P[K.T_SC] = pt.get("short_circuit", 0.20)
        # the inlet port can never flow more than the carb throat
        P[K.T_AIMAX] = 1.2 * self.carb.area
        P[K.T_PD] = pt.get("displacement_frac", 0.0)
        it = d.get("intake")
        if it:
            P[K.T_RLEN] = it["runner_len_mm"] / 1000
            P[K.T_RAREA] = math.pi / 4 * (it["runner_d_mm"] / 1000) ** 2
            P[K.T_RK] = it.get("loss_k", 1.0)
        P[K.T_DTH] = 0.25; P[K.T_NCYC] = 12; P[K.T_TEX] = 750.0
        return P

    def _run(self, rpm, p_im, phi, p_ex):
        burn = self.burn_deg(rpm, self._xres, phi)
        if self.stroke_type == "4s":
            r = K.cycle4(self._params4(rpm, p_im, phi, p_ex, burn))
        else:
            r = K.cycle2(self._params2(rpm, p_im, phi, p_ex, burn))
        self._xres = 0.5 * self._xres + 0.5 * min(max(r[6], 0.02), 0.6)
        return r

    # ------------------------------------------------------------ public
    def point(self, rpm, p_im=None, iters=4):
        """Evaluate one operating point. p_im None = full throttle (manifold
        pressure set by the carb restriction). Returns a dict.
        For a circuit carb the second argument is the slide opening (0..1)."""
        if self.cmode:
            return self._point_carb(rpm, 1.0 if p_im is None else p_im, iters)
        wot = p_im is None
        p = P_AMB - 1500.0 if wot else p_im
        mdot_carb = 0.0
        p_ex = P_AMB + 0.04e5
        r = None
        p_wot = self.wot_pim(rpm) if not wot else None
        for i in range(iters):
            lr = 1.0 if wot else p / p_wot
            phi = self.carb.phi(lr, mdot_carb, RHO_AMB)
            r = self._run(rpm, p, phi, p_ex)
            m_in = max(r[7], 1e-9)
            cyc_s = rpm / 60.0 * self.cycles_per_rev
            mdot_cyl = m_in * cyc_s
            mdot_carb = mdot_cyl * self.carb.n_cyl_fed
            p_ex = self.exhaust_p(mdot_cyl * self.n_cyl)
            if wot:
                dp = self.carb.pressure_drop(mdot_carb, RHO_AMB)
                p_new = max(P_AMB - dp, 0.4 * P_AMB)
                p = 0.5 * p + 0.5 * p_new
        imep = r[0]
        fm = self.fmep(r[3], rpm)
        bmep = imep - fm
        k = 4.0 * math.pi if self.stroke_type == "4s" else 2.0 * math.pi
        torque = bmep * self.vd / k
        power = torque * rpm * 2 * math.pi / 60.0
        cyc_s = rpm / 60.0 * self.cycles_per_rev
        fuel = r[5] * cyc_s * self.n_cyl          # kg/s
        bsfc = fuel * 3.6e9 / power if power > 50 else float("nan")
        out = dict(rpm=rpm, p_im=p, phi=phi, imep=imep, fmep=fm, bmep=bmep,
                   torque=torque, power=power, fuel=fuel, bsfc=bsfc, pmax=r[3],
                   xres=r[6], air_trapped=r[4] * cyc_s * self.n_cyl,
                   vol_eff=r[7] / (RHO_AMB * self.vd_cyl * (1 + phi / 14.6)))
        if self.stroke_type == "2s":
            out["trapping_eff"] = r[8]
            out["delivery_ratio"] = r[9] / (RHO_AMB * self.vd_cyl)
        else:
            out["pmep"] = r[2]
        if wot:
            self._wot_cache[round(rpm)] = p
        return out

    def _point_carb(self, rpm, slide, iters=4):
        self.slide = max(0.0, min(1.0, slide))
        phi = getattr(self, "_phi_last", 1.1)
        p_ex = self.p_amb + 0.04e5
        cyc_s = rpm / 60.0 * self.cycles_per_rev
        for i in range(iters):
            burn = self.burn_deg(rpm, self._xres, phi)
            P = self._params4(rpm, 0.7 * self.p_amb, phi, p_ex, burn)
            r = K.cycle4(P)
            self._imep_last = r[0]
            self._xres = 0.5 * self._xres + 0.5 * min(max(r[6], 0.02), 0.6)
            phi_new = r[9]
            mdot_cyl = max(r[7], 1e-9) * cyc_s
            p_ex = self.exhaust_p(mdot_cyl * self.n_cyl)
            if abs(phi_new - phi) < 0.003 and i > 0:
                phi = phi_new
                break
            phi = phi_new
        self._phi_last = phi
        imep = r[0]
        self._p_ratio = r[10] / self.p_amb
        fm = self.fmep(r[3], rpm)
        bmep = imep - fm
        torque = bmep * self.vd / (4.0 * math.pi)
        power = torque * rpm * 2 * math.pi / 60.0
        fuel = r[5] * cyc_s * self.n_cyl
        bsfc = fuel * 3.6e9 / power if power > 50 else float("nan")
        return dict(rpm=rpm, slide=self.slide, p_im=r[10], phi=phi, imep=imep, fmep=fm,
                    bmep=bmep, torque=torque, power=power, fuel=fuel, bsfc=bsfc,
                    pmax=r[3], xres=r[6], air_trapped=r[4] * cyc_s * self.n_cyl,
                    vol_eff=r[7] / (RHO_AMB * self.vd_cyl * (1 + phi / 14.6)),
                    pmep=r[2], backflow=r[11], pilot_share=r[12],
                    q_wall=r[8] * fuel * K.LHV * K.eta_comb(phi),   # r[8] is a share of released heat
                    p_fric=fm * self.vd * rpm / 120.0)

    def load_grid(self):
        """Default part-load grid: slide openings for a circuit carb,
        fractions of WOT manifold pressure otherwise."""
        if self.cmode:
            return [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.13, 0.16, 0.20, 0.25,
                    0.30, 0.40, 0.50, 0.65, 0.80, 1.0]
        return [0.16, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    def calibrate_carb(self, idle_rpm, rated_rpm, cruise_rpm=None, cruise_torque=None, n_iter=3):
        """Fit the unknowns of the circuit carb to assumed anchor mixtures:
          pilot air-bleed factor  -> idle_phi at idle rpm, zero brake torque
          needle straight diameter -> cruise_phi at a road-load cruise point
                                      (only while the jetting is a placeholder)
          needle/main flow scale  -> wot_phi at rated rpm, full throttle
        All three targets are assumptions stated in the engine file."""
        cb = self.carb
        for _ in range(n_iter):
            # pilot flow factor: bisection so the idle point (first slide
            # opening giving zero brake torque at idle rpm) has idle_phi
            lo, hi = 1e-5, 1.0
            for _k in range(16):
                cb.kappa_pilot = (lo * hi) ** 0.5
                r = self.idle_point(idle_rpm)
                if r["phi"] > cb.idle_phi:
                    hi = cb.kappa_pilot
                else:
                    lo = cb.kappa_pilot
            if cb.fit_needle and cruise_rpm:
                ideal = cb.needle_mode == "ideal"
                lo, hi = (0.02, 5.0) if ideal else (cb.needle_jet_mm - 0.8, cb.needle_jet_mm - 0.01)
                for _k in range(18):
                    x = (lo * hi) ** 0.5 if ideal else 0.5 * (lo + hi)
                    if ideal:
                        cb.needle_ann_ref_mm2 = x
                    else:
                        cb.needle_d0_mm = x
                    r = self.solve_slide(cruise_rpm, cruise_torque)
                    rich = r["phi"] > cb.cruise_phi
                    # ideal: bigger annulus is richer; profile: fatter needle is leaner
                    if rich == ideal:
                        hi = x
                    else:
                        lo = x
            for _k in range(3):
                w = self.point(rated_rpm, 1.0, iters=6)
                cb.main_scale *= cb.wot_phi / w["phi"]
        self.s_idle = self.idle_point(idle_rpm)["slide"]
        out = dict(kappa_pilot=cb.kappa_pilot, main_scale=cb.main_scale,
                   needle_d0_mm=cb.needle_d0_mm, needle_ann_ref_mm2=cb.needle_ann_ref_mm2,
                   s_idle=self.s_idle,
                   idle_phi=self.point(idle_rpm, self.s_idle)["phi"],
                   wot_phi=self.point(rated_rpm, 1.0, iters=6)["phi"])
        if cruise_rpm:
            out["cruise_phi"] = self.solve_slide(cruise_rpm, cruise_torque)["phi"]
        return out

    def idle_point(self, rpm, step=0.0025, s_max=0.1):
        """Smallest slide opening that gives zero brake torque (the lowest
        crossing; a lean branch at larger openings is ignored)."""
        prev_s, prev = 0.0, self.point(rpm, 0.0, iters=5)
        if prev["torque"] >= 0.0:
            return prev
        s = step
        while s <= s_max:
            r = self.point(rpm, s, iters=5)
            if r["torque"] >= 0.0:
                lo, hi = prev_s, s
                for _ in range(10):
                    mid = 0.5 * (lo + hi)
                    r = self.point(rpm, mid, iters=5)
                    if r["torque"] >= 0.0:
                        hi = mid
                    else:
                        lo = mid
                return self.point(rpm, hi, iters=5)
            prev_s = s
            s += step
        return r

    def solve_slide(self, rpm, torque_req, tol=0.05):
        lo, hi = 0.0, 1.0
        r = None
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            r = self.point(rpm, mid, iters=3)
            if r["torque"] > torque_req:
                hi = mid
            else:
                lo = mid
            if abs(r["torque"] - torque_req) < tol:
                break
        return r

    def wot_pim(self, rpm):
        key = round(rpm)
        if key not in self._wot_cache:
            self.point(rpm, None)
        return self._wot_cache[key]

    def full_load(self, rpms):
        return [self.point(n) for n in rpms]

    def solve_torque(self, rpm, torque_req, tol=0.05):
        """Manifold pressure (or slide opening) that gives the required brake torque (Nm)."""
        if self.cmode:
            top = self.point(rpm, 1.0)
            if torque_req > top["torque"]:
                return None
            return self.solve_slide(rpm, torque_req, tol)
        hi = self.wot_pim(rpm)
        top = self.point(rpm, None)
        if torque_req > top["torque"]:
            return None
        lo = 0.15 * P_AMB
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            r = self.point(rpm, mid, iters=3)
            if r["torque"] > torque_req:
                hi = mid
            else:
                lo = mid
            if abs(r["torque"] - torque_req) < tol:
                return r
        return r

    def map(self, rpms, load_fracs):
        """Part-load map: grid of rpm x manifold-pressure fraction of WOT."""
        rows = []
        if self.cmode:
            for n in rpms:
                for f in load_fracs:
                    rows.append(self.point(n, f, iters=3))
            return rows
        for n in rpms:
            pw = self.wot_pim(n)
            for f in load_fracs:
                pim = None if f >= 0.999 else pw * f
                r = self.point(n, pim, iters=3 if pim else 4)
                rows.append(r)
        return rows

    def calibrate(self, power_kw, rpm, knob="cht", lo=0.2, hi=5.0):
        """Fit one efficiency knob so brake power at rpm equals power_kw."""
        def f(x):
            self.cal[knob] = x
            self._wot_cache.clear()
            return self.point(rpm, None, iters=6)["power"] / 1000.0 - power_kw
        flo, fhi = f(lo), f(hi)
        if flo * fhi > 0:
            # out of range: keep the nearer end and report
            self.cal[knob] = lo if abs(flo) < abs(fhi) else hi
            self._wot_cache.clear()
            return False, self.cal[knob]
        a, b = lo, hi
        for _ in range(25):
            m = 0.5 * (a + b)
            fm = f(m)
            if abs(fm) < 0.01 * power_kw:
                break
            if (fm > 0) == (flo > 0):
                a, flo = m, fm
            else:
                b = m
        self._wot_cache.clear()
        return True, self.cal[knob]
