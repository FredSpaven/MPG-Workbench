"""Engine definition, operating-point solver and calibration."""
import math
import copy
import numpy as np

from . import kernels as K
from .carbs import Carb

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
        c = d.get("carb", {})
        self.carb = carb or Carb(**c)
        self.cal = dict(d.get("calibration", {}))
        self.cal.setdefault("cht", 1.0)
        self.cal.setdefault("fric_scale", 1.0)
        self.cal.setdefault("cd_scale", 1.0)
        self._xres = 0.08
        self._wot_cache = {}

    # ------------------------------------------------------------ helpers
    @property
    def cycles_per_rev(self):
        return 0.5 if self.stroke_type == "4s" else 1.0

    def fmep(self, pmax, rpm):
        f = self.d["friction"]
        sp = 2.0 * self.S * rpm / 60.0
        fm_bar = (f["A"] + f.get("B", 0.006) * pmax / 1e5 + f["C"] * sp + f.get("Q", 0.0) * sp ** 2)
        return fm_bar * 1e5 * self.cal["fric_scale"]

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
        return P_AMB + 0.02e5 + dp_rated * (mdot / m_ref) ** 2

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
        P[K.F_TIM] = T_AMB + d.get("intake_heating_K", 20.0)
        P[K.F_PEX] = p_ex; P[K.F_PHI] = phi
        P[K.F_CHT] = self.cal["cht"]; P[K.F_TW] = d.get("wall_T_K", 450.0)
        P[K.F_BURN] = burn; P[K.F_WA] = c.get("wiebe_a", 5.0); P[K.F_WM] = c.get("wiebe_m", 2.0)
        P[K.F_HEADF] = d.get("head_area_factor", 1.15)
        P[K.F_CA50] = c.get("ca50_atdc", 8.0)
        P[K.F_DTH] = 0.25; P[K.F_NCYC] = 4; P[K.F_TEX] = 800.0
        it = d.get("intake", {})
        P[K.F_RLEN] = it.get("runner_len_mm", 200.0) / 1000
        P[K.F_RDIA] = it.get("runner_d_mm", 0.9 * v["inlet_d_mm"]) / 1000
        P[K.F_RK] = it.get("loss_k", 1.0)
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
        P[K.T_DTH] = 0.25; P[K.T_NCYC] = 8; P[K.T_TEX] = 750.0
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
        pressure set by the carb restriction). Returns a dict."""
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

    def wot_pim(self, rpm):
        key = round(rpm)
        if key not in self._wot_cache:
            self.point(rpm, None)
        return self._wot_cache[key]

    def full_load(self, rpms):
        return [self.point(n) for n in rpms]

    def solve_torque(self, rpm, torque_req, tol=0.05):
        """Manifold pressure that gives the required brake torque (Nm)."""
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
            return self.point(rpm, None)["power"] / 1000.0 - power_kw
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
