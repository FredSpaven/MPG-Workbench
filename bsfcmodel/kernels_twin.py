"""Twin-cylinder crank-angle kernel: one constant-vacuum (CV) carburettor
feeding two cylinders through a common pipe, a Y-junction and two branch
runners (the Keihin CVK setup on the V35).

Flow path:
  atmosphere -> CV venturi (piston lift h) -> butterfly -> common pipe
  (inertial column) -> junction volume -> branch runner i (inertial column)
  -> port volume i -> inlet valve i -> cylinder i

Cylinder physics are the same as kernels.cycle4 (single zone, Woschni,
Wiebe, gamma(T)). The piston lift is set by a force balance on the
diaphragm: depression under the piston (venturi) x diaphragm area against
spring preload + rate x lift + piston weight, with a first-order lag that
stands in for the damping hole. Fuel is metered every step:
  needle/main : from the venturi depression (|flow|, so reverse flow at the
                carb is metered again), needle annulus a function of lift
  pilot       : from the total depression across the carb (outlets at the
                butterfly edge), with an air-bleed flow factor
Both cylinders burn the mixture the carb metered over the previous cycle.
No wave dynamics beyond the lumped inertia of the pipes.
"""
import math
import numpy as np
from numba import njit

# Compiled code is cached per file and includes eta_comb from kernels.py, so
# change this number whenever eta_comb changes, or an old cache stays in use.
KERNEL_REV = 3   # 3: rich release matched to equilibrium-cycle work per kg of air (2026-12-23)

from .kernels import (R_GAS, LHV, AFR_ST, gamma_of, orifice, piston_x, lift_profile,
                      eta_comb, woschni_h, RHO_F, CHOKE_K)

# parameter indices (cylinder/valve/combustion part matches kernels.F_* 0..30)
(W_B, W_S, W_L, W_CR, W_DI, W_DE, W_LI, W_LE, W_IO, W_IC, W_EO, W_EC,
 W_CDI, W_CDE, W_RPM, W_TIM, W_PEX, W_PHI, W_CHT, W_TW, W_BURN,
 W_WA, W_WM, W_HEADF, W_CA50, W_API, W_APE, W_DTH, W_NCYC, W_TEX) = range(30)
# intake system
(W_LB, W_DB, W_KB, W_LC, W_DC, W_KC, W_OFF, W_PAMB) = range(30, 38)
# carb: butterfly CdA, venturi bore, venturi Cd, CV piston
(W_ATHR, W_BORE, W_CDV, W_AD, W_F0, W_KSPR, W_HMIN, W_HMAX, W_TAU, W_H0) = range(38, 48)
# fuel: pilot CdA, pilot factor, main jet CdA, float head, needle mode + params
(W_APJ, W_KPIL, W_AMJ, W_HFL, W_NMODE, W_NREF, W_HREF, W_SHIM, W_NJ, W_ND0, W_NSTR, W_NTAP, W_MSC, W_CDJ) = range(48, 62)
W_NFAC = 62          # needle-circuit flow factor (air bleed, jet Cd), measured-needle mode
W_SHG = 63           # 1: ideal needle shape, but a raise changes it as the measured taper would
W_CVMODE = 64        # 1: CV piston (lift from force balance); 0: slide carb (lift fixed by the throttle)
W_CUT = 65           # slide cutaway (m): the needle jet sees lift + cutaway; 0 for the CV
W_BLD = 66           # 1: air-bled circuits (main air jet into the emulsion tube, pilot air jet)
W_AAM = 67           # main air bleed CdA (m2): air jet in series with the emulsion holes
W_AAP = 68           # pilot air bleed CdA (m2)
W_NTX = 69          # needle table mode (W_NMODE = 2): 8 stations, distance below the jet top
W_NTD = 77          #   with the piston down (m), and the needle diameter there (m)
W_NTN = 85          # number of stations used
W_HBL = 86          # bleed mode: fuel head (Pa) from the float level to the lowest bleed hole;
                    #   above it the column is foam, so the full head to the jet top no longer applies
W_ARW = 87          # CV slide bottom edge: width of the central arch (m), 0 = flat edge
W_ARD = 88          #   and its depth (m); the lift h is measured at the top of the arch
W_NMD = 89          # stepped needle jet: depth (m) below the jet top of the metering bore; the needle
                    #   is read there (table mode). The fuel head stays referenced to the jet top
W_JOD = 90          # needle-jet nozzle outside diameter (m), for the proud-jet signal
W_JPR = 91          # nozzle height above the bore floor (m); 0 = flush, no extra signal
W_CPT = 92          # suction at the nozzle's open end, -Cp of a wall-mounted short cylinder's free end
W_FWD = 93          # diagnostic: 1 = meter fuel on forward carb flow only (0 = |flow|, reverse flow metered again)
W_NPAR = 94
A_PILOT_OUT_REF = 5e-6   # pilot outlet CdA = kappa_pilot x this (m2), fitted to idle_phi in bleed mode


@njit(cache=True)
def bled_jet(dp_sig, a_fuel, a_air, a_out, head, rho_a):
    """Air-bled fuel circuit. Fuel enters a well through a jet (CdA a_fuel)
    from the float bowl, against the fuel head; air enters through the bleed
    (CdA a_air) from the bellmouth; the foam leaves through the outlet
    (CdA a_out) to a point at depression dp_sig. The well depression w is
    found by bisection so inflow equals outflow, the foam taken as a
    homogeneous mixture. Returns (fuel mass flow, bleed air mass flow)."""
    if dp_sig <= 0.0 or a_out <= 0.0:
        return 0.0, 0.0
    lo = 0.0; hi = dp_sig
    mf = 0.0; ma = 0.0
    for _ in range(22):
        w = 0.5 * (lo + hi)
        mf = a_fuel * math.sqrt(2.0 * RHO_F * (w - head)) if w > head else 0.0
        ma = a_air * math.sqrt(2.0 * rho_a * w)
        q = mf / RHO_F + ma / rho_a              # volume flow of foam
        mt = mf + ma
        # outlet capacity at drop (dp_sig - w): mt^2 / (2 rho_m a_out^2) with rho_m = mt / q
        need = mt * q / (2.0 * a_out * a_out)    # pressure drop the outlet needs
        if need > dp_sig - w:
            hi = w                                # too much inflow: well depression lower
        else:
            lo = w
    return mf, ma


@njit(cache=True)
def seg_area(d, h):
    r = 0.5 * d
    if h <= 0.0:
        return 0.0
    if h > d:
        h = d
    return r * r * math.acos((r - h) / r) - (r - h) * math.sqrt(max(2.0 * r * h - h * h, 0.0))


@njit(cache=True)
def slide_area(d, h, w, dep):
    """Flow area under a CV slide whose bottom edge has a central arch
    (width w, depth dep) between flat wings. h is the gap at the top of the
    arch, so the wings sit at h - dep. Arch taken as parabolic, area 2/3 w dep,
    and inside the chord of the wing segment."""
    if dep <= 0.0 or w <= 0.0:
        return seg_area(d, h)
    hw = h - dep
    if hw >= 0.0:
        return seg_area(d, hw) + 2.0 / 3.0 * w * dep
    # wings on the floor: only the part of the arch above the floor is open
    f = h / dep
    return 2.0 / 3.0 * w * dep * f ** 1.5


@njit(cache=True)
def needle_annulus(P, h):
    """Needle-jet annulus (m2) at piston lift h (m). Mode 0 'ideal': annulus
    in proportion to the venturi area at (lift + shim), so the needle circuit
    alone holds a constant mixture (the arched-slide area when an arch is set); mode 1 'profile': straight section then
    linear taper. The shim (needle raised) adds to the lift seen by the needle."""
    x = h + P[W_SHIM] + P[W_CUT]
    if P[W_NMODE] < 0.5:
        a_ref = slide_area(P[W_BORE], P[W_HREF], P[W_ARW], P[W_ARD]) + 1e-6
        if P[W_SHG] > 0.5:
            # shape from the ideal needle, raise from the measured taper:
            # annulus x (measured annulus at h + shim) / (measured annulus at h)
            d1 = P[W_ND0] - P[W_NTAP] * h
            d2 = P[W_ND0] - P[W_NTAP] * (h + P[W_SHIM])
            a1 = P[W_NJ] * P[W_NJ] - d1 * d1
            a2 = P[W_NJ] * P[W_NJ] - d2 * d2
            return P[W_NREF] * (slide_area(P[W_BORE], h + P[W_CUT], P[W_ARW], P[W_ARD]) + 1e-6) / a_ref * max(a2, 1e-12) / max(a1, 1e-12)
        return P[W_NREF] * (slide_area(P[W_BORE], x, P[W_ARW], P[W_ARD]) + 1e-6) / a_ref
    if P[W_NMODE] > 1.5:
        # measured profile: the section at the jet top is (lift above rest + shim) below the datum
        xs = h - P[W_HMIN] + P[W_SHIM] + P[W_NMD]
        n = int(P[W_NTN])
        if xs <= P[W_NTX]:
            d = P[W_NTD]
        elif xs >= P[W_NTX + n - 1]:
            d = P[W_NTD + n - 1]
        else:
            d = P[W_NTD]
            for i in range(n - 1):
                x0 = P[W_NTX + i]; x1 = P[W_NTX + i + 1]
                if xs <= x1:
                    d = P[W_NTD + i] + (P[W_NTD + i + 1] - P[W_NTD + i]) * (xs - x0) / (x1 - x0)
                    break
        a = math.pi / 4.0 * (P[W_NJ] * P[W_NJ] - d * d) * P[W_NFAC]
        return max(a, 1e-12)
    if x <= P[W_NSTR]:
        d = P[W_ND0]
    else:
        d = P[W_ND0] - P[W_NTAP] * (x - P[W_NSTR])
        if d < 0.0005:
            d = 0.0005
    a = math.pi / 4.0 * (P[W_NJ] * P[W_NJ] - d * d) * P[W_NFAC]
    return max(a, 1e-12)


@njit(cache=True)
def main_cda(P, h):
    a_ann = needle_annulus(P, h)
    if P[W_NMODE] < 0.5:
        # ideal needle: the fitted scale applies to the whole needle/main path
        a_mj = P[W_AMJ]
        return P[W_CDJ] * P[W_MSC] / math.sqrt(1.0 / (a_ann * a_ann) + 1.0 / (a_mj * a_mj))
    # measured needle: the annulus is real geometry, so the WOT fit scales the
    # main jet only (Keihin jet numbers are flow ratings, not diameters)
    a_mj = P[W_AMJ] * P[W_MSC]
    return P[W_CDJ] / math.sqrt(1.0 / (a_ann * a_ann) + 1.0 / (a_mj * a_mj))


@njit(cache=True)
def cycle4_twin_cv(P):
    """Two cylinders, one CV carb. Returns per cylinder per cycle (mean of
    the two cylinders where it applies):
    [imep_net, imep_gross, pmep, pmax, m_air_trapped, m_fuel, x_res,
     m_fresh_in, qwall_frac, phi_carb, p_junction_mean, backflow_frac,
     pilot_share, lift_mean_m, dp_venturi_mean_Pa, phi_cyl0, phi_cyl1,
     m_fresh_cyl0, m_fresh_cyl1, fuel_balance, cycles_run]"""
    B = P[W_B]; S = P[W_S]; L = P[W_L]; CR = P[W_CR]
    r = S / 2.0
    Ap = math.pi / 4.0 * B * B
    Vd = Ap * S
    Vc = Vd / (CR - 1.0)
    rpm = P[W_RPM]
    dth = P[W_DTH]
    dt = dth / (6.0 * rpm)
    Sp = 2.0 * S * rpm / 60.0
    phi = P[W_PHI]
    fa = phi / AFR_ST
    T_im = P[W_TIM]; p_ex = P[W_PEX]; T_exs = P[W_TEX]
    Tw = P[W_TW]; cht = P[W_CHT]
    p_amb = P[W_PAMB]
    io = (-P[W_IO]) % 720.0
    idur = P[W_IO] + 180.0 + P[W_IC]
    eo = 540.0 - P[W_EO]
    edur = P[W_EO] + 180.0 + P[W_EC]
    ic = (io + idur) % 720.0
    a_w = P[W_WA]; m_w = P[W_WM]; dburn = P[W_BURN]
    th50 = (math.log(2.0) / a_w) ** (1.0 / (m_w + 1.0)) * dburn
    ths = 360.0 + P[W_CA50] - th50
    head_area = P[W_HEADF] * Ap
    nsteps = int(720.0 / dth + 0.5)
    off = P[W_OFF]

    # pipes
    Lb = P[W_LB]; Ab = math.pi / 4.0 * P[W_DB] ** 2; kb = P[W_KB]
    Lc = P[W_LC]; Ac = math.pi / 4.0 * P[W_DC] ** 2; kc = P[W_KC]
    Vp = max(0.5 * Lb * Ab, 2e-6)                       # port volume: half a branch
    Vj = max(0.5 * Lc * Ac + Lb * Ab, 5e-6)             # junction: half the common pipe + half of each branch
    # carb
    a_thr = P[W_ATHR]; bore = P[W_BORE]; cdv = P[W_CDV]
    Ad = P[W_AD]; F0 = P[W_F0]; ksp = P[W_KSPR]
    hmin = P[W_HMIN]; hmax = P[W_HMAX]; tau = P[W_TAU]
    apj = P[W_APJ]; kpil = P[W_KPIL]; hfl = P[W_HFL]
    bld = P[W_BLD] > 0.5; aam = P[W_AAM]; aap = P[W_AAP]
    cvm = P[W_CVMODE] > 0.5
    cut = P[W_CUT]
    h = min(max(P[W_H0], hmin), hmax) if cvm else P[W_H0]
    dpc = (F0 + ksp * h) / Ad if Ad > 0.0 else 0.0

    # per-cylinder state
    V = np.empty(2); T = np.empty(2); p = np.empty(2); m = np.empty(2); mfr = np.empty(2)
    T_p = np.empty(2); p_p = np.empty(2); m_p = np.empty(2); y_p = np.empty(2); mdot_b = np.zeros(2)
    p_ivc = np.empty(2); V_ivc = np.empty(2); T_ivc = np.empty(2)
    burning = np.zeros(2, dtype=np.bool_); q_total = np.zeros(2); mfr_start = np.zeros(2); xb_prev = np.zeros(2)
    m_air_tr = np.zeros(2); xres = np.zeros(2)
    p_start = 0.75 * p_amb
    for c in range(2):
        th0 = (0.0 - c * off) % 720.0
        V[c] = Vc + Ap * piston_x(th0, r, L)
        T[c] = 900.0; p[c] = p_ex; m[c] = p[c] * V[c] / (R_GAS * T[c]); mfr[c] = 0.0
        T_p[c] = T_im; p_p[c] = p_start; m_p[c] = p_p[c] * Vp / (R_GAS * T_im); y_p[c] = 1.0
        p_ivc[c] = p[c]; V_ivc[c] = V[c]; T_ivc[c] = T[c]
    T_j = T_im; p_j = p_start; m_j = p_j * Vj / (R_GAS * T_j); y_j = 1.0
    mdot_c = 0.0

    phi_carb = phi; pj_mean = 0.0; bfrac = 0.0; pshare = 0.0; h_mean = 0.0; dpv_mean = 0.0
    imep_net = 0.0; imep_gross = 0.0; pmep = 0.0; pmax = 0.0
    m_fresh = np.zeros(2); qwall = 0.0; qfuel = 0.0
    bal = 1.0; cyc = 0
    ncyc = int(P[W_NCYC])
    for cyc in range(ncyc):
        w_net = 0.0; w_pump = 0.0; pmax_c = 0.0
        m_fresh_c = np.zeros(2)
        qw_c = 0.0; qf_c = 0.0
        mf_met = 0.0; mf_pil = 0.0; ma_fwd = 0.0; ma_back = 0.0
        pj_sum = 0.0; h_sum = 0.0; dpv_sum = 0.0
        for k in range(nsteps):
            # ---------------- carb and common pipe
            av = cdv * (slide_area(bore, h, P[W_ARW], P[W_ARD]) + 1e-6)   # venturi under the piston
            rho_a = p_amb / (R_GAS * T_im) if mdot_c >= 0.0 else p_j / (R_GAS * T_j)
            cg = (1.0 / (av * av) + 1.0 / (a_thr * a_thr)) / (2.0 * rho_a) + kc / (2.0 * rho_a * Ac * Ac)
            aa = dt * Ac / max(Lc, 0.02)
            bb = mdot_c + aa * (p_amb - p_j)
            if cg * aa * abs(bb) > 1e-12:
                xx = (-1.0 + math.sqrt(1.0 + 4.0 * aa * cg * abs(bb))) / (2.0 * aa * cg)
            else:
                xx = abs(bb)
            mdot_c = xx if bb >= 0.0 else -xx
            a_ser = 1.0 / math.sqrt(1.0 / (av * av) + 1.0 / (a_thr * a_thr))
            mch = a_ser * p_amb / math.sqrt(R_GAS * T_im) * CHOKE_K
            if mdot_c > mch:
                mdot_c = mch
            elif mdot_c < -mch:
                mdot_c = -mch
            dpv = mdot_c * mdot_c / (2.0 * rho_a * av * av)
            if dpv > 0.472 * p_amb:
                dpv = 0.472 * p_amb
            dpt = dpv + mdot_c * mdot_c / (2.0 * rho_a * a_thr * a_thr)
            if not cvm:
                # slide carb: the needle jet sits under the cutaway side, where
                # the flow area (lift + cutaway) is larger than the controlling gap
                hn = h + cut
                if hn > bore:
                    hn = bore
                an = cdv * (seg_area(bore, hn) + 1e-6)
                dpv = mdot_c * mdot_c / (2.0 * rho_a * an * an)
                if dpv > 0.472 * p_amb:
                    dpv = 0.472 * p_amb
            if dpt > 0.472 * p_amb:
                dpt = 0.472 * p_amb
            # needle-circuit signal. A nozzle standing proud of the floor narrows the gap
            # locally (velocity up by A / (A - blockage)) and its open end sits in the
            # suction of a short cylinder's free end: dp_jet = q_local (1 + |Cp|)
            dpn = dpv
            if cvm and P[W_JPR] > 0.0:
                ag = slide_area(bore, h, P[W_ARW], P[W_ARD]) + 1e-9
                ab = P[W_JOD] * min(P[W_JPR], h)
                rb = ag / max(ag - ab, 0.3 * ag)
                dpn = dpv * rb * rb * (1.0 + P[W_CPT])
                if dpn > 0.472 * p_amb:
                    dpn = 0.472 * p_amb
            # fuel
            if bld:
                # pilot: jet + air bleed, outlet (pilot screw) area fitted at idle
                fp, _a = bled_jet(dpt, apj, aap, kpil * A_PILOT_OUT_REF, P[W_HBL], rho_a)
                # needle/main: main jet + air jet via emulsion holes, out through the needle annulus
                fm, _a = bled_jet(dpn, P[W_CDJ] * P[W_AMJ], aam, P[W_CDJ] * needle_annulus(P, h), P[W_HBL], rho_a)
                fm *= P[W_MSC]
            else:
                dpp = dpt - hfl
                fp = kpil * apj * math.sqrt(2.0 * RHO_F * dpp) if dpp > 0.0 else 0.0
                dmn = dpn - hfl
                fm = main_cda(P, h) * math.sqrt(2.0 * RHO_F * dmn) if dmn > 0.0 else 0.0
            if P[W_FWD] > 0.5 and mdot_c < 0.0:
                fp = 0.0; fm = 0.0
            mf_met += (fp + fm) * dt
            mf_pil += fp * dt
            if mdot_c > 0.0:
                ma_fwd += mdot_c * dt
            else:
                ma_back -= mdot_c * dt
            # CV piston: the chamber above the diaphragm averages the venturi
            # depression through the piston hole (lag tau); the piston follows
            # the force balance on that averaged depression (lag 0.2 tau)
            if cvm:
                dpc += (dpv - dpc) * min(dt / tau, 1.0)
                h_eq = (Ad * dpc - F0) / ksp if ksp > 0.0 else hmax
                if h_eq < hmin:
                    h_eq = hmin
                if h_eq > hmax:
                    h_eq = hmax
                h += (h_eq - h) * min(dt / (0.2 * tau), 1.0)
            h_sum += h; dpv_sum += dpv; pj_sum += p_j

            # ---------------- branches and cylinders
            dmj_out = 0.0; hj_out = 0.0; dfr_out = 0.0
            for c in range(2):
                th = (k * dth - c * off) % 720.0
                thm = th + 0.5 * dth
                V_new = Vc + Ap * piston_x(th + dth, r, L)
                dV = V_new - V[c]
                g = gamma_of(T[c])
                cv = R_GAS / (g - 1.0)
                cp = cv + R_GAS
                li = lift_profile(thm, io, idur, P[W_LI])
                le = lift_profile(thm, eo, edur, P[W_LE])
                ai = min(P[W_CDI] * math.pi * P[W_DI] * li, P[W_API])
                ae = min(P[W_CDE] * math.pi * P[W_DE] * le, P[W_APE])
                # branch momentum, junction -> port
                rho_b = p_j / (R_GAS * T_j) if mdot_b[c] >= 0.0 else p_p[c] / (R_GAS * T_p[c])
                dmdot = (Ab / Lb) * (p_j - p_p[c]) - kb * mdot_b[c] * abs(mdot_b[c]) / (2.0 * rho_b * Ab * Lb)
                mdot_b[c] += dmdot * dt
                dmi = 0.0
                if ai > 0.0:
                    if p_p[c] >= p[c]:
                        dmi = orifice(ai, p_p[c], T_p[c], p[c], gamma_of(T_p[c])) * dt
                    else:
                        dmi = -orifice(ai, p[c], T[c], p_p[c], g) * dt
                if dmi > 0.5 * m_p[c]:
                    dmi = 0.5 * m_p[c]
                dme = 0.0
                if ae > 0.0:
                    if p[c] >= p_ex:
                        dme = orifice(ae, p[c], T[c], p_ex, g) * dt
                    else:
                        dme = -orifice(ae, p_ex, T_exs, p[c], gamma_of(T_exs)) * dt
                outm = 0.0
                if dmi < 0.0:
                    outm -= dmi
                if dme > 0.0:
                    outm += dme
                if outm > 0.5 * m[c]:
                    sc = 0.5 * m[c] / outm
                    if dmi < 0.0:
                        dmi *= sc
                    if dme > 0.0:
                        dme *= sc
                y = mfr[c] / m[c] if m[c] > 0.0 else 0.0
                h_in = 0.0; dm_tot = 0.0; dmfr = 0.0
                gp = gamma_of(T_p[c]); cvp = R_GAS / (gp - 1.0); cpp = cvp + R_GAS
                dmb = mdot_b[c] * dt
                hp = 0.0; dmfp = 0.0
                if dmb > 0.0:
                    gj = gamma_of(T_j); cpj = R_GAS / (gj - 1.0) + R_GAS
                    hp += cpj * T_j * dmb; dmfp += dmb * y_j; m_fresh_c[c] += dmb * y_j
                    hj_out += cpj * T_j * dmb; dfr_out += dmb * y_j
                else:
                    hp += cpp * T_p[c] * dmb; dmfp += dmb * y_p[c]; m_fresh_c[c] += dmb * y_p[c]
                    hj_out += cpp * T_p[c] * dmb; dfr_out += dmb * y_p[c]
                dmj_out += dmb
                if dmi > 0.0:
                    hp -= cpp * T_p[c] * dmi; dmfp -= dmi * y_p[c]
                    h_in += cp * T_p[c] * dmi
                    dmfr += dmi * y_p[c]
                    dm_tot += dmi
                elif dmi < 0.0:
                    hp += cp * T[c] * (-dmi); dmfp += (-dmi) * y
                    h_in -= cp * T[c] * (-dmi)
                    dmfr -= (-dmi) * y
                    dm_tot += dmi
                m_p_new = m_p[c] + dmb - dmi
                if m_p_new < 1e-9:
                    m_p_new = 1e-9
                T_p[c] = (m_p[c] * cvp * T_p[c] + hp) / (m_p_new * cvp)
                if T_p[c] < 200.0:
                    T_p[c] = 200.0
                fr_p = y_p[c] * m_p[c] + dmfp
                m_p[c] = m_p_new
                y_p[c] = min(max(fr_p / m_p[c], 0.0), 1.0)
                p_p[c] = m_p[c] * R_GAS * T_p[c] / Vp
                if dme > 0.0:
                    h_in -= cp * T[c] * dme
                    dmfr -= dme * y
                    dm_tot -= dme
                elif dme < 0.0:
                    h_in += cp * T_exs * (-dme)
                    dm_tot += -dme
                # combustion
                dq = 0.0
                if th >= ths and (not burning[c]) and th < ths + dth:
                    burning[c] = True
                    mfr_start[c] = mfr[c]
                    q_total[c] = mfr[c] * fa / (1.0 + fa) * LHV * eta_comb(phi)
                    qf_c += q_total[c]
                    m_air_tr[c] = mfr[c] / (1.0 + fa)
                    xres[c] = 1.0 - mfr[c] / m[c]
                    xb_prev[c] = 0.0
                if burning[c]:
                    xq = (th + dth - ths) / dburn
                    xb = 1.0 - math.exp(-a_w * xq ** (m_w + 1.0)) if xq > 0.0 else 0.0
                    dxb = xb - xb_prev[c]
                    xb_prev[c] = xb
                    dq = q_total[c] * dxb
                    dmfr -= mfr_start[c] * dxb
                    if xb > 0.9999:
                        burning[c] = False
                x = piston_x(thm, r, L)
                area = head_area + Ap + math.pi * B * x
                if (li > 0.0) or (le > 0.0):
                    wv = 6.18 * Sp
                else:
                    wv = 2.28 * Sp
                    if th > 330.0 and th < 540.0 and th >= ths:
                        pmot = p_ivc[c] * (V_ivc[c] / V[c]) ** 1.32
                        wv += 3.24e-3 * Vd * T_ivc[c] / (p_ivc[c] * V_ivc[c]) * max(p[c] - pmot, 0.0)
                hh = woschni_h(B, p[c], T[c], wv)
                dqw = cht * hh * area * (T[c] - Tw) * dt
                qw_c += dqw
                pdv = p[c] * dV
                m_new = m[c] + dm_tot
                if m_new < 1e-9:
                    m_new = 1e-9
                U_new = m[c] * cv * T[c] + dq - dqw - pdv + h_in
                T[c] = U_new / (m_new * cv)
                if T[c] < 200.0:
                    T[c] = 200.0
                m[c] = m_new
                mfr[c] += dmfr
                if mfr[c] < 0.0:
                    mfr[c] = 0.0
                if mfr[c] > m[c]:
                    mfr[c] = m[c]
                V[c] = V_new
                p_old = p[c]
                p[c] = m[c] * R_GAS * T[c] / V[c]
                wk = 0.5 * (p[c] + p_old) * dV
                w_net += wk
                if th < 180.0 or th >= 540.0:
                    w_pump += wk
                if p[c] > pmax_c:
                    pmax_c = p[c]
                if abs(th + dth - ic) < 0.5 * dth:
                    p_ivc[c] = p[c]; V_ivc[c] = V[c]; T_ivc[c] = T[c]

            # ---------------- junction balance (common pipe in, branches out)
            gj = gamma_of(T_j); cvj = R_GAS / (gj - 1.0); cpj = cvj + R_GAS
            dmc = mdot_c * dt
            hj = 0.0; dfj = 0.0
            if dmc > 0.0:
                hj += cpj * T_im * dmc; dfj += dmc
            else:
                hj += cpj * T_j * dmc; dfj += dmc * y_j
            hj -= hj_out; dfj -= dfr_out
            m_j_new = m_j + dmc - dmj_out
            if m_j_new < 1e-9:
                m_j_new = 1e-9
            T_j = (m_j * cvj * T_j + hj) / (m_j_new * cvj)
            if T_j < 200.0:
                T_j = 200.0
            fr_j = y_j * m_j + dfj
            m_j = m_j_new
            y_j = min(max(fr_j / m_j, 0.0), 1.0)
            p_j = m_j * R_GAS * T_j / Vj

        ma_net = ma_fwd - ma_back
        if ma_net > 1e-9:
            phi_carb = mf_met / ma_net * AFR_ST
            if phi_carb > 2.5:
                phi_carb = 2.5
            if phi_carb < 0.4:
                phi_carb = 0.4
        bfrac = ma_back / ma_fwd if ma_fwd > 0.0 else 0.0
        pshare = mf_pil / mf_met if mf_met > 0.0 else 0.0
        pj_mean = pj_sum / nsteps
        h_mean = h_sum / nsteps
        dpv_mean = dpv_sum / nsteps
        imep_net = 0.5 * w_net / Vd
        pmep = -0.5 * w_pump / Vd
        imep_gross = imep_net + pmep
        pmax = pmax_c
        m_fresh[0] = m_fresh_c[0]; m_fresh[1] = m_fresh_c[1]
        qwall = qw_c; qfuel = qf_c
        # periodic state reached when the fuel burned in the cylinders matches
        # the fuel carried in by the fresh charge (the junction holds several
        # cycles of gas, so its composition settles slowly)
        f_in = (m_fresh_c[0] + m_fresh_c[1]) * fa / (1.0 + fa)
        f_burn = qf_c / (LHV * eta_comb(phi))
        bal = f_burn / f_in if f_in > 0.0 else 1.0
        phi_old = phi
        phi = phi_carb
        fa = phi / AFR_ST
        if cyc >= 3 and abs(bal - 1.0) < 0.003 and abs(phi - phi_old) < 0.003:
            break
    mfi = 0.5 * (m_fresh[0] + m_fresh[1])
    out = np.empty(21)
    out[0] = imep_net; out[1] = imep_gross; out[2] = pmep; out[3] = pmax
    out[4] = 0.5 * (m_air_tr[0] + m_air_tr[1]); out[5] = mfi * fa / (1.0 + fa)
    out[6] = 0.5 * (xres[0] + xres[1]); out[7] = mfi
    out[8] = qwall / qfuel if qfuel > 0.0 else 0.0
    out[9] = phi_carb; out[10] = pj_mean; out[11] = bfrac; out[12] = pshare
    out[13] = h_mean; out[14] = dpv_mean
    out[15] = phi_carb; out[16] = phi_carb
    out[17] = m_fresh[0]; out[18] = m_fresh[1]
    out[19] = bal; out[20] = cyc + 1
    return out
