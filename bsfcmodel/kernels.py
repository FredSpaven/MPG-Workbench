"""Crank-angle cycle kernels (numba) for the quasi-dimensional 0D engine model.

Single-zone cylinder, ideal gas with temperature-dependent gamma, compressible
orifice flow through valves or ports, Wiebe heat release, Woschni wall heat
transfer. Pressures in Pa, temperatures in K, lengths in m, angles in degrees.
"""
import math
import numpy as np
from numba import njit

R_GAS = 287.0
LHV = 43.5e6          # J/kg petrol
AFR_ST = 14.6         # stoichiometric air/fuel ratio by mass


@njit(cache=True)
def gamma_of(T):
    # single-zone gamma(T), Gatowski et al. (SAE 841359) nominal: 1.3678 at
    # 300 K, -8.13e-5 per K (Klein and Eriksson, Linkoping 2004, give these
    # as the nominal values). An earlier version had 1.392 at 300 K, which
    # overstated efficiency by about 6%.
    g = 1.3678 - 8.13e-5 * (T - 300.0)
    if g < 1.15:
        g = 1.15
    return g


@njit(cache=True)
def orifice(cda, p_up, t_up, p_down, g):
    """Mass flow (kg/s) through an orifice, upstream to downstream, >= 0."""
    if cda <= 0.0 or p_up <= p_down:
        return 0.0
    pr = p_down / p_up
    pcrit = (2.0 / (g + 1.0)) ** (g / (g - 1.0))
    if pr < pcrit:
        pr = pcrit
    psi = math.sqrt(2.0 * g / (g - 1.0) * (pr ** (2.0 / g) - pr ** ((g + 1.0) / g)))
    return cda * p_up / math.sqrt(R_GAS * t_up) * psi


@njit(cache=True)
def flow_between(cda, p1, t1, p2, t2):
    """Signed mass flow from side 1 to side 2."""
    if p1 >= p2:
        return orifice(cda, p1, t1, p2, gamma_of(t1))
    return -orifice(cda, p2, t2, p1, gamma_of(t2))


@njit(cache=True)
def piston_x(theta_deg, r, l):
    th = math.radians(theta_deg)
    s = math.sin(th)
    return r * (1.0 - math.cos(th)) + l - math.sqrt(l * l - r * r * s * s)


@njit(cache=True)
def lift_profile(theta, t_open, dur, lmax):
    """Valve lift: sin^1.5 profile over the open duration, wraps at 720."""
    t = (theta - t_open) % 720.0
    if t >= dur or dur <= 0.0:
        return 0.0
    return lmax * math.sin(math.pi * t / dur) ** 1.5


@njit(cache=True)
def eta_comb(phi):
    # Share of the fuel's heat that does work. 0.96 includes crevice and
    # blow-by losses. Rich: CO and H2 leave unburnt, but the extra gas they
    # make still pushes the piston, so work per kg of air falls less than heat
    # does (1.5% against 6% from phi 1.0 to 1.2). x-polynomial = work per kg of
    # air relative to phi 1, fitted to an equilibrium fuel-air cycle (Cantera,
    # isooctane, CR 10.5, 0.5 and 0.95 bar, 15% wall loss) to 0.4% for phi 1.0
    # to 1.4. Until 23 Dec 2026 this was the heat share, 1 - 1.30 (1 - 1/phi).
    if phi <= 1.0:
        return 0.96
    x = phi - 1.0
    return 0.96 * max(1.0 - 0.042 * x - 0.165 * x * x, 0.3) / phi


@njit(cache=True)
def woschni_h(B, p, T, w):
    return 3.26 * B ** -0.2 * (p / 1000.0) ** 0.8 * T ** -0.55 * w ** 0.8


# ---------------------------------------------------------------- four-stroke
# parameter vector indices
F_B, F_S, F_L, F_CR, F_DI, F_DE, F_LI, F_LE, F_IO, F_IC, F_EO, F_EC = range(12)
F_CDI, F_CDE, F_RPM, F_PIM, F_TIM, F_PEX, F_PHI, F_CHT, F_TW, F_BURN = range(12, 22)
F_WA, F_WM, F_HEADF, F_CA50, F_API, F_APE, F_DTH, F_NCYC, F_TEX = range(22, 31)
F_RLEN, F_RDIA, F_RK = range(31, 34)
# crank-angle carburettor (F_CMODE = 1): atmosphere -> slide gap -> runner
F_CMODE, F_PAMB, F_AGAP, F_APJ, F_KPIL, F_AME, F_HFL, F_ANEED = range(34, 42)
F_NPAR = 42
RHO_F = 740.0          # kg/m3 petrol
CHOKE_K = 0.6847       # choked mass flux factor for air


@njit(cache=True)
def cycle4(P):
    """One four-stroke cylinder, run to a periodic state.

    Crank angle 0..720, 0 = TDC at the start of intake (overlap),
    360 = firing TDC. Returns
    [imep_net, imep_gross, pmep, pmax, m_air_trapped, m_fuel, x_res,
     m_fresh_in, qwall_frac, phi_carb, p_runner_mean, backflow_frac,
     pilot_share]
    (Pa, Pa, Pa, Pa, kg, kg, -, kg, -, -, Pa, -, -) per cylinder per cycle.

    Carb mode (P[F_CMODE] = 1): the runner is fed from atmosphere through
    the slide gap (effective area P[F_AGAP]); fuel is metered every step
    from the instantaneous signals: pilot from runner vacuum (attenuated by
    the air-bleed flow factor P[F_KPIL]), needle/main from the depression under
    the slide, which depends on |flow|, so reverse flow is metered again
    (standoff / double metering). The mixture for combustion is the metered
    fuel over net air of the previous cycle.
    """
    B = P[F_B]; S = P[F_S]; L = P[F_L]; CR = P[F_CR]
    r = S / 2.0
    Ap = math.pi / 4.0 * B * B
    Vd = Ap * S
    Vc = Vd / (CR - 1.0)
    rpm = P[F_RPM]
    dth = P[F_DTH]
    dt = dth / (6.0 * rpm)
    Sp = 2.0 * S * rpm / 60.0
    phi = P[F_PHI]
    fa = phi / AFR_ST
    p_im = P[F_PIM]; T_im = P[F_TIM]; p_ex = P[F_PEX]; T_exs = P[F_TEX]
    Tw = P[F_TW]; cht = P[F_CHT]
    # valve events (crank deg in 0..720 frame)
    io = (-P[F_IO]) % 720.0
    idur = P[F_IO] + 180.0 + P[F_IC]
    eo = 540.0 - P[F_EO]
    edur = P[F_EO] + 180.0 + P[F_EC]
    ic = (io + idur) % 720.0
    # Wiebe
    a_w = P[F_WA]; m_w = P[F_WM]; dburn = P[F_BURN]
    th50 = (math.log(2.0) / a_w) ** (1.0 / (m_w + 1.0)) * dburn
    ths = 360.0 + P[F_CA50] - th50
    head_area = P[F_HEADF] * Ap
    nsteps = int(720.0 / dth + 0.5)

    # initial state: exhaust-filled cylinder at TDC
    V = Vc
    T = 900.0
    p = p_ex
    m = p * V / (R_GAS * T)
    mfr = 0.0         # fresh (air+fuel) mass in cylinder
    # intake runner: inertial gas column (manifold -> port volume) feeding the valve
    Lr = P[F_RLEN]; Ar = math.pi / 4.0 * P[F_RDIA] ** 2; kr = P[F_RK]
    Vp = 0.5 * Lr * Ar
    if Vp < 2e-6:
        Vp = 2e-6
    T_p = T_im; p_p = p_im; m_p = p_p * Vp / (R_GAS * T_p); y_p = 1.0
    mdot_r = 0.0
    cmode = P[F_CMODE] > 0.5
    p_amb = P[F_PAMB]; agap = P[F_AGAP]; apj = P[F_APJ]; kpil = P[F_KPIL]
    ame = P[F_AME]; hfl = P[F_HFL]; aneed = P[F_ANEED]
    phi_carb = phi; pr_mean = 0.0; bfrac = 0.0; pshare = 0.0

    imep_net = 0.0; imep_gross = 0.0; pmep = 0.0; pmax = 0.0
    m_air_tr = 0.0; m_fuel = 0.0; xres = 0.0; m_fresh_in = 0.0
    qwall = 0.0; qfuel = 0.0
    ncyc = int(P[F_NCYC])
    p_ivc = p; V_ivc = V; T_ivc = T
    for cyc in range(ncyc):
        w_net = 0.0; w_pump = 0.0; pmax_c = 0.0
        m_fresh_c = 0.0
        q_total = 0.0
        mfr_start = 0.0
        xb_prev = 0.0
        qw_c = 0.0
        burning = False
        mf_met = 0.0; mf_pil = 0.0; ma_fwd = 0.0; ma_back = 0.0; pr_sum = 0.0
        for k in range(nsteps):
            th = k * dth
            thm = th + 0.5 * dth
            V_new = Vc + Ap * piston_x(th + dth, r, L)
            dV = V_new - V
            g = gamma_of(T)
            cv = R_GAS / (g - 1.0)
            cp = cv + R_GAS
            # valve areas
            li = lift_profile(thm, io, idur, P[F_LI])
            le = lift_profile(thm, eo, edur, P[F_LE])
            ai = min(P[F_CDI] * math.pi * P[F_DI] * li, P[F_API])
            ae = min(P[F_CDE] * math.pi * P[F_DE] * le, P[F_APE])
            # runner momentum (manifold at p_im, port volume at p_p)
            rho_r = p_p / (R_GAS * T_p) if mdot_r < 0.0 else p_im / (R_GAS * T_im)
            if cmode:
                # semi-implicit momentum with the slide gap and runner losses
                rho_a = p_amb / (R_GAS * T_im) if mdot_r >= 0.0 else p_p / (R_GAS * T_p)
                cgap = 1.0 / (2.0 * rho_a * agap * agap) + kr / (2.0 * rho_a * Ar * Ar)
                aa = dt * Ar / max(Lr, 0.02)
                bb = mdot_r + aa * (p_amb - p_p)
                if cgap * aa * abs(bb) > 1e-12:
                    xx2 = (-1.0 + math.sqrt(1.0 + 4.0 * aa * cgap * abs(bb))) / (2.0 * aa * cgap)
                else:
                    xx2 = abs(bb)
                mdot_r = xx2 if bb >= 0.0 else -xx2
                mchoke = agap * p_amb / math.sqrt(R_GAS * T_im) * CHOKE_K
                if mdot_r > mchoke:
                    mdot_r = mchoke
                elif mdot_r < -mchoke:
                    mdot_r = -mchoke
                # fuel metering from instantaneous signals
                # needle jet sits under the cutaway side of the slide: its signal is set
                # by the (larger) area there, not the controlling gap
                dpv = mdot_r * mdot_r / (2.0 * rho_a * aneed * aneed)
                if dpv > 0.472 * p_amb:
                    dpv = 0.472 * p_amb
                # pilot: driven by runner vacuum; the air bleed is folded into
                # a flow factor kpil (fitted to the idle mixture)
                dpp = (p_amb - p_p) - hfl
                fp = kpil * apj * math.sqrt(2.0 * RHO_F * dpp) if dpp > 0.0 else 0.0
                dmn = dpv - hfl
                fm = ame * math.sqrt(2.0 * RHO_F * dmn) if dmn > 0.0 else 0.0
                mf_met += (fp + fm) * dt
                mf_pil += fp * dt
                if mdot_r > 0.0:
                    ma_fwd += mdot_r * dt
                else:
                    ma_back -= mdot_r * dt
                pr_sum += p_p
            elif Lr > 0.0:
                dmdot = (Ar / Lr) * (p_im - p_p) - kr * mdot_r * abs(mdot_r) / (2.0 * rho_r * Ar * Lr)
                mdot_r += dmdot * dt
            else:
                mdot_r = flow_between(Ar * 0.9, p_im, T_im, p_p, T_p)
            # intake valve flow (+ into cylinder) from the port volume
            dmi = 0.0
            if ai > 0.0:
                if p_p >= p:
                    dmi = orifice(ai, p_p, T_p, p, gamma_of(T_p)) * dt
                else:
                    dmi = -orifice(ai, p, T, p_p, g) * dt
            if dmi > 0.5 * m_p:
                dmi = 0.5 * m_p
            dme = 0.0  # + out of cylinder
            if ae > 0.0:
                if p >= p_ex:
                    dme = orifice(ae, p, T, p_ex, g) * dt
                else:
                    dme = -orifice(ae, p_ex, T_exs, p, gamma_of(T_exs)) * dt
            # limit outflows to a fraction of contents
            out = 0.0
            if dmi < 0.0:
                out -= dmi
            if dme > 0.0:
                out += dme
            if out > 0.5 * m:
                sc = 0.5 * m / out
                if dmi < 0.0:
                    dmi *= sc
                if dme > 0.0:
                    dme *= sc
            y = mfr / m if m > 0.0 else 0.0
            # enthalpy flows and composition
            h_in = 0.0; dm_tot = 0.0; dmfr = 0.0
            # port volume balance (runner in, valve out)
            gp = gamma_of(T_p); cvp = R_GAS / (gp - 1.0); cpp = cvp + R_GAS
            dmr = mdot_r * dt
            hp = 0.0; dmfp = 0.0
            if dmr > 0.0:
                hp += cpp * T_im * dmr; dmfp += dmr; m_fresh_c += dmr
            else:
                hp += cpp * T_p * dmr; dmfp += dmr * y_p; m_fresh_c += dmr * y_p
            if dmi > 0.0:
                hp -= cpp * T_p * dmi; dmfp -= dmi * y_p
                h_in += cp * T_p * dmi
                dmfr += dmi * y_p
                dm_tot += dmi
            elif dmi < 0.0:
                hp += cp * T * (-dmi); dmfp += (-dmi) * y
                h_in -= cp * T * (-dmi)
                dmfr -= (-dmi) * y
                dm_tot += dmi
            m_p_new = m_p + dmr - dmi
            if m_p_new < 1e-9:
                m_p_new = 1e-9
            T_p = (m_p * cvp * T_p + hp) / (m_p_new * cvp)
            if T_p < 200.0:
                T_p = 200.0
            fr_p = y_p * m_p + dmfp
            m_p = m_p_new
            y_p = min(max(fr_p / m_p, 0.0), 1.0)
            p_p = m_p * R_GAS * T_p / Vp
            if dme > 0.0:
                h_in -= cp * T * dme
                dmfr -= dme * y
                dm_tot -= dme
            elif dme < 0.0:
                h_in += cp * T_exs * (-dme)
                dm_tot += -dme
            # combustion
            dq = 0.0
            if th >= ths and not burning and th < ths + dth:
                burning = True
                mfr_start = mfr
                q_total = mfr * fa / (1.0 + fa) * LHV * eta_comb(phi)
                m_air_tr = mfr / (1.0 + fa)
                xres = 1.0 - mfr / m
                xb_prev = 0.0
            if burning:
                xx = (th + dth - ths) / dburn
                if xx > 0.0:
                    xb = 1.0 - math.exp(-a_w * xx ** (m_w + 1.0))
                else:
                    xb = 0.0
                dxb = xb - xb_prev
                xb_prev = xb
                dq = q_total * dxb
                dmfr -= mfr_start * dxb
                if xb > 0.9999:
                    burning = False
            # wall heat
            x = piston_x(thm, r, L)
            area = head_area + Ap + math.pi * B * x
            if (li > 0.0) or (le > 0.0):
                wv = 6.18 * Sp
            else:
                wv = 2.28 * Sp
                if th > 360.0 - 30.0 and th < 540.0 and th >= ths:
                    pmot = p_ivc * (V_ivc / V) ** 1.32
                    wv += 3.24e-3 * Vd * T_ivc / (p_ivc * V_ivc) * max(p - pmot, 0.0)
            h = woschni_h(B, p, T, wv)
            dqw = cht * h * area * (T - Tw) * dt
            qw_c += dqw
            # energy balance
            pdv = p * dV
            m_new = m + dm_tot
            if m_new < 1e-9:
                m_new = 1e-9
            U = m * cv * T
            U_new = U + dq - dqw - pdv + h_in
            T = U_new / (m_new * cv)
            if T < 200.0:
                T = 200.0
            m = m_new
            mfr += dmfr
            if mfr < 0.0:
                mfr = 0.0
            if mfr > m:
                mfr = m
            V = V_new
            p_old = p
            p = m * R_GAS * T / V
            w = 0.5 * (p + p_old) * dV
            w_net += w
            if th < 180.0 or th >= 540.0:
                w_pump += w
            if p > pmax_c:
                pmax_c = p
            if abs(th + dth - ic) < 0.5 * dth or (ic < dth and k == 0):
                p_ivc = p; V_ivc = V; T_ivc = T
        if cmode:
            ma_net = ma_fwd - ma_back
            if ma_net > 1e-9:
                phi_carb = mf_met / ma_net * AFR_ST
                if phi_carb > 2.5:
                    phi_carb = 2.5
                if phi_carb < 0.4:
                    phi_carb = 0.4
            bfrac = ma_back / ma_fwd if ma_fwd > 0.0 else 0.0
            pshare = mf_pil / mf_met if mf_met > 0.0 else 0.0
            pr_mean = pr_sum / nsteps
            # next cycle burns the mixture this cycle metered
            phi = phi_carb
            fa = phi / AFR_ST
        imep_net = w_net / Vd
        pmep = -w_pump / Vd
        imep_gross = imep_net + pmep
        pmax = pmax_c
        m_fresh_in = m_fresh_c
        qwall = qw_c
        qfuel = q_total
    m_fuel = m_fresh_in * fa / (1.0 + fa)
    out = np.empty(13)
    out[0] = imep_net; out[1] = imep_gross; out[2] = pmep; out[3] = pmax
    out[4] = m_air_tr; out[5] = m_fuel; out[6] = xres; out[7] = m_fresh_in
    out[8] = qwall / qfuel if qfuel > 0.0 else 0.0
    out[9] = phi_carb; out[10] = pr_mean; out[11] = bfrac; out[12] = pshare
    return out


# ----------------------------------------------------------------- two-stroke
T_B, T_S, T_L, T_CR, T_EXO, T_TRO, T_INO, T_WEX, T_WTR, T_WIN, T_HIN = range(11)
T_VCCB, T_CDP, T_RPM, T_PIM, T_TIM, T_PEX, T_PHI, T_CHT, T_TW, T_BURN = range(11, 21)
T_WA, T_WM, T_HEADF, T_CA50, T_SC, T_AIMAX, T_DTH, T_NCYC, T_TEX = range(21, 30)
# inlet tract (carb mouth to piston port) and displacement scavenging
T_RLEN, T_RAREA, T_RK, T_PD = range(30, 34)
T_NPAR = 34


@njit(cache=True)
def cycle2(P):
    """Piston-port, crankcase-scavenged two-stroke, run to a periodic state.

    Crank angle 180..540 with 360 = TDC. Port opening angles are ATDC for
    exhaust and transfer (symmetric about BDC), and the inlet open angle is the
    half-duration about TDC. Returns
    [imep_net (incl. crankcase pumping), crankcase work/Vd, 0, pmax,
     m_air_trapped, m_fuel, x_res, m_fresh_in, trapping_eff, m_delivered]

    Inlet: an inertial gas column of length P[T_RLEN] and area P[T_RAREA] in
    series with the piston port, so the crankcase can go on filling after it
    reaches intake pressure. Length 0 gives plain orifice flow.

    Scavenging: until the delivered charge fills the fraction P[T_PD] of the
    cylinder (volume at cylinder conditions), the gas leaving is burnt gas only.
    After that it has the mean cylinder composition. Throughout, the fraction
    P[T_SC] of the incoming charge goes straight to the exhaust, so trapping
    never exceeds 1 - P[T_SC]. P[T_PD] = 0 is
    perfect mixing plus short-circuiting.
    """
    B = P[T_B]; S = P[T_S]; L = P[T_L]; CR = P[T_CR]
    r = S / 2.0
    Ap = math.pi / 4.0 * B * B
    Vd = Ap * S
    Vc = Vd / (CR - 1.0)
    rpm = P[T_RPM]
    dth = P[T_DTH]
    dt = dth / (6.0 * rpm)
    Sp = 2.0 * S * rpm / 60.0
    phi = P[T_PHI]
    fa = phi / AFR_ST
    p_im = P[T_PIM]; T_im = P[T_TIM]; p_ex = P[T_PEX]; T_exs = P[T_TEX]
    Tw = P[T_TW]; cht = P[T_CHT]; cdp = P[T_CDP]; sc = P[T_SC]
    x_eo = piston_x(P[T_EXO], r, L)
    x_to = piston_x(P[T_TRO], r, L)
    x_io = piston_x(P[T_INO], r, L)
    a_w = P[T_WA]; m_w = P[T_WM]; dburn = P[T_BURN]
    th50 = (math.log(2.0) / a_w) ** (1.0 / (m_w + 1.0)) * dburn
    ths = 360.0 + P[T_CA50] - th50
    head_area = P[T_HEADF] * Ap
    nsteps = int(360.0 / dth + 0.5)
    ncyc = int(P[T_NCYC])
    Vccb = P[T_VCCB]
    Lr = P[T_RLEN]; Ar = P[T_RAREA]; kr = P[T_RK]; pd = P[T_PD]; mdot_r = 0.0

    # initial states
    V = Vc + Ap * piston_x(180.0, r, L)
    T = 700.0; p = p_ex; m = p * V / (R_GAS * T); mfr = 0.0
    Vcc = Vccb
    Tcc = T_im; pcc = p_im; mcc = pcc * Vcc / (R_GAS * Tcc); mfrcc = mcc
    out = np.zeros(10)
    p_ivc = p; V_ivc = V; T_ivc = T
    for cyc in range(ncyc):
        w_net = 0.0; w_cc = 0.0; pmax_c = 0.0
        m_fresh_c = 0.0; m_lost_c = 0.0; m_del_c = 0.0; v_del = 0.0
        burning = False; q_total = 0.0; mfr_start = 0.0; xb_prev = 0.0
        m_air_tr = 0.0; xres = 0.0
        closed_done = False
        for k in range(nsteps):
            th = 180.0 + k * dth
            thm = th + 0.5 * dth
            x = piston_x(thm, r, L)
            V_new = Vc + Ap * piston_x(th + dth, r, L)
            dV = V_new - V
            Vcc_new = Vccb + Ap * (S - piston_x(th + dth, r, L))
            dVcc = Vcc_new - Vcc
            g = gamma_of(T); cv = R_GAS / (g - 1.0); cp = cv + R_GAS
            gcc = gamma_of(Tcc); cvcc = R_GAS / (gcc - 1.0); cpcc = cvcc + R_GAS
            # port areas
            ae = cdp * P[T_WEX] * max(x - x_eo, 0.0)
            at = cdp * P[T_WTR] * max(x - x_to, 0.0)
            hin = max(x_io - x, 0.0)
            if hin > P[T_HIN]:
                hin = P[T_HIN]
            ai = min(cdp * P[T_WIN] * hin, P[T_AIMAX])
            # flows
            dmi = 0.0   # into crankcase from intake
            if ai <= 0.0:
                mdot_r = 0.0
            elif Lr > 0.0:
                # semi-implicit momentum with port and tract losses
                rho_r = p_im / (R_GAS * T_im) if mdot_r >= 0.0 else pcc / (R_GAS * Tcc)
                cl = (1.0 / (ai * ai) + kr / (Ar * Ar)) / (2.0 * rho_r)
                aa = dt * Ar / Lr
                bb = mdot_r + aa * (p_im - pcc)
                q = (-1.0 + math.sqrt(1.0 + 4.0 * aa * cl * abs(bb))) / (2.0 * aa * cl)
                mdot_r = q if bb >= 0.0 else -q
                dmi = mdot_r * dt
            else:
                dmi = flow_between(ai, p_im, T_im, pcc, Tcc) * dt
            dmt = 0.0   # crankcase -> cylinder
            if at > 0.0:
                dmt = flow_between(at, pcc, Tcc, p, T) * dt
            dme = 0.0   # cylinder -> exhaust
            if ae > 0.0:
                dme = flow_between(ae, p, T, p_ex, T_exs) * dt
            # limit
            if dme > 0.4 * m:
                dme = 0.4 * m
            if dmt < -0.4 * m:
                dmt = -0.4 * m
            if dmt > 0.4 * mcc:
                dmt = 0.4 * mcc
            if dmi < -0.4 * mcc:
                dmi = -0.4 * mcc
            y = mfr / m
            ycc = mfrcc / mcc
            # composition of the gas leaving by the exhaust, and short-circuit share
            if dmt > 0.0:
                v_del += dmt * R_GAS * Tcc / p
            displacing = v_del < pd * V
            ye = 0.0 if displacing and mfr < 0.98 * m else y
            # crankcase
            hcc = 0.0; dmcc = 0.0; dmfrcc = 0.0
            if dmi > 0.0:
                hcc += cpcc * T_im * dmi
                dmcc += dmi; dmfrcc += dmi; m_fresh_c += dmi
            else:
                hcc -= cpcc * Tcc * (-dmi)
                dmcc += dmi; dmfrcc += dmi * ycc; m_fresh_c += dmi * ycc
            # cylinder
            hcy = 0.0; dmcy = 0.0; dmfr = 0.0
            if dmt > 0.0:
                hcc -= cpcc * Tcc * dmt
                dmcc -= dmt; dmfrcc -= dmt * ycc
                m_del_c += dmt * ycc
                # short-circuit fraction straight to exhaust if exhaust flowing out
                dsc = 0.0
                if dme > 0.0:
                    dsc = min(sc * dmt, dme)
                hcy += cp * Tcc * (dmt - dsc)
                dmcy += dmt - dsc
                dmfr += (dmt - dsc) * ycc
                m_lost_c += dsc * ycc
                dme_rest = dme - dsc
            else:
                hcc += cp * T * (-dmt)
                dmcc += -dmt; dmfrcc += -dmt * y
                hcy -= cp * T * (-dmt)
                dmcy -= -dmt; dmfr -= -dmt * y
                m_del_c += dmt * y
                dme_rest = dme
            if dme_rest > 0.0:
                hcy -= cp * T * dme_rest
                dmcy -= dme_rest; dmfr -= dme_rest * ye
                m_lost_c += dme_rest * ye
            elif dme_rest < 0.0:
                hcy += cp * T_exs * (-dme_rest)
                dmcy += -dme_rest
            # combustion
            dq = 0.0
            if (not burning) and th >= ths and th < ths + dth:
                burning = True
                mfr_start = mfr
                q_total = mfr * fa / (1.0 + fa) * LHV * eta_comb(phi)
                m_air_tr = mfr / (1.0 + fa)
                xres = 1.0 - mfr / m
                xb_prev = 0.0
            if burning:
                xx = (th + dth - ths) / dburn
                xb = 1.0 - math.exp(-a_w * xx ** (m_w + 1.0)) if xx > 0.0 else 0.0
                dxb = xb - xb_prev
                xb_prev = xb
                dq = q_total * dxb
                dmfr -= mfr_start * dxb
                if xb > 0.9999:
                    burning = False
            # heat transfer
            area = head_area + Ap + math.pi * B * x
            if ae > 0.0 or at > 0.0:
                wv = 6.18 * Sp
            else:
                wv = 2.28 * Sp
                if not closed_done:
                    p_ivc = p; V_ivc = V; T_ivc = T
                    closed_done = True
                if th >= ths:
                    pmot = p_ivc * (V_ivc / V) ** 1.32
                    wv += 3.24e-3 * Vd * T_ivc / (p_ivc * V_ivc) * max(p - pmot, 0.0)
            hh = woschni_h(B, p, T, wv)
            dqw = cht * hh * area * (T - Tw) * dt
            # update cylinder
            m_new = m + dmcy
            if m_new < 1e-9:
                m_new = 1e-9
            U_new = m * cv * T + dq - dqw - p * dV + hcy
            T = max(U_new / (m_new * cv), 200.0)
            m = m_new
            mfr = min(max(mfr + dmfr, 0.0), m)
            V = V_new
            p_old = p
            p = m * R_GAS * T / V
            w_net += 0.5 * (p + p_old) * dV
            if p > pmax_c:
                pmax_c = p
            # update crankcase (adiabatic)
            mcc_new = mcc + dmcc
            if mcc_new < 1e-9:
                mcc_new = 1e-9
            Ucc = mcc * cvcc * Tcc + hcc - pcc * dVcc
            Tcc = max(Ucc / (mcc_new * cvcc), 200.0)
            mcc = mcc_new
            mfrcc = min(max(mfrcc + dmfrcc, 0.0), mcc)
            Vcc = Vcc_new
            pcc_old = pcc
            pcc = mcc * R_GAS * Tcc / Vcc
            w_cc += 0.5 * (pcc + pcc_old) * dVcc
        out[0] = (w_net + w_cc) / Vd
        out[1] = w_cc / Vd
        out[3] = pmax_c
        out[4] = m_air_tr
        out[5] = m_fresh_c * fa / (1.0 + fa)
        out[6] = xres
        out[7] = m_fresh_c
        out[8] = (m_del_c - m_lost_c) / m_del_c if m_del_c > 0.0 else 0.0
        out[9] = m_del_c
    return out
