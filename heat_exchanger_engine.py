
import numpy as np
import CoolProp.CoolProp as CP

from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar


def water_properties(T, P):
    return {
        "rho": CP.PropsSI("D", "T", T, "P", P, "Water"),
        "mu": CP.PropsSI("V", "T", T, "P", P, "Water"),
        "k": CP.PropsSI("L", "T", T, "P", P, "Water"),
        "cp": CP.PropsSI("C", "T", T, "P", P, "Water")
    }


def gnielinski(Re, Pr, k, Dh):

    if Re < 3000 or Pr <= 0 or Dh <= 0:
        raise ValueError("Invalid conditions for Gnielinski correlation.")

    f = (0.79 * np.log(Re) - 1.64)**(-2)

    Nu = (
        (f / 8) * (Re - 1000) * Pr
        /
        (1 + 12.7 * np.sqrt(f / 8) * (Pr**(2/3) - 1))
    )

    h = Nu * k / Dh

    return f, Nu, h


def exchanger_simulation(
    hot_inlet_C=80,
    cold_inlet_C=25,
    m_hot=0.21832,
    m_cold=0.31994,
    length=5.0,
    D_inner=0.016,
    D_outer=0.020,
    D_annulus=0.032,
    P_hot=101325,
    P_cold=101325,
    k_wall=16.0,
    pump_efficiency=0.70,
    n_points=100
):

    # --------------------------------------------------------
    # 1. INPUT CONVERSION AND VALIDATION
    # --------------------------------------------------------

    if not (0 < D_inner < D_outer < D_annulus):
        raise ValueError("Geometry must satisfy 0 < Di < Do < Dannulus.")

    if length <= 0 or m_hot <= 0 or m_cold <= 0:
        raise ValueError("Length and mass flow rates must be positive.")

    if k_wall <= 0 or not (0 < pump_efficiency <= 1):
        raise ValueError("Invalid wall conductivity or pump efficiency.")

    Th_in = hot_inlet_C + 273.15
    Tc_in = cold_inlet_C + 273.15

    if Th_in <= Tc_in:
        raise ValueError("Hot inlet temperature must exceed cold inlet temperature.")

    A_inner = np.pi * D_inner**2 / 4

    A_annulus = np.pi / 4 * (
        D_annulus**2 - D_outer**2
    )

    Dh_annulus = D_annulus - D_outer

    A_heat = np.pi * D_outer * length

    T_MIN = 274.0

    # --------------------------------------------------------
    # 2. LOCAL HEAT TRANSFER CALCULATION
    # --------------------------------------------------------

    def local_heat_transfer(m_dot, T, P, flow_area, Dh):

        prop = water_properties(T, P)

        velocity = m_dot / (prop["rho"] * flow_area)

        Re = prop["rho"] * velocity * Dh / prop["mu"]

        Pr = prop["cp"] * prop["mu"] / prop["k"]

        f, Nu, h = gnielinski(
            Re, Pr, prop["k"], Dh
        )

        return h, Re, Pr, f, prop, velocity

    # --------------------------------------------------------
    # 3. LOCAL OVERALL HEAT TRANSFER COEFFICIENT
    # --------------------------------------------------------

    def local_U(Th, Tc):

        hi, Reh, Prh, fh, ph, vh = local_heat_transfer(
            m_hot, Th, P_hot, A_inner, D_inner
        )

        ho, Rec, Prc, fc, pc, vc = local_heat_transfer(
            m_cold, Tc, P_cold, A_annulus, Dh_annulus
        )

        Ri = D_outer / (hi * D_inner)

        Rw = (
            D_outer * np.log(D_outer / D_inner)
            / (2 * k_wall)
        )

        Ro = 1 / ho

        U = 1 / (Ri + Rw + Ro)

        return U, hi, ho, Reh, Rec

    # --------------------------------------------------------
    # 4. DIFFERENTIAL EQUATIONS
    # --------------------------------------------------------

    def exchanger_odes(x, T):

        Th, Tc = T

        if Th <= T_MIN or Tc <= T_MIN:
            raise ValueError("Temperature outside supported liquid range.")

        if Th <= Tc:
            raise ValueError("Temperature cross detected.")

        U, _, _, _, _ = local_U(Th, Tc)

        ph = water_properties(Th, P_hot)
        pc = water_properties(Tc, P_cold)

        q_per_length = U * np.pi * D_outer * (Th - Tc)

        dTh_dx = -q_per_length / (m_hot * ph["cp"])

        dTc_dx = -q_per_length / (m_cold * pc["cp"])

        return [dTh_dx, dTc_dx]

    # --------------------------------------------------------
    # 5. SHOOTING METHOD
    # --------------------------------------------------------

    def residual(Tc_guess):

        try:

            sol = solve_ivp(
                exchanger_odes,
                [0, length],
                [Th_in, Tc_guess],
                t_eval=[length],
                method="RK45",
                rtol=1e-7,
                atol=1e-8,
                max_step=length / 30
            )

            if not sol.success:
                return np.nan

            return sol.y[1, -1] - Tc_in

        except (ValueError, RuntimeError):
            return np.nan

    guesses = np.linspace(
        Tc_in + 0.5,
        Th_in - 0.5,
        60
    )

    valid = []

    for guess in guesses:

        value = residual(guess)

        if np.isfinite(value):
            valid.append((guess, value))

    bracket = None

    for i in range(len(valid) - 1):

        a, fa = valid[i]
        b, fb = valid[i + 1]

        if fa * fb < 0:
            bracket = [a, b]
            break

    if bracket is None:
        raise ValueError("No valid shooting bracket found.")

    shooting = root_scalar(
        residual,
        bracket=bracket,
        method="brentq",
        xtol=1e-8
    )

    if not shooting.converged:
        raise RuntimeError("Shooting solver failed.")

    Tc_out = shooting.root

    # --------------------------------------------------------
    # 6. TEMPERATURE PROFILES
    # --------------------------------------------------------

    x = np.linspace(0, length, n_points)

    sol = solve_ivp(
        exchanger_odes,
        [0, length],
        [Th_in, Tc_out],
        t_eval=x,
        method="RK45",
        rtol=1e-7,
        atol=1e-8,
        max_step=length / 100
    )

    if not sol.success:
        raise RuntimeError(sol.message)

    Th = sol.y[0]
    Tc = sol.y[1]

    # --------------------------------------------------------
    # 7. ENTHALPY-BASED HEAT DUTY
    # --------------------------------------------------------

    h_hi = CP.PropsSI("H", "T", Th_in, "P", P_hot, "Water")
    h_ho = CP.PropsSI("H", "T", Th[-1], "P", P_hot, "Water")

    h_ci = CP.PropsSI("H", "T", Tc_in, "P", P_cold, "Water")
    h_co = CP.PropsSI("H", "T", Tc[0], "P", P_cold, "Water")

    Q_hot = m_hot * (h_hi - h_ho)

    Q_cold = m_cold * (h_co - h_ci)

    energy_error = (
        abs(Q_hot - Q_cold) / abs(Q_hot) * 100
    )

    # --------------------------------------------------------
    # 8. HYDRAULIC CALCULATIONS
    # --------------------------------------------------------

    dp_hot = []
    dp_cold = []

    rho_hot = []
    rho_cold = []

    h_hot_profile = []
    h_cold_profile = []
    U_profile = []

    for th, tc in zip(Th, Tc):

        U, hi, ho, Reh, Rec = local_U(th, tc)

        ph = water_properties(th, P_hot)
        pc = water_properties(tc, P_cold)

        vh = m_hot / (ph["rho"] * A_inner)
        vc = m_cold / (pc["rho"] * A_annulus)

        if Reh < 3000 or Rec < 3000:
            raise ValueError("Turbulent-flow correlation invalid.")

        fh = (0.79 * np.log(Reh) - 1.64)**(-2)

        fc = (0.79 * np.log(Rec) - 1.64)**(-2)

        dp_hot.append(
            fh * ph["rho"] * vh**2 / (2 * D_inner)
        )

        dp_cold.append(
            fc * pc["rho"] * vc**2 / (2 * Dh_annulus)
        )

        rho_hot.append(ph["rho"])
        rho_cold.append(pc["rho"])

        h_hot_profile.append(hi)
        h_cold_profile.append(ho)
        U_profile.append(U)

    DP_hot = np.trapezoid(dp_hot, x)

    DP_cold = np.trapezoid(dp_cold, x)

    Vdot_hot = m_hot / rho_hot[0]

    Vdot_cold = m_cold / rho_cold[0]

    pump_hot = DP_hot * Vdot_hot / pump_efficiency

    pump_cold = DP_cold * Vdot_cold / pump_efficiency

    # --------------------------------------------------------
    # 9. RESULTS
    # --------------------------------------------------------

    return {

        "x": x,

        "Th": Th - 273.15,

        "Tc": Tc - 273.15,

        "hot_outlet": Th[-1] - 273.15,

        "cold_outlet": Tc[0] - 273.15,

        "heat_duty_kW": Q_hot / 1000,

        "cold_duty_kW": Q_cold / 1000,

        "energy_error_percent": energy_error,

        "area_m2": A_heat,

        "hot_pressure_drop_kPa": DP_hot / 1000,

        "cold_pressure_drop_kPa": DP_cold / 1000,

        "hot_pumping_power_W": pump_hot,

        "cold_pumping_power_W": pump_cold,

        "total_pumping_power_W": pump_hot + pump_cold,

        "hot_h_profile": np.array(h_hot_profile),

        "cold_h_profile": np.array(h_cold_profile),

        "U_profile": np.array(U_profile),

        "U_mean": np.mean(U_profile)

    }
