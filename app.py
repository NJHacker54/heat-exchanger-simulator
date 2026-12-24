import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.optimize import brentq

from heat_exchanger_engine import exchanger_simulation

# ---------------------------------------------------------------------
# PAGE + VISUAL SYSTEM
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="THERMOX | Heat Exchanger Engineering Workbench",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f4f6fb; color: #172033; }
.block-container { padding-top: 1.35rem; padding-bottom: 2rem; max-width: 1600px; }
h1,h2,h3 { font-family: 'Space Grotesk', sans-serif; letter-spacing: -0.025em; }
[data-testid="stSidebar"] { background: #101a2b; }
[data-testid="stSidebar"] * { color: #e8eef8 !important; }
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] input { background: #1c2a40 !important; }
.hero {
  background: linear-gradient(115deg,#14243b 0%,#203c60 58%,#245b78 100%);
  color: white; padding: 1.35rem 1.55rem; border-radius: 18px;
  margin-bottom: 1.1rem; box-shadow: 0 10px 28px rgba(24,44,72,.13);
}
.hero-kicker { color:#9fc8e8; font-size:.72rem; font-weight:700; letter-spacing:.16em; }
.hero-title { font-family:'Space Grotesk'; font-size:1.85rem; font-weight:700; margin:.25rem 0; }
.hero-sub { color:#d4e1ef; font-size:.92rem; }
.section-label { color:#53647a; font-size:.72rem; font-weight:700; letter-spacing:.12em; margin:.45rem 0 .65rem; }
.panel {
  background:#fff; border:1px solid #e3e9f1; border-radius:15px;
  padding:1rem 1.1rem; box-shadow:0 3px 14px rgba(20,38,62,.045);
  margin-bottom:.85rem;
}
.metric-label { color:#718096; font-size:.68rem; font-weight:700; letter-spacing:.08em; }
.metric-value { color:#172033; font-family:'Space Grotesk'; font-size:1.38rem; font-weight:700; margin-top:.12rem; }
.metric-note { color:#8190a3; font-size:.72rem; margin-top:.1rem; }
div[data-testid="stMetric"] {
 background:white; border:1px solid #e3e9f1; border-radius:12px;
 padding: .72rem .85rem; box-shadow:0 3px 12px rgba(20,38,62,.035);
}
div[data-testid="stMetricLabel"] { color:#718096; }
div[data-testid="stMetricValue"] { font-family:'Space Grotesk'; color:#172033; }
.stButton > button[kind="primary"] {
 background:#2459d3; border:0; border-radius:10px; font-weight:700; min-height:2.8rem;
}
.small-muted { color:#78879a; font-size:.78rem; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# HEADER
# ---------------------------------------------------------------------
st.markdown("""
<div class="hero">
  <div class="hero-kicker">THERMOX · ENGINEERING WORKBENCH · VERSION 2.0</div>
  <div class="hero-title">Double-Pipe Heat Exchanger Simulator</div>
  <div class="hero-sub">Thermal rating · Inverse design · Hydraulic assessment · Parametric analysis</div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# INPUTS
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown("## THERMOX")
    st.caption("PROCESS SIMULATION SUITE")
    st.divider()
    st.markdown("### 01 · Analysis mode")
    mode = st.selectbox("Simulation mode", ["Rating", "Design"])
    st.markdown("### 02 · Process conditions")
    hot_inlet = st.number_input("Hot inlet temperature (°C)", 30.0, 150.0, 80.0, 1.0)
    cold_inlet = st.number_input("Cold inlet temperature (°C)", 5.0, 100.0, 25.0, 1.0)
    hot_flow = st.number_input("Hot mass flow (kg/s)", 0.01, 2.0, 0.21832, 0.01, format="%.5f")
    cold_flow = st.number_input("Cold mass flow (kg/s)", 0.01, 2.0, 0.31994, 0.01, format="%.5f")
    pressure = st.number_input("Operating pressure (bar)", 0.5, 100.0, 1.01325, 0.1)
    st.markdown("### 03 · Geometry")
    inner_mm = st.number_input("Inner tube ID (mm)", 5.0, 30.0, 16.0, 0.5)
    outer_min = inner_mm + 0.1
    outer_mm = st.number_input("Inner tube OD (mm)", min_value=float(outer_min), max_value=40.0, value=max(20.0, float(outer_min)), step=0.5)
    ann_min = outer_mm + 0.1
    annulus_mm = st.number_input("Outer pipe ID (mm)", min_value=float(ann_min), max_value=60.0, value=max(32.0, float(ann_min)), step=0.5)
    if mode == "Rating":
        length = st.number_input("Exchanger length (m)", 0.5, 30.0, 5.0, 0.5)
        target_duty = None
    else:
        target_duty = st.number_input("Required heat duty (kW)", 1.0, 100.0, 20.0, 0.5)
        length = None
    st.markdown("### 04 · Material & utilities")
    wall_k = st.number_input("Wall conductivity (W/m·K)", 1.0, 500.0, 16.0, 1.0)
    pump_eff = st.slider("Pump efficiency", 0.30, 0.95, 0.70, 0.01)
    n_points = st.select_slider("Profile resolution", options=[50, 100, 150, 200], value=100)
    run = st.button("▶  RUN SIMULATION", type="primary", use_container_width=True)
    st.caption("Model basis: water–water, counter-current, turbulent-flow correlation.")

# ---------------------------------------------------------------------
# ENGINEERING SCHEMATIC
# ---------------------------------------------------------------------
def exchanger_schematic(hot_temp=80, cold_temp=25):
    """Stylised longitudinal schematic of a double-pipe counter-current exchanger."""
    return f"""
    <div style="background:#0b1424;border:1px solid #263b56;
    border-radius:18px;padding:12px;overflow:hidden;">
    <svg viewBox="0 0 1100 490" width="100%"
    xmlns="http://www.w3.org/2000/svg">
    <defs>
      <linearGradient id="hx_bg" x2="0" y2="1">
        <stop stop-color="#14253c"/><stop offset="1" stop-color="#091321"/>
      </linearGradient>
      <linearGradient id="hx_steel" x2="0" y2="1">
        <stop stop-color="#9fb4ca"/><stop offset=".5" stop-color="#405671"/>
        <stop offset="1" stop-color="#172a43"/>
      </linearGradient>
      <linearGradient id="hx_hot" x2="0" y2="1">
        <stop stop-color="#ffb19a"/><stop offset=".5" stop-color="#f05245"/>
        <stop offset="1" stop-color="#9f2637"/>
      </linearGradient>
      <linearGradient id="hx_cold" x2="0" y2="1">
        <stop stop-color="#8be5ff"/><stop offset=".5" stop-color="#2688e8"/>
        <stop offset="1" stop-color="#174a9b"/>
      </linearGradient>
      <marker id="hx_redArrow" markerWidth="9" markerHeight="9"
      refX="7" refY="4" orient="auto">
        <path d="M0 0 L8 4 L0 8 Z" fill="#ff765f"/>
      </marker>
      <marker id="hx_blueArrow" markerWidth="9" markerHeight="9"
      refX="7" refY="4" orient="auto">
        <path d="M0 0 L8 4 L0 8 Z" fill="#56bdff"/>
      </marker>
    </defs>

    <rect width="1100" height="490" rx="12" fill="url(#hx_bg)"/>
    <g stroke="#7ca2c5" opacity=".07" stroke-width="1">
      {''.join(f'<path d="M{x} 0 V490"/>' for x in range(30,1100,35))}
      {''.join(f'<path d="M0 {y} H1100"/>' for y in range(20,490,35))}
    </g>

    <text x="35" y="42" fill="#e5f0ff" font-size="21"
    font-weight="700" letter-spacing="2">THERMAL EQUIPMENT / HX-001</text>
    <text x="36" y="66" fill="#7995b4" font-size="12"
    letter-spacing="2">DOUBLE-PIPE · COUNTER-CURRENT · WATER / WATER</text>
    <rect x="900" y="25" width="160" height="30" rx="15"
    fill="#123b35" stroke="#267c69"/>
    <circle cx="919" cy="40" r="5" fill="#45e0ad"/>
    <text x="932" y="45" fill="#75e9c0" font-size="11"
    font-weight="700">MODEL SCHEMATIC</text>

    <!-- Outer pipe and annular cold-fluid region -->
    <rect x="130" y="145" width="790" height="210" rx="12"
    fill="url(#hx_steel)" stroke="#a9bfd4" stroke-width="3"/>
    <rect x="142" y="157" width="766" height="186" rx="5"
    fill="url(#hx_cold)" opacity=".48"/>

    <!-- Inner tube wall and hot-fluid core -->
    <rect x="130" y="218" width="790" height="64" rx="5"
    fill="#9caec2" stroke="#d0deed" stroke-width="3"/>
    <rect x="141" y="227" width="768" height="46" rx="3"
    fill="url(#hx_hot)"/>

    <!-- Hot fluid flows left to right -->
    <g stroke="#ffb09a" stroke-width="4" fill="none"
       marker-end="url(#hx_redArrow)">
      <path d="M205 250 H290"/><path d="M365 250 H450"/>
      <path d="M525 250 H610"/><path d="M685 250 H770"/>
    </g>

    <!-- Cold fluid flows right to left in the annulus -->
    <g stroke="#9ce4ff" stroke-width="3.5" fill="none"
       marker-end="url(#hx_blueArrow)">
      <path d="M850 185 H770"/><path d="M680 185 H600"/>
      <path d="M510 185 H430"/><path d="M850 315 H770"/>
      <path d="M680 315 H600"/><path d="M510 315 H430"/>
    </g>

    <rect x="400" y="163" width="250" height="28" rx="14"
    fill="#102e54" opacity=".9"/>
    <text x="525" y="182" text-anchor="middle" fill="#bce7ff"
    font-size="12" font-weight="700" letter-spacing="1">
      COLD SIDE · ANNULUS</text>
    <rect x="400" y="236" width="250" height="27" rx="13"
    fill="#762e35" opacity=".8"/>
    <text x="525" y="254" text-anchor="middle" fill="#ffe1d8"
    font-size="12" font-weight="700" letter-spacing="1">
      HOT SIDE · INNER TUBE</text>

    <!-- Connections and port markers -->
    <g stroke-width="2" fill="none">
      <path d="M130 250 H65" stroke="#ff765f"/>
      <path d="M920 250 H985" stroke="#ff765f"/>
      <path d="M920 185 H985" stroke="#56bdff"/>
      <path d="M130 315 H65" stroke="#56bdff"/>
    </g>
    <circle cx="130" cy="250" r="7" fill="#ff765f"/>
    <circle cx="920" cy="250" r="7" fill="#ff765f"/>
    <circle cx="920" cy="185" r="7" fill="#56bdff"/>
    <circle cx="130" cy="315" r="7" fill="#56bdff"/>

    <text x="45" y="110" fill="#ff927d" font-size="15"
    font-weight="700">HOT INLET</text>
    <text x="45" y="132" fill="#ffd1c8" font-size="14">
      {hot_temp:.1f} °C</text>
    <text x="990" y="225" fill="#ff927d" font-size="14"
    font-weight="700">HOT OUTLET</text>
    <text x="990" y="145" fill="#74caff" font-size="14"
    font-weight="700">COLD INLET</text>
    <text x="990" y="165" fill="#c3eaff" font-size="14">
      {cold_temp:.1f} °C</text>
    <text x="45" y="390" fill="#74caff" font-size="14"
    font-weight="700">COLD OUTLET</text>

    <path d="M145 405 H905" stroke="#7690ad"
    stroke-width="1.5" stroke-dasharray="5 5"/>
    <path d="M145 397 V413 M905 397 V413"
    stroke="#7690ad" stroke-width="1.5"/>
    <text x="525" y="429" fill="#9db1c8" font-size="12"
    text-anchor="middle" letter-spacing="2">EXCHANGER LENGTH · L</text>

    <circle cx="390" cy="462" r="5" fill="#ff765f"/>
    <text x="402" y="466" fill="#d7e3f1" font-size="12">HOT FLUID →</text>
    <circle cx="560" cy="462" r="5" fill="#56bdff"/>
    <text x="572" y="466" fill="#d7e3f1" font-size="12">← COLD FLUID</text>
    </svg></div>
    """

st.markdown('<div class="section-label">PROCESS CONFIGURATION</div>', unsafe_allow_html=True)
top_a, top_b = st.columns([1.05, 1.5], gap="large")
with top_a:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("**MODEL SPECIFICATION**")
    st.markdown(f"""
    <div class="small-muted">EQUIPMENT</div><b>Double-pipe exchanger</b><br>
    <div class="small-muted">FLOW ARRANGEMENT</div><b>Counter-current · Single pass</b><br>
    <div class="small-muted">WORKING FLUIDS</div><b>Water / Water</b><br>
    <div class="small-muted">THERMAL MODEL</div><b>Variable properties · Local U</b><br>
    <div class="small-muted">NUMERICAL METHOD</div><b>ODE integration + shooting method</b>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
with top_b:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("**DOUBLE-PIPE COUNTER-CURRENT SCHEMATIC**")
    import streamlit.components.v1 as components
    components.html(
        exchanger_schematic(hot_inlet, cold_inlet),
        height=520,
        scrolling=False
    )
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------
# RUN MODEL
# ---------------------------------------------------------------------
if run:
    if hot_inlet <= cold_inlet:
        st.error("Hot inlet temperature must exceed cold inlet temperature.")
        st.stop()

    pressure_pa = pressure * 100000.0

    def run_model(L):
        return exchanger_simulation(
            hot_inlet_C=hot_inlet,
            cold_inlet_C=cold_inlet,
            m_hot=hot_flow,
            m_cold=cold_flow,
            length=float(L),
            D_inner=inner_mm / 1000,
            D_outer=outer_mm / 1000,
            D_annulus=annulus_mm / 1000,
            P_hot=pressure_pa,
            P_cold=pressure_pa,
            k_wall=wall_k,
            pump_efficiency=pump_eff,
            n_points=n_points,
        )

    try:
        with st.spinner("Solving coupled thermal and hydraulic model…"):
            if mode == "Rating":
                result = run_model(length)
                actual_length = length
            else:
                # Coarse bracket scan first; then Brent root refinement.
                scan_lengths = np.linspace(0.5, 30.0, 9)
                valid = []
                for trial_L in scan_lengths:
                    try:
                        duty = run_model(trial_L)["heat_duty_kW"]
                        if np.isfinite(duty):
                            valid.append((trial_L, duty - target_duty))
                    except Exception:
                        pass
                bracket = None
                for (l1, f1), (l2, f2) in zip(valid[:-1], valid[1:]):
                    if f1 == 0 or f1 * f2 < 0:
                        bracket = (l1, l2)
                        break
                if bracket is None:
                    st.error("Target duty could not be bracketed between 0.5 m and 30 m. Reduce the target duty or adjust flow rates / geometry.")
                    st.stop()
                actual_length = brentq(
                    lambda L: run_model(L)["heat_duty_kW"] - target_duty,
                    bracket[0], bracket[1], xtol=2e-3
                )
                result = run_model(actual_length)

        st.session_state["hx_result"] = result
        st.session_state["hx_length"] = actual_length
        st.session_state["hx_mode"] = mode
        st.session_state["hx_inputs"] = {
            "hot_inlet": hot_inlet, "cold_inlet": cold_inlet,
            "hot_flow": hot_flow, "cold_flow": cold_flow,
            "inner_mm": inner_mm, "outer_mm": outer_mm, "annulus_mm": annulus_mm
        }
        st.success("Simulation converged. Results are available below.")
    except Exception as exc:
        st.error(f"Simulation failed: {exc}")
        st.info("Check that the selected flow conditions remain within the model's turbulent-flow and liquid-water assumptions.")

# ---------------------------------------------------------------------
# RESULTS (persist after rerun)
# ---------------------------------------------------------------------
if "hx_result" in st.session_state:
    result = st.session_state["hx_result"]
    actual_length = st.session_state["hx_length"]

    st.markdown('<div class="section-label">LIVE PERFORMANCE PREVIEW</div>', unsafe_allow_html=True)
    k1,k2,k3,k4 = st.columns(4)
    k1.metric("HEAT DUTY", f"{result['heat_duty_kW']:.2f} kW")
    k2.metric("MEAN OVERALL U", f"{result['U_mean']:.0f} W/m²·K")
    k3.metric("HEAT TRANSFER AREA", f"{result['area_m2']:.3f} m²")
    k4.metric("TOTAL PUMPING POWER", f"{result['total_pumping_power_W']:.2f} W")

    h1,h2,h3,h4 = st.columns(4)
    h1.metric("HOT OUTLET", f"{result['hot_outlet']:.2f} °C")
    h2.metric("COLD OUTLET", f"{result['cold_outlet']:.2f} °C")
    h3.metric("HOT-SIDE ΔP", f"{result['hot_pressure_drop_kPa']:.2f} kPa")
    h4.metric("COLD-SIDE ΔP", f"{result['cold_pressure_drop_kPa']:.2f} kPa")

    tab1, tab2, tab3, tab4 = st.tabs(["Thermal profiles", "Heat-transfer analysis", "Hydraulic analysis", "Results & export"])
    with tab1:
        st.markdown("#### Axial temperature distribution")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=result["x"], y=result["Th"], mode="lines", name="Hot fluid", line=dict(color="#d94b3d",width=3)))
        # Tc is stored in the solver's x-coordinate convention; counter-current fluid is plotted against the same axial coordinate.
        fig.add_trace(go.Scatter(x=result["x"], y=result["Tc"], mode="lines", name="Cold fluid", line=dict(color="#2868c7",width=3)))
        fig.update_layout(template="plotly_white", height=390, margin=dict(l=10,r=10,t=20,b=10),
                          xaxis_title="Axial coordinate (m)", yaxis_title="Temperature (°C)",
                          hovermode="x unified", legend=dict(orientation="h",y=1.08))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Profiles are reported in the solver coordinate convention. The cold-side profile is integrated counter-currently.")
    with tab2:
        c1,c2 = st.columns(2)
        with c1:
            st.markdown("#### Local film coefficients")
            fig_h = go.Figure()
            fig_h.add_trace(go.Scatter(x=result["x"], y=result["hot_h_profile"], name="Hot-side h", line=dict(color="#d94b3d",width=2.5)))
            fig_h.add_trace(go.Scatter(x=result["x"], y=result["cold_h_profile"], name="Cold-side h", line=dict(color="#2868c7",width=2.5)))
            fig_h.update_layout(template="plotly_white",height=350,xaxis_title="Axial coordinate (m)",yaxis_title="h (W/m²·K)")
            st.plotly_chart(fig_h,use_container_width=True)
        with c2:
            st.markdown("#### Local overall heat-transfer coefficient")
            fig_u = go.Figure()
            fig_u.add_trace(go.Scatter(x=result["x"],y=result["U_profile"],name="Local U",line=dict(color="#7356c7",width=2.7),fill="tozeroy"))
            fig_u.update_layout(template="plotly_white",height=350,xaxis_title="Axial coordinate (m)",yaxis_title="U (W/m²·K)")
            st.plotly_chart(fig_u,use_container_width=True)
        st.caption("Film coefficients and U are calculated locally using temperature-dependent water properties.")
    with tab3:
        st.markdown("#### Hydraulic performance")
        d1,d2 = st.columns(2)
        d1.metric("Hot-side pumping power",f"{result['hot_pumping_power_W']:.3f} W")
        d2.metric("Cold-side pumping power",f"{result['cold_pumping_power_W']:.3f} W")
        st.markdown("Pressure drops are calculated for straight flow passages; fittings, entrance/exit and return-bend losses are not included.")
    with tab4:
        st.markdown("#### Simulation report")
        report = pd.DataFrame({
            "Parameter": [
                "Simulation mode", "Exchanger length (m)", "Heat transfer area (m²)",
                "Hot outlet temperature (°C)", "Cold outlet temperature (°C)",
                "Heat duty (kW)", "Cold-side duty (kW)", "Mean overall U (W/m²·K)",
                "Hot pressure drop (kPa)", "Cold pressure drop (kPa)",
                "Hot pumping power (W)", "Cold pumping power (W)",
                "Total pumping power (W)", "Energy balance error (%)"
            ],
            "Value": [
                st.session_state["hx_mode"], actual_length, result["area_m2"],
                result["hot_outlet"], result["cold_outlet"], result["heat_duty_kW"],
                result["cold_duty_kW"], result["U_mean"], result["hot_pressure_drop_kPa"],
                result["cold_pressure_drop_kPa"], result["hot_pumping_power_W"],
                result["cold_pumping_power_W"], result["total_pumping_power_W"],
                result["energy_error_percent"]
            ]
        })
        st.dataframe(report, use_container_width=True, hide_index=True)
        st.download_button("↓  Download engineering results (CSV)", report.to_csv(index=False),
                           "thermox_simulation_results.csv","text/csv",type="primary")

else:
    st.markdown('<div class="panel"><b>Awaiting simulation</b><p class="small-muted">Configure process conditions and geometry in the left panel, then run the model to populate thermal, hydraulic and local coefficient analyses.</p></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------
# MODEL BASIS / LIMITATIONS
# ---------------------------------------------------------------------
with st.expander("Model basis, assumptions & limitations"):
    st.markdown("""
    - Working fluid: water on both sides; single-phase liquid operation.
    - Flow arrangement: double-pipe, counter-current.
    - Local thermophysical properties are evaluated using CoolProp.
    - Local heat-transfer coefficients use the Gnielinski turbulent-flow correlation.
    - The annulus is represented using hydraulic diameter; this is an approximation and is not an annulus-specific correlation.
    - Pressure-drop calculations include straight-channel friction only; fittings, entrance/exit, return bends and elevation effects are excluded.
    - The model is a preliminary thermal-hydraulic simulator, not a mechanically rated or code-certified equipment design.
    """)

st.divider()
st.caption("THERMOX Engineering Workbench  |  Python · CoolProp · SciPy · NumPy · Plotly · Streamlit")
