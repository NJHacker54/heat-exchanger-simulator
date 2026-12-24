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
def exchanger_schematic():
    fig = go.Figure()
    # outer pipe shell
    fig.add_shape(type="rect", x0=0.8, x1=9.2, y0=1.05, y1=3.0,
                 line=dict(color="#64748b", width=3), fillcolor="#e9eef5")
    # inner tube
    fig.add_shape(type="rect", x0=0.8, x1=9.2, y0=1.72, y1=2.33,
                 line=dict(color="#52647b", width=2), fillcolor="#d9e3ef")
    # fluid zones
    fig.add_shape(type="rect", x0=0.84, x1=9.16, y0=1.78, y1=2.27,
                 line=dict(width=0), fillcolor="#f8b4a8")
    # annulus top and bottom coloured bands
    fig.add_shape(type="rect", x0=0.84, x1=9.16, y0=2.39, y1=2.94,
                 line=dict(width=0), fillcolor="#c5dcf7")
    fig.add_shape(type="rect", x0=0.84, x1=9.16, y0=1.11, y1=1.66,
                 line=dict(width=0), fillcolor="#c5dcf7")
    # arrows
    for x in [2.0, 4.2, 6.4, 8.1]:
        fig.add_annotation(x=x+0.55, y=2.02, ax=x-0.1, ay=2.02,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=3, arrowsize=1.25, arrowwidth=3, arrowcolor="#d94b3d")
    for x in [2.0, 4.2, 6.4, 8.1]:
        fig.add_annotation(x=x-0.55, y=2.66, ax=x+0.1, ay=2.66,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=3, arrowsize=1.25, arrowwidth=3, arrowcolor="#2868c7")
    # labels and nozzle markers
    annotations = [
        dict(x=0.75,y=3.28,text="<b>HOT INLET</b><br>80°C",showarrow=False,font=dict(color="#c33d32",size=11),xanchor="left"),
        dict(x=9.25,y=1.95,text="<b>HOT OUTLET</b>",showarrow=False,font=dict(color="#c33d32",size=11),xanchor="left"),
        dict(x=9.25,y=2.82,text="<b>COLD INLET</b><br>25°C",showarrow=False,font=dict(color="#2868c7",size=11),xanchor="left"),
        dict(x=0.75,y=0.75,text="<b>COLD OUTLET</b>",showarrow=False,font=dict(color="#2868c7",size=11),xanchor="left"),
        dict(x=5,y=2.05,text="INNER TUBE · HOT SIDE",showarrow=False,font=dict(color="#7e2f2a",size=10)),
        dict(x=5,y=2.67,text="ANNULUS · COLD SIDE",showarrow=False,font=dict(color="#24518d",size=10)),
        dict(x=5,y=0.28,text="COUNTER-CURRENT FLOW  ←  →",showarrow=False,font=dict(color="#64748b",size=10))
    ]
    fig.update_layout(
        height=300, margin=dict(l=8,r=110,t=12,b=12),
        xaxis=dict(range=[0,12],visible=False,fixedrange=True),
        yaxis=dict(range=[0,3.6],visible=False,fixedrange=True),
        plot_bgcolor="white", paper_bgcolor="white", showlegend=False
    )
    for a in annotations:
        fig.add_annotation(**a)
    return fig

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
    st.plotly_chart(exchanger_schematic(), use_container_width=True, config={"displayModeBar": False})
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
