
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from scipy.optimize import brentq

from heat_exchanger_engine import exchanger_simulation


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Heat Exchanger Simulator",
    page_icon="🌡️",
    layout="wide"
)

st.title("Double-Pipe Heat Exchanger Simulator")

st.markdown(
    "Engineering simulation platform for rating, "
    "thermal performance and preliminary exchanger design."
)


# --------------------------------------------------
# SIDEBAR INPUTS
# --------------------------------------------------

st.sidebar.header("Operating Conditions")

mode = st.sidebar.selectbox(
    "Simulation Mode",
    ["Rating", "Design"]
)

hot_inlet = st.sidebar.number_input(
    "Hot inlet temperature (°C)",
    value=80.0,
    min_value=30.0,
    max_value=150.0
)

cold_inlet = st.sidebar.number_input(
    "Cold inlet temperature (°C)",
    value=25.0,
    min_value=5.0,
    max_value=100.0
)

hot_flow = st.sidebar.number_input(
    "Hot mass flow rate (kg/s)",
    value=0.21832,
    min_value=0.01,
    max_value=2.0
)

cold_flow = st.sidebar.number_input(
    "Cold mass flow rate (kg/s)",
    value=0.31994,
    min_value=0.01,
    max_value=2.0
)

st.sidebar.header("Exchanger Geometry")

inner_diameter = st.sidebar.number_input(
    "Inner tube diameter (mm)",
    value=16.0,
    min_value=5.0,
    max_value=30.0
) / 1000

outer_diameter = st.sidebar.number_input(
    "Inner tube outer diameter (mm)",
    value=20.0,
    min_value=inner_diameter * 1000 + 0.1,
    max_value=40.0
) / 1000

annulus_diameter = st.sidebar.number_input(
    "Outer pipe inner diameter (mm)",
    value=32.0,
    min_value=outer_diameter * 1000 + 0.1,
    max_value=60.0
) / 1000

if mode == "Rating":

    length = st.sidebar.number_input(
        "Exchanger length (m)",
        value=5.0,
        min_value=0.5,
        max_value=30.0
    )

else:

    target_duty = st.sidebar.number_input(
        "Required heat duty (kW)",
        value=20.0,
        min_value=1.0,
        max_value=100.0
    )

st.sidebar.header("Material and Operating Parameters")

wall_conductivity = st.sidebar.number_input(
    "Tube wall conductivity (W/m K)",
    value=16.0,
    min_value=1.0,
    max_value=500.0
)

pressure = st.sidebar.number_input(
    "Operating pressure (bar)",
    value=1.01325,
    min_value=0.5,
    max_value=100.0
)

pump_efficiency = st.sidebar.slider(
    "Pump efficiency",
    min_value=0.30,
    max_value=0.95,
    value=0.70
)


# --------------------------------------------------
# SIMULATION BUTTON
# --------------------------------------------------

run = st.button(
    "Run Simulation",
    type="primary",
    use_container_width=True
)


# --------------------------------------------------
# SIMULATION
# --------------------------------------------------

if run:

    if hot_inlet <= cold_inlet:

        st.error(
            "Hot inlet temperature must exceed cold inlet temperature."
        )

        st.stop()

    pressure_pa = pressure * 100000

    def run_model(L):

        return exchanger_simulation(

            hot_inlet_C=hot_inlet,

            cold_inlet_C=cold_inlet,

            m_hot=hot_flow,

            m_cold=cold_flow,

            length=L,

            D_inner=inner_diameter,

            D_outer=outer_diameter,

            D_annulus=annulus_diameter,

            P_hot=pressure_pa,

            P_cold=pressure_pa,

            k_wall=wall_conductivity,

            pump_efficiency=pump_efficiency

        )

    try:

        with st.spinner("Solving heat exchanger model..."):

            if mode == "Rating":

                result = run_model(length)

            else:

                def duty_residual(L):

                    return (
                        run_model(L)["heat_duty_kW"]
                        - target_duty
                    )

                # Search for a valid design-length bracket.
                lengths = np.linspace(0.5, 30.0, 15)

                valid = []

                for L in lengths:

                    try:

                        value = duty_residual(L)

                        if np.isfinite(value):
                            valid.append((L, value))

                    except Exception:
                        continue

                bracket = None

                for i in range(len(valid) - 1):

                    L1, f1 = valid[i]
                    L2, f2 = valid[i + 1]

                    if f1 * f2 <= 0:

                        bracket = (L1, L2)
                        break

                if bracket is None:

                    st.error(
                        "Required duty could not be bracketed "
                        "within the tested length range. "
                        "Try a lower target duty or different flow rates."
                    )

                    st.stop()

                required_length = brentq(
                    duty_residual,
                    bracket[0],
                    bracket[1],
                    xtol=1e-3
                )

                result = run_model(required_length)

        # --------------------------------------------------
        # RESULTS
        # --------------------------------------------------

        st.success("Simulation completed successfully.")

        st.subheader("Performance Summary")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Heat Duty",
            f"{result['heat_duty_kW']:.3f} kW"
        )

        c2.metric(
            "Hot Outlet",
            f"{result['hot_outlet']:.2f} °C"
        )

        c3.metric(
            "Cold Outlet",
            f"{result['cold_outlet']:.2f} °C"
        )

        c4.metric(
            "Heat Transfer Area",
            f"{result['area_m2']:.3f} m²"
        )

        st.subheader("Hydraulic Performance")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Hot-side pressure drop",
            f"{result['hot_pressure_drop_kPa']:.3f} kPa"
        )

        c2.metric(
            "Cold-side pressure drop",
            f"{result['cold_pressure_drop_kPa']:.3f} kPa"
        )

        c3.metric(
            "Total pumping power",
            f"{result['total_pumping_power_W']:.3f} W"
        )

        st.metric(
            "Energy balance error",
            f"{result['energy_error_percent']:.8f}%"
        )

        # --------------------------------------------------
        # TEMPERATURE PROFILE
        # --------------------------------------------------

        st.subheader("Temperature Profiles")

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=result["x"],
                y=result["Th"],
                mode="lines",
                name="Hot fluid"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=result["x"],
                y=result["Tc"],
                mode="lines",
                name="Cold fluid"
            )
        )

        fig.update_layout(
            xaxis_title="Exchanger length (m)",
            yaxis_title="Temperature (°C)",
            template="plotly_white",
            hovermode="x unified"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # --------------------------------------------------
        # LOCAL HEAT TRANSFER COEFFICIENTS
        # --------------------------------------------------

        st.subheader("Local Heat Transfer Coefficients")

        fig_h = go.Figure()

        fig_h.add_trace(
            go.Scatter(
                x=result["x"],
                y=result["hot_h_profile"],
                name="Hot-side h",
                mode="lines"
            )
        )

        fig_h.add_trace(
            go.Scatter(
                x=result["x"],
                y=result["cold_h_profile"],
                name="Cold-side h",
                mode="lines"
            )
        )

        fig_h.update_layout(
            xaxis_title="Exchanger length (m)",
            yaxis_title="Heat transfer coefficient (W/m² K)",
            template="plotly_white"
        )

        st.plotly_chart(
            fig_h,
            use_container_width=True
        )

        # --------------------------------------------------
        # RESULTS TABLE AND DOWNLOAD
        # --------------------------------------------------

        st.subheader("Detailed Results")

        results_table = pd.DataFrame({

            "Parameter": [
                "Exchanger length (m)",
                "Heat transfer area (m²)",
                "Hot outlet temperature (°C)",
                "Cold outlet temperature (°C)",
                "Heat duty (kW)",
                "Mean overall U (W/m² K)",
                "Hot pressure drop (kPa)",
                "Cold pressure drop (kPa)",
                "Total pumping power (W)",
                "Energy balance error (%)"
            ],

            "Value": [
                result["x"][-1],
                result["area_m2"],
                result["hot_outlet"],
                result["cold_outlet"],
                result["heat_duty_kW"],
                result["U_mean"],
                result["hot_pressure_drop_kPa"],
                result["cold_pressure_drop_kPa"],
                result["total_pumping_power_W"],
                result["energy_error_percent"]
            ]

        })

        st.dataframe(
            results_table,
            use_container_width=True,
            hide_index=True
        )

        csv = results_table.to_csv(index=False)

        st.download_button(
            "Download Results as CSV",
            data=csv,
            file_name="heat_exchanger_results.csv",
            mime="text/csv"
        )

    except Exception as e:

        st.error(f"Simulation error: {e}")

        st.info(
            "Check the operating conditions, geometry and "
            "validity of the selected flow regime."
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Double-Pipe Heat Exchanger Simulator | "
    "Python • CoolProp • SciPy • Streamlit"
)
