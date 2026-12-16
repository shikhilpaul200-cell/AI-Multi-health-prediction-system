import plotly.graph_objects as go
import streamlit as st


def render_prediction_result(
    disease, probability, positive_prediction, risk_level, patient_summary
):
    """Render Kidney/Liver results using their existing 35%/70% risk bands."""
    percentage = probability * 100
    confidence = probability if positive_prediction else 1 - probability
    risk_icon, color = {
        "Low Risk": ("🟢", "#16a34a"),
        "Moderate Risk": ("🟡", "#f59e0b"),
        "High Risk": ("🔴", "#dc2626"),
    }[risk_level]

    result_column, gauge_column = st.columns([1, 1.35])
    with result_column:
        st.metric(f"Estimated {disease} Risk", f"{percentage:.2f}%")
        st.metric("Risk Category", f"{risk_icon} {risk_level}")
        st.metric("Prediction Confidence", f"{confidence * 100:.2f}%")
        if positive_prediction:
            st.error(f"⚠️ The model detected a higher likelihood of {disease.lower()}.")
        else:
            st.success(f"✅ The model detected a lower likelihood of {disease.lower()}.")

    with gauge_column:
        figure = go.Figure(go.Indicator(
            mode="gauge+number",
            value=percentage,
            number={"suffix": "%", "valueformat": ".2f"},
            title={"text": f"Estimated {disease} Risk"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 35], "color": "#dcfce7"},
                    {"range": [35, 70], "color": "#fef3c7"},
                    {"range": [70, 100], "color": "#fee2e2"},
                ],
                "threshold": {
                    "line": {"color": "#111827", "width": 4},
                    "thickness": 0.8,
                    "value": percentage,
                },
            },
        ))
        figure.update_layout(
            height=340, margin={"l": 25, "r": 25, "t": 70, "b": 20}
        )
        st.plotly_chart(figure, width="stretch")

    st.subheader("📈 Probability Breakdown")
    lower_column, disease_column = st.columns(2)
    lower_column.metric("Lower-Risk Probability", f"{(1 - probability) * 100:.2f}%")
    disease_column.metric(f"{disease} Probability", f"{percentage:.2f}%")
    st.progress(probability)

    st.divider()
    st.subheader("👤 Patient Health Summary")
    for column, (label, value) in zip(st.columns(len(patient_summary)), patient_summary):
        column.metric(label, value)
