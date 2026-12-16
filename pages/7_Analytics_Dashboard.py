import pandas as pd
import plotly.express as px
import streamlit as st

from utils.database import get_prediction_history
from utils.styles import apply_global_styles


st.set_page_config(
    page_title="Health Analytics Dashboard",
    page_icon="📊",
    layout="wide",
)
apply_global_styles()


st.markdown(
    """
    <style>
    .main .block-container {
        max-width: 1350px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    div[data-testid="stMetric"] {
        border: 1px solid rgba(120, 120, 120, 0.22);
        padding: 16px;
        border-radius: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def normalize_probability(value):
    """Return probability as a number between 0 and 1."""
    try:
        probability = float(value)
        if probability > 1:
            probability /= 100
        return min(max(probability, 0.0), 1.0)
    except (TypeError, ValueError):
        return 0.0


def normalize_risk_level(value):
    """Standardise stored risk labels."""
    text = str(value).strip().lower()

    if "high" in text:
        return "High Risk"
    if "moderate" in text or "medium" in text:
        return "Moderate Risk"
    if "low" in text:
        return "Low Risk"

    return "Unknown"


def prepare_history_data(dataframe):
    cleaned = dataframe.copy()

    cleaned["probability"] = cleaned["probability"].apply(
        normalize_probability
    )
    cleaned["risk_level"] = cleaned["risk_level"].apply(
        normalize_risk_level
    )
    cleaned["created_at"] = pd.to_datetime(
        cleaned["created_at"],
        errors="coerce",
    )
    cleaned["patient_name"] = cleaned["patient_name"].fillna(
        "Anonymous"
    ).astype(str)
    cleaned["disease"] = cleaned["disease"].fillna(
        "Unknown"
    ).astype(str)
    cleaned["prediction"] = cleaned["prediction"].fillna(
        "Unknown"
    ).astype(str)

    return cleaned


def format_probability(value):
    return f"{float(value) * 100:.2f}%"


st.title("📊 Health Prediction Analytics Dashboard")

st.write(
    "Analyse disease predictions, risk categories, average probabilities "
    "and recent patient assessments."
)

st.warning(
    "⚠️ Dashboard values are educational AI estimates and are not "
    "confirmed medical diagnoses."
)

refresh_column, message_column = st.columns([1, 5])

with refresh_column:
    if st.button("🔄 Refresh Data", width="stretch"):
        st.rerun()

with message_column:
    st.caption(
        "Run a new prediction from any disease page and refresh this "
        "dashboard to see the latest data."
    )

st.divider()


try:
    history = get_prediction_history()
except Exception as error:
    st.error(f"Unable to load prediction history: {error}")
    st.stop()


if history.empty:
    st.info(
        "No records are available. Run a prediction from a disease page first."
    )
    st.stop()


history = prepare_history_data(history)
history = history.dropna(subset=["created_at"]).copy()

if history.empty:
    st.info("Prediction records exist, but their dates could not be read.")
    st.stop()


st.subheader("🔎 Dashboard Filters")

minimum_date = history["created_at"].min().date()
maximum_date = history["created_at"].max().date()

filter_1, filter_2, filter_3, filter_4 = st.columns(4)

with filter_1:
    disease_options = sorted(history["disease"].unique().tolist())
    selected_diseases = st.multiselect(
        "Disease",
        options=disease_options,
        default=disease_options,
    )

with filter_2:
    risk_order = ["Low Risk", "Moderate Risk", "High Risk", "Unknown"]
    risk_options = [
        risk
        for risk in risk_order
        if risk in history["risk_level"].unique()
    ]
    selected_risks = st.multiselect(
        "Risk Level",
        options=risk_options,
        default=risk_options,
    )

with filter_3:
    start_date = st.date_input(
        "Start Date",
        value=minimum_date,
        min_value=minimum_date,
        max_value=maximum_date,
    )

with filter_4:
    end_date = st.date_input(
        "End Date",
        value=maximum_date,
        min_value=minimum_date,
        max_value=maximum_date,
    )


if start_date > end_date:
    st.error("Start Date cannot be after End Date.")
    st.stop()


filtered_history = history[
    history["disease"].isin(selected_diseases)
    & history["risk_level"].isin(selected_risks)
    & (history["created_at"].dt.date >= start_date)
    & (history["created_at"].dt.date <= end_date)
].copy()


if filtered_history.empty:
    st.warning("No records match the selected filters.")
    st.stop()


total_predictions = len(filtered_history)

unique_patients = (
    filtered_history["patient_name"]
    .replace("Anonymous", pd.NA)
    .dropna()
    .nunique()
)

high_risk_count = (
    filtered_history["risk_level"] == "High Risk"
).sum()

average_probability = filtered_history["probability"].mean()

metric_1, metric_2, metric_3, metric_4 = st.columns(4)

metric_1.metric("Total Predictions", int(total_predictions))
metric_2.metric("Unique Named Patients", int(unique_patients))
metric_3.metric("High-Risk Records", int(high_risk_count))
metric_4.metric(
    "Average Disease Probability",
    format_probability(average_probability),
)

st.divider()


chart_column_1, chart_column_2 = st.columns(2)

with chart_column_1:
    st.subheader("🩺 Predictions by Disease")

    disease_counts = (
        filtered_history.groupby("disease", as_index=False)
        .size()
        .rename(columns={"size": "Predictions"})
        .sort_values("Predictions", ascending=False)
    )

    disease_figure = px.bar(
        disease_counts,
        x="disease",
        y="Predictions",
        text="Predictions",
        labels={
            "disease": "Disease",
            "Predictions": "Prediction Count",
        },
    )

    disease_figure.update_traces(textposition="outside")
    disease_figure.update_layout(
        height=420,
        xaxis_title="Disease",
        yaxis_title="Prediction Count",
        margin=dict(l=20, r=20, t=30, b=20),
    )

    st.plotly_chart(disease_figure, width="stretch")


with chart_column_2:
    st.subheader("⚠️ Risk-Level Distribution")

    risk_counts = (
        filtered_history["risk_level"]
        .value_counts()
        .reindex(risk_order, fill_value=0)
        .reset_index()
    )
    risk_counts.columns = ["Risk Level", "Predictions"]
    risk_counts = risk_counts[risk_counts["Predictions"] > 0]

    risk_figure = px.pie(
        risk_counts,
        names="Risk Level",
        values="Predictions",
        hole=0.55,
    )

    risk_figure.update_traces(
        textposition="inside",
        textinfo="percent+label",
    )
    risk_figure.update_layout(
        height=420,
        margin=dict(l=20, r=20, t=30, b=20),
    )

    st.plotly_chart(risk_figure, width="stretch")


chart_column_3, chart_column_4 = st.columns(2)

with chart_column_3:
    st.subheader("📈 Average Probability by Disease")

    average_by_disease = (
        filtered_history.groupby("disease", as_index=False)["probability"]
        .mean()
        .sort_values("probability", ascending=False)
    )
    average_by_disease["Average Probability (%)"] = (
        average_by_disease["probability"] * 100
    )

    probability_figure = px.bar(
        average_by_disease,
        x="disease",
        y="Average Probability (%)",
        text="Average Probability (%)",
        labels={"disease": "Disease"},
    )

    probability_figure.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside",
    )
    probability_figure.update_layout(
        height=420,
        xaxis_title="Disease",
        yaxis_title="Average Probability (%)",
        yaxis_range=[0, 100],
        margin=dict(l=20, r=20, t=30, b=20),
    )

    st.plotly_chart(probability_figure, width="stretch")


with chart_column_4:
    st.subheader("🗓️ Prediction Activity Over Time")

    daily_predictions = (
        filtered_history.assign(
            Prediction_Date=filtered_history["created_at"].dt.date
        )
        .groupby("Prediction_Date", as_index=False)
        .size()
        .rename(columns={"size": "Predictions"})
    )

    trend_figure = px.line(
        daily_predictions,
        x="Prediction_Date",
        y="Predictions",
        markers=True,
    )

    trend_figure.update_layout(
        height=420,
        xaxis_title="Date",
        yaxis_title="Prediction Count",
        margin=dict(l=20, r=20, t=30, b=20),
    )

    st.plotly_chart(trend_figure, width="stretch")


st.divider()
st.subheader("🧩 Disease and Risk Matrix")

risk_matrix = pd.crosstab(
    filtered_history["disease"],
    filtered_history["risk_level"],
)

for column in risk_order:
    if column not in risk_matrix.columns:
        risk_matrix[column] = 0

risk_matrix = risk_matrix[risk_order]
risk_matrix["Total"] = risk_matrix.sum(axis=1)

st.dataframe(
    risk_matrix.reset_index(),
    width="stretch",
    hide_index=True,
)


st.divider()
st.subheader("🕒 Recent Prediction Records")

maximum_records = min(50, len(filtered_history))
minimum_records = 1 if maximum_records < 5 else 5

default_records = min(10, maximum_records)

if minimum_records == maximum_records:
    recent_limit = maximum_records
else:
    recent_limit = st.slider(
        "Number of recent records",
        min_value=minimum_records,
        max_value=maximum_records,
        value=default_records,
        step=1,
    )

recent_records = (
    filtered_history.sort_values("created_at", ascending=False)
    .head(recent_limit)
    .copy()
)

recent_records["Probability"] = recent_records["probability"].apply(
    format_probability
)
recent_records["Created At"] = recent_records["created_at"].dt.strftime(
    "%d-%m-%Y %I:%M %p"
)

recent_display = recent_records[
    [
        "id",
        "patient_name",
        "disease",
        "prediction",
        "Probability",
        "risk_level",
        "Created At",
    ]
].copy()

recent_display.columns = [
    "Record ID",
    "Patient Name / ID",
    "Disease",
    "Prediction",
    "Probability",
    "Risk Level",
    "Created At",
]

st.dataframe(
    recent_display,
    width="stretch",
    hide_index=True,
)


st.divider()
st.subheader("⬇️ Download Analytics Data")

download_data = filtered_history[
    [
        "id",
        "patient_name",
        "disease",
        "prediction",
        "probability",
        "risk_level",
        "created_at",
    ]
].copy()

download_data["probability_percentage"] = (
    download_data["probability"] * 100
)

csv_data = download_data.to_csv(index=False).encode("utf-8")

st.download_button(
    label="📥 Download Filtered Analytics Data",
    data=csv_data,
    file_name="health_prediction_analytics.csv",
    mime="text/csv",
    width="stretch",
)


st.divider()

st.caption(
    "AI Multi-Disease Prediction & Health Risk Analysis Platform | "
    "Analytics Dashboard"
)
