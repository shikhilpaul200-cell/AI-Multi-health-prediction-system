import pandas as pd
import streamlit as st
from utils.styles import apply_global_styles

from utils.database import (
    DATABASE_PATH,
    clear_prediction_history,
    delete_prediction,
    get_prediction_history,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Prediction History",
    page_icon="📜",
    layout="wide"
)
apply_global_styles()


# ============================================================
# HEADER
# ============================================================

st.title("📜 Prediction History")

st.write(
    "View, search, download and delete previously saved "
    "disease-prediction records."
)

st.caption(f"Database: {DATABASE_PATH}")

if st.button("🔄 Refresh History"):
    st.rerun()

st.divider()


# ============================================================
# LOAD DATABASE RECORDS
# ============================================================

try:
    history = get_prediction_history()

except Exception as error:
    st.error(f"Unable to load prediction history: {error}")
    st.stop()


# ============================================================
# EMPTY HISTORY
# ============================================================

if history.empty:
    st.info(
        "Prediction history is currently empty. "
        "Run a prediction first."
    )
    st.stop()


# ============================================================
# PREPARE DATA
# ============================================================

history["probability"] = pd.to_numeric(
    history["probability"],
    errors="coerce"
).fillna(0.0)

history["created_at"] = pd.to_datetime(
    history["created_at"],
    errors="coerce"
)

history["probability_display"] = history[
    "probability"
].apply(
    lambda value: f"{value * 100:.2f}%"
)


# ============================================================
# SUMMARY METRICS
# ============================================================

total_predictions = len(history)

low_risk_count = history[
    "risk_level"
].astype(str).str.contains(
    "Low",
    case=False,
    na=False
).sum()

moderate_risk_count = history[
    "risk_level"
].astype(str).str.contains(
    "Moderate",
    case=False,
    na=False
).sum()

high_risk_count = history[
    "risk_level"
].astype(str).str.contains(
    "High",
    case=False,
    na=False
).sum()

metric_1, metric_2, metric_3, metric_4 = st.columns(4)

metric_1.metric(
    "Total Predictions",
    int(total_predictions)
)

metric_2.metric(
    "Low Risk",
    int(low_risk_count)
)

metric_3.metric(
    "Moderate Risk",
    int(moderate_risk_count)
)

metric_4.metric(
    "High Risk",
    int(high_risk_count)
)

st.divider()


# ============================================================
# FILTERS
# ============================================================

st.subheader("🔍 Search and Filter")

filter_column_1, filter_column_2, filter_column_3 = st.columns(3)

with filter_column_1:
    patient_search = st.text_input(
        "Patient Name or ID",
        placeholder="Search patient"
    )

with filter_column_2:
    disease_options = [
        "All Diseases"
    ] + sorted(
        history["disease"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    selected_disease = st.selectbox(
        "Disease",
        options=disease_options,
        index=0
    )

with filter_column_3:
    risk_options = [
        "All Risk Levels"
    ] + sorted(
        history["risk_level"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    selected_risk = st.selectbox(
        "Risk Level",
        options=risk_options,
        index=0
    )


# ============================================================
# APPLY FILTERS
# ============================================================

filtered_history = history.copy()

if patient_search.strip():
    filtered_history = filtered_history[
        filtered_history["patient_name"]
        .astype(str)
        .str.contains(
            patient_search.strip(),
            case=False,
            na=False,
            regex=False
        )
    ]

if selected_disease != "All Diseases":
    filtered_history = filtered_history[
        filtered_history["disease"] == selected_disease
    ]

if selected_risk != "All Risk Levels":
    filtered_history = filtered_history[
        filtered_history["risk_level"] == selected_risk
    ]


# ============================================================
# DISPLAY TABLE
# ============================================================

st.subheader("📋 Saved Records")

if filtered_history.empty:
    st.warning(
        "No records match the selected filters."
    )

else:
    display_history = filtered_history[
        [
            "id",
            "patient_name",
            "disease",
            "prediction",
            "probability_display",
            "risk_level",
            "created_at"
        ]
    ].copy()

    display_history.columns = [
        "Record ID",
        "Patient Name / ID",
        "Disease",
        "Prediction",
        "Probability",
        "Risk Level",
        "Created At"
    ]

    display_history["Created At"] = display_history[
        "Created At"
    ].dt.strftime(
        "%d-%m-%Y %I:%M %p"
    )

    st.dataframe(
        display_history,
        width="stretch",
        hide_index=True
    )


# ============================================================
# DOWNLOAD CSV
# ============================================================

st.divider()
st.subheader("⬇️ Download Records")

csv_data = filtered_history[
    [
        "id",
        "patient_name",
        "disease",
        "prediction",
        "probability",
        "risk_level",
        "created_at"
    ]
].to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="📥 Download Prediction History",
    data=csv_data,
    file_name="prediction_history.csv",
    mime="text/csv",
    width="stretch"
)


# ============================================================
# DELETE ONE RECORD
# ============================================================

st.divider()
st.subheader("🗑️ Delete One Record")

record_ids = history["id"].astype(int).tolist()

selected_record_id = st.selectbox(
    "Select Record ID",
    options=record_ids
)

selected_record = history[
    history["id"] == selected_record_id
].iloc[0]

st.info(
    f"Selected record: {selected_record['patient_name']} | "
    f"{selected_record['disease']} | "
    f"{selected_record['risk_level']}"
)

confirm_delete = st.checkbox(
    "I confirm that I want to delete this record.",
    key="confirm_delete_record"
)

if st.button(
    "Delete Selected Record",
    disabled=not confirm_delete
):
    try:
        delete_prediction(
            int(selected_record_id)
        )

        st.success(
            "Record deleted successfully."
        )

        st.rerun()

    except Exception as error:
        st.error(
            f"Unable to delete record: {error}"
        )


# ============================================================
# CLEAR COMPLETE HISTORY
# ============================================================

st.divider()
st.subheader("⚠️ Clear Complete History")

st.warning(
    "This action will permanently delete all saved prediction records."
)

confirm_clear = st.checkbox(
    "I understand that all records will be deleted.",
    key="confirm_clear_history"
)

if st.button(
    "Clear All History",
    disabled=not confirm_clear
):
    try:
        clear_prediction_history()

        st.success(
            "Complete prediction history deleted."
        )

        st.rerun()

    except Exception as error:
        st.error(
            f"Unable to clear history: {error}"
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "AI Multi-Disease Prediction & Health Risk Analysis Platform | "
    "Prediction History"
)
