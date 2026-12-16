# ============================================================
# DIABETES DISEASE PREDICTION PAGE
# AI Multi-Disease Prediction & Health Risk Analysis Platform
# ============================================================

from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.database import save_prediction
from utils.styles import apply_global_styles


# ============================================================
# PAGE CONFIGURATION
# This must be the first Streamlit command
# ============================================================

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩸",
    layout="wide"
)
apply_global_styles()


# ============================================================
# PAGE CSS
# ============================================================

st.markdown(
    """
    <style>
    .main .block-container {
        max-width: 1200px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    div[data-testid="stMetric"] {
        border: 1px solid rgba(120, 120, 120, 0.22);
        padding: 15px;
        border-radius: 14px;
    }

    div[data-testid="stFormSubmitButton"] > button {
        min-height: 48px;
        border-radius: 12px;
        font-weight: 700;
    }

    div[data-testid="stExpander"] {
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIRECTORY = PROJECT_ROOT / "models"


# ============================================================
# DEFAULT DIABETES FEATURES
# ============================================================

DEFAULT_FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]


# ============================================================
# MODEL FILE FINDER
# ============================================================

def find_existing_file(
    candidate_names: list[str],
    search_pattern: str,
    excluded_words: tuple[str, ...] = ()
) -> Path | None:
    """
    Find a model artifact using expected names or wildcard search.
    """

    for filename in candidate_names:
        candidate_path = MODELS_DIRECTORY / filename

        if candidate_path.exists():
            return candidate_path

    if MODELS_DIRECTORY.exists():
        for candidate_path in sorted(
            MODELS_DIRECTORY.glob(search_pattern)
        ):
            lowercase_name = candidate_path.name.lower()

            if not any(
                excluded_word in lowercase_name
                for excluded_word in excluded_words
            ):
                return candidate_path

    return None


MODEL_PATH = find_existing_file(
    candidate_names=[
        "diabetes_model.pkl",
        "diabetic_model.pkl",
        "diabetes_prediction_model.pkl"
    ],
    search_pattern="*diabet*.pkl",
    excluded_words=(
        "scaler",
        "metadata",
        "encoder"
    )
)

SCALER_PATH = find_existing_file(
    candidate_names=[
        "diabetes_scaler.pkl",
        "diabetic_scaler.pkl",
        "diabetes_prediction_scaler.pkl"
    ],
    search_pattern="*diabet*scaler*.pkl"
)

METADATA_PATH = find_existing_file(
    candidate_names=[
        "diabetes_model_metadata.pkl",
        "diabetes_metadata.pkl",
        "diabetic_model_metadata.pkl"
    ],
    search_pattern="*diabet*metadata*.pkl"
)


# ============================================================
# LOAD MODEL ARTIFACTS
# ============================================================

@st.cache_resource
def load_diabetes_artifacts(
    model_path: str,
    scaler_path: str | None,
    metadata_path: str | None
):
    """
    Load and cache the Diabetes model, scaler and metadata.
    """

    model = joblib.load(model_path)

    scaler = None

    if scaler_path:
        scaler = joblib.load(scaler_path)

    metadata = {}

    if metadata_path:
        loaded_metadata = joblib.load(metadata_path)

        if isinstance(loaded_metadata, dict):
            metadata = loaded_metadata

    return model, scaler, metadata


if MODEL_PATH is None:
    st.error(
        "Diabetes model was not found inside the models folder."
    )

    st.info(
        "Expected model filename: `diabetes_model.pkl`"
    )

    st.stop()


try:
    diabetes_model, diabetes_scaler, model_metadata = (
        load_diabetes_artifacts(
            model_path=str(MODEL_PATH),
            scaler_path=(
                str(SCALER_PATH)
                if SCALER_PATH is not None
                else None
            ),
            metadata_path=(
                str(METADATA_PATH)
                if METADATA_PATH is not None
                else None
            )
        )
    )

except Exception as error:
    st.error(
        f"Unable to load the Diabetes model: {error}"
    )

    st.stop()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_expected_feature_columns(
    model,
    scaler,
    metadata: dict
) -> list[str]:
    """
    Get feature names and order used during training.
    """

    metadata_keys = [
        "feature_columns",
        "feature_names",
        "features",
        "selected_features",
        "input_features"
    ]

    for key in metadata_keys:
        columns = metadata.get(key)

        if isinstance(columns, (list, tuple)) and columns:
            cleaned_columns = [
                str(column)
                for column in columns
                if str(column) not in {
                    "Outcome",
                    "Diagnosis",
                    "PatientID"
                }
            ]

            if cleaned_columns:
                return cleaned_columns

    if (
        scaler is not None
        and hasattr(scaler, "feature_names_in_")
    ):
        return list(scaler.feature_names_in_)

    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)

    return DEFAULT_FEATURE_COLUMNS


def prepare_prediction_data(
    patient_data: pd.DataFrame,
    model,
    scaler,
    metadata: dict
):
    """
    Arrange feature order and apply scaling when required.
    """

    expected_columns = get_expected_feature_columns(
        model=model,
        scaler=scaler,
        metadata=metadata
    )

    missing_columns = [
        column
        for column in expected_columns
        if column not in patient_data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing model features: "
            + ", ".join(missing_columns)
        )

    ordered_data = patient_data[expected_columns]

    model_is_pipeline = hasattr(
        model,
        "named_steps"
    )

    if scaler is not None and not model_is_pipeline:
        prediction_data = scaler.transform(
            ordered_data
        )

    else:
        prediction_data = ordered_data

    return prediction_data, ordered_data


def is_positive_prediction(prediction) -> bool:
    """
    Convert model output into a Diabetes-positive Boolean.
    """

    if isinstance(prediction, str):
        return prediction.strip().lower() in {
            "1",
            "yes",
            "true",
            "positive",
            "diabetes",
            "diabetic"
        }

    try:
        return int(prediction) == 1

    except (TypeError, ValueError):
        return bool(prediction)


def calculate_positive_probability(
    model,
    prediction_data,
    positive_prediction: bool
) -> float:
    """
    Return probability for the Diabetes-positive class.
    """

    if not hasattr(model, "predict_proba"):
        return 1.0 if positive_prediction else 0.0

    probabilities = model.predict_proba(
        prediction_data
    )[0]

    model_classes = list(model.classes_)

    positive_class_index = None

    possible_positive_classes = [
        1,
        "1",
        True,
        "Yes",
        "Positive"
    ]

    for positive_class in possible_positive_classes:
        if positive_class in model_classes:
            positive_class_index = model_classes.index(
                positive_class
            )
            break

    if positive_class_index is None:
        positive_class_index = len(
            probabilities
        ) - 1

    return float(
        probabilities[positive_class_index]
    )


def get_risk_level(
    probability: float
) -> tuple[str, str]:
    """
    Convert probability into a risk category.
    """

    if probability < 0.30:
        return "Low Risk", "🟢"

    if probability < 0.60:
        return "Moderate Risk", "🟡"

    return "High Risk", "🔴"


def create_risk_gauge(
    probability: float
) -> go.Figure:
    """
    Create an interactive Diabetes risk gauge.
    """

    risk_percentage = probability * 100

    if risk_percentage < 30:
        gauge_color = "#16a34a"

    elif risk_percentage < 60:
        gauge_color = "#f59e0b"

    else:
        gauge_color = "#dc2626"

    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_percentage,
            number={
                "suffix": "%",
                "valueformat": ".2f"
            },
            title={
                "text": "Estimated Diabetes Risk"
            },
            gauge={
                "axis": {
                    "range": [0, 100]
                },
                "bar": {
                    "color": gauge_color
                },
                "steps": [
                    {
                        "range": [0, 30],
                        "color": "#dcfce7"
                    },
                    {
                        "range": [30, 60],
                        "color": "#fef3c7"
                    },
                    {
                        "range": [60, 100],
                        "color": "#fee2e2"
                    }
                ],
                "threshold": {
                    "line": {
                        "color": "#111827",
                        "width": 4
                    },
                    "thickness": 0.8,
                    "value": risk_percentage
                }
            }
        )
    )

    figure.update_layout(
        height=340,
        margin={
            "l": 25,
            "r": 25,
            "t": 70,
            "b": 20
        }
    )

    return figure


def get_recommendations(
    probability: float,
    glucose: int,
    blood_pressure: int,
    bmi: float,
    insulin: int
) -> list[str]:
    """
    Generate educational Diabetes recommendations.
    """

    recommendations = []

    if probability >= 0.60:
        recommendations.append(
            "Consult a qualified healthcare professional for "
            "a formal diabetes evaluation."
        )

    elif probability >= 0.30:
        recommendations.append(
            "Consider scheduling a preventive blood-glucose test."
        )

    else:
        recommendations.append(
            "Continue routine preventive health check-ups."
        )

    if glucose >= 126:
        recommendations.append(
            "The entered glucose value is elevated. Discuss fasting "
            "blood-glucose or HbA1c testing with a doctor."
        )

    elif glucose >= 100:
        recommendations.append(
            "The glucose value is above the typical fasting range. "
            "Monitor it and seek professional advice."
        )

    if blood_pressure >= 140:
        recommendations.append(
            "The entered blood pressure is elevated. Monitor it regularly."
        )

    if bmi >= 30:
        recommendations.append(
            "The BMI is in a higher range. Discuss a safe weight-management "
            "plan with a healthcare professional."
        )

    if insulin > 250:
        recommendations.append(
            "The entered insulin value is high and should be interpreted "
            "by a qualified medical professional."
        )

    recommendations.extend(
        [
            "Follow a balanced diet with controlled refined sugar intake.",
            "Perform regular physical activity according to medical advice.",
            "Maintain a regular sleep schedule and manage stress.",
            "Do not start or stop medication without professional advice."
        ]
    )

    return recommendations


def format_percentage_metric(value) -> str:
    """
    Safely format model performance metrics.
    """

    try:
        numeric_value = float(value)

        if numeric_value <= 1:
            numeric_value *= 100

        return f"{numeric_value:.2f}%"

    except (TypeError, ValueError):
        return "N/A"


# ============================================================
# SIDEBAR
# ============================================================

model_name = (
    model_metadata.get("model_name")
    or model_metadata.get("best_model")
    or model_metadata.get("selected_model")
    or "Logistic Regression"
)

st.sidebar.title("🩸 Diabetes Prediction")

st.sidebar.success(
    f"Model: {model_name}"
    + (
        " (Scaled)"
        if diabetes_scaler is not None
        else ""
    )
)

st.sidebar.info(
    "Enter the patient's health measurements and click "
    "**Analyse Diabetes Risk**."
)

st.sidebar.warning(
    "This application is for educational purposes and does "
    "not replace professional medical diagnosis."
)


# ============================================================
# PAGE HEADER
# ============================================================

st.title("🩸 Diabetes Risk Prediction")

st.write(
    "AI-assisted risk assessment based on glucose level, BMI, "
    "blood pressure, insulin, age and other clinical indicators."
)

st.warning(
    "⚠️ This system provides an educational risk estimate only. "
    "It is not a confirmed medical diagnosis."
)

st.divider()


# ============================================================
# MODEL PERFORMANCE
# ============================================================

with st.expander("🤖 View model performance"):

    st.write(
        f"**Loaded model:** `{MODEL_PATH.name}`"
    )

    if SCALER_PATH is not None:
        st.write(
            f"**Loaded scaler:** `{SCALER_PATH.name}`"
        )

    metrics = model_metadata.get(
        "metrics",
        model_metadata
    )

    accuracy = (
        metrics.get("Accuracy")
        or metrics.get("accuracy")
    )

    precision = (
        metrics.get("Precision")
        or metrics.get("precision")
    )

    recall = (
        metrics.get("Recall")
        or metrics.get("recall")
    )

    f1_score = (
        metrics.get("F1 Score")
        or metrics.get("f1_score")
        or metrics.get("f1")
    )

    metric_1, metric_2, metric_3, metric_4 = st.columns(
        4
    )

    metric_1.metric(
        "Accuracy",
        format_percentage_metric(accuracy)
    )

    metric_2.metric(
        "Precision",
        format_percentage_metric(precision)
    )

    metric_3.metric(
        "Recall",
        format_percentage_metric(recall)
    )

    metric_4.metric(
        "F1 Score",
        format_percentage_metric(f1_score)
    )


# ============================================================
# PATIENT INPUT FORM
# ============================================================

st.subheader("📋 Patient Clinical Parameters")

with st.form("diabetes_prediction_form"):

    patient_name = st.text_input(
        "Patient Name or ID",
        placeholder="Enter patient name or reference ID"
    )

    st.markdown("### 🩺 Diabetes Clinical Measurements")

    column_1, column_2 = st.columns(2)

    with column_1:

        pregnancies = st.number_input(
            "Number of Pregnancies",
            min_value=0,
            max_value=25,
            value=1,
            step=1,
            help="For male patients, enter 0."
        )

        glucose = st.number_input(
            "Glucose Level (mg/dL)",
            min_value=0,
            max_value=300,
            value=120,
            step=1
        )

        blood_pressure = st.number_input(
            "Diastolic Blood Pressure (mm Hg)",
            min_value=0,
            max_value=200,
            value=70,
            step=1
        )

        skin_thickness = st.number_input(
            "Skin Thickness (mm)",
            min_value=0,
            max_value=100,
            value=20,
            step=1
        )

    with column_2:

        insulin = st.number_input(
            "Insulin Level (mu U/ml)",
            min_value=0,
            max_value=1000,
            value=80,
            step=1
        )

        bmi = st.number_input(
            "BMI",
            min_value=0.0,
            max_value=70.0,
            value=25.0,
            step=0.1,
            format="%.2f"
        )

        diabetes_pedigree = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0,
            max_value=3.0,
            value=0.50,
            step=0.01,
            format="%.3f",
            help=(
                "A numerical score representing family-history "
                "influence on diabetes risk."
            )
        )

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=35,
            step=1
        )

    st.divider()

    consent = st.checkbox(
        "I understand that this result is an AI-generated estimate "
        "and not a confirmed medical diagnosis."
    )

    submitted = st.form_submit_button(
        "🔍 Analyse Diabetes Risk",
        type="primary",
        width="stretch"
    )


# ============================================================
# PREDICTION
# ============================================================

if submitted:

    if not consent:
        st.warning(
            "Please confirm the educational-use statement before "
            "running the prediction."
        )

    else:
        try:
            patient_data = pd.DataFrame(
                [
                    {
                        "Pregnancies": pregnancies,
                        "Glucose": glucose,
                        "BloodPressure": blood_pressure,
                        "SkinThickness": skin_thickness,
                        "Insulin": insulin,
                        "BMI": bmi,
                        "DiabetesPedigreeFunction": diabetes_pedigree,
                        "Age": age
                    }
                ]
            )

            prediction_data, ordered_patient_data = (
                prepare_prediction_data(
                    patient_data=patient_data,
                    model=diabetes_model,
                    scaler=diabetes_scaler,
                    metadata=model_metadata
                )
            )

            raw_prediction = diabetes_model.predict(
                prediction_data
            )[0]

            positive_prediction = is_positive_prediction(
                raw_prediction
            )

            diabetes_probability = calculate_positive_probability(
                model=diabetes_model,
                prediction_data=prediction_data,
                positive_prediction=positive_prediction
            )

            diabetes_probability = min(
                max(diabetes_probability, 0.0),
                1.0
            )

            prediction_confidence = (
                diabetes_probability
                if positive_prediction
                else 1.0 - diabetes_probability
            )

            risk_level, risk_icon = get_risk_level(
                diabetes_probability
            )

            prediction_text = (
                "Higher likelihood detected"
                if positive_prediction
                else "Lower likelihood detected"
            )

            # ================================================
            # SAVE PREDICTION TO SQLITE
            # ================================================

            database_saved = False
            database_error = None

            try:
                save_prediction(
                    patient_name=(
                        patient_name.strip()
                        or "Anonymous"
                    ),
                    disease="Diabetes",
                    prediction=prediction_text,
                    probability=diabetes_probability,
                    risk_level=risk_level
                )

                database_saved = True

            except Exception as error:
                database_error = error

            # ================================================
            # RESULT SECTION
            # ================================================

            st.divider()
            st.subheader("📊 Diabetes Risk Assessment")

            if database_saved:
                st.success(
                    "✅ Prediction saved successfully in history."
                )

            elif database_error is not None:
                st.warning(
                    "Prediction completed, but it could not be saved "
                    f"in the database: {database_error}"
                )

            result_column, gauge_column = st.columns(
                [1, 1.35]
            )

            with result_column:

                st.metric(
                    "Estimated Diabetes Risk",
                    f"{diabetes_probability * 100:.2f}%"
                )

                st.metric(
                    "Risk Category",
                    f"{risk_icon} {risk_level}"
                )

                st.metric(
                    "Prediction Confidence",
                    f"{prediction_confidence * 100:.2f}%"
                )

                if positive_prediction:
                    st.error(
                        "⚠️ The model detected a higher likelihood "
                        "of diabetes."
                    )

                else:
                    st.success(
                        "✅ The model detected a lower likelihood "
                        "of diabetes."
                    )

            with gauge_column:

                st.plotly_chart(
                    create_risk_gauge(
                        diabetes_probability
                    ),
                    width="stretch"
                )

            # ================================================
            # PROBABILITY BREAKDOWN
            # ================================================

            st.subheader("📈 Probability Breakdown")

            lower_risk_probability = (
                1.0 - diabetes_probability
            )

            probability_1, probability_2 = st.columns(
                2
            )

            probability_1.metric(
                "Lower-Risk Probability",
                f"{lower_risk_probability * 100:.2f}%"
            )

            probability_2.metric(
                "Diabetes Probability",
                f"{diabetes_probability * 100:.2f}%"
            )

            st.progress(
                diabetes_probability
            )

            # ================================================
            # PATIENT SUMMARY
            # ================================================

            st.divider()
            st.subheader("👤 Patient Health Summary")

            summary_1, summary_2, summary_3, summary_4 = (
                st.columns(4)
            )

            summary_1.metric(
                "Glucose",
                f"{glucose} mg/dL"
            )

            summary_2.metric(
                "BMI",
                f"{bmi:.2f}"
            )

            summary_3.metric(
                "Blood Pressure",
                f"{blood_pressure} mm Hg"
            )

            summary_4.metric(
                "Age",
                f"{age} years"
            )

            # ================================================
            # RECOMMENDATIONS
            # ================================================

            st.divider()
            st.subheader("💡 General Recommendations")

            recommendations = get_recommendations(
                probability=diabetes_probability,
                glucose=glucose,
                blood_pressure=blood_pressure,
                bmi=bmi,
                insulin=insulin
            )

            for recommendation in recommendations:
                st.write(
                    f"• {recommendation}"
                )

            # ================================================
            # ENCODED PATIENT DATA
            # ================================================

            with st.expander(
                "📝 View encoded patient data"
            ):
                st.dataframe(
                    ordered_patient_data,
                    width="stretch",
                    hide_index=True
                )

        except Exception as error:
            st.error(
                f"Prediction could not be completed: {error}"
            )

            st.info(
                "Check that the Diabetes model and scaler were trained "
                "using the same eight feature columns."
            )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "⚠️ This AI prediction system is provided only for educational "
    "and academic demonstration. It is not a substitute for "
    "professional medical advice, diagnosis or treatment."
)
