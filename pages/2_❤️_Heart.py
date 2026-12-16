# ============================================================
# HEART DISEASE PREDICTION PAGE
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
# ============================================================

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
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
        max-width: 1250px;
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


DEFAULT_FEATURE_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal"
]


# ============================================================
# FIND MODEL FILES
# ============================================================

def find_existing_file(
    candidate_names: list[str],
    search_pattern: str,
    excluded_words: tuple[str, ...] = ()
) -> Path | None:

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
                word in lowercase_name
                for word in excluded_words
            ):
                return candidate_path

    return None


MODEL_PATH = find_existing_file(
    candidate_names=[
        "heart_model.pkl",
        "heart_disease_model.pkl",
        "heart_prediction_model.pkl"
    ],
    search_pattern="*heart*.pkl",
    excluded_words=(
        "scaler",
        "metadata",
        "encoder"
    )
)

SCALER_PATH = find_existing_file(
    candidate_names=[
        "heart_scaler.pkl",
        "heart_disease_scaler.pkl",
        "heart_prediction_scaler.pkl"
    ],
    search_pattern="*heart*scaler*.pkl"
)

METADATA_PATH = find_existing_file(
    candidate_names=[
        "heart_model_metadata.pkl",
        "heart_metadata.pkl",
        "heart_disease_metadata.pkl"
    ],
    search_pattern="*heart*metadata*.pkl"
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_heart_artifacts(
    model_path: str,
    scaler_path: str | None,
    metadata_path: str | None
):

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
        "Heart disease model was not found inside the models folder."
    )

    st.info(
        "Expected model filename: `heart_model.pkl`"
    )

    st.stop()


try:

    heart_model, heart_scaler, model_metadata = (
        load_heart_artifacts(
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
        f"Unable to load the Heart Disease model: {error}"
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
                if str(column).lower() not in {
                    "target",
                    "output",
                    "diagnosis"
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

    if isinstance(prediction, str):

        return prediction.strip().lower() in {
            "1",
            "yes",
            "true",
            "positive",
            "heart disease"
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

    if not hasattr(model, "predict_proba"):

        return 1.0 if positive_prediction else 0.0

    probabilities = model.predict_proba(
        prediction_data
    )[0]

    model_classes = list(model.classes_)

    positive_class_index = None

    for positive_class in [
        1,
        "1",
        True,
        "Yes",
        "Positive"
    ]:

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

    if probability < 0.30:
        return "Low Risk", "🟢"

    if probability < 0.60:
        return "Moderate Risk", "🟡"

    return "High Risk", "🔴"


def create_risk_gauge(
    probability: float
) -> go.Figure:

    percentage = probability * 100

    if percentage < 30:
        gauge_color = "#16a34a"

    elif percentage < 60:
        gauge_color = "#f59e0b"

    else:
        gauge_color = "#dc2626"

    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=percentage,
            number={
                "suffix": "%",
                "valueformat": ".2f"
            },
            title={
                "text": "Estimated Heart Disease Risk"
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
                    "value": percentage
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
    blood_pressure: int,
    cholesterol: int,
    fasting_sugar: int,
    exercise_angina: int
) -> list[str]:

    recommendations = []

    if probability >= 0.60:

        recommendations.append(
            "Consult a qualified cardiologist for professional evaluation."
        )

    elif probability >= 0.30:

        recommendations.append(
            "Consider scheduling a preventive heart-health check-up."
        )

    else:

        recommendations.append(
            "Continue routine preventive heart-health check-ups."
        )

    if blood_pressure >= 140:

        recommendations.append(
            "The resting blood pressure is elevated. Monitor it regularly."
        )

    if cholesterol >= 240:

        recommendations.append(
            "The cholesterol value is high. Discuss lipid management "
            "with a healthcare professional."
        )

    if fasting_sugar == 1:

        recommendations.append(
            "The fasting blood sugar is above 120 mg/dL. "
            "Consider diabetes screening."
        )

    if exercise_angina == 1:

        recommendations.append(
            "Exercise-induced chest discomfort should be discussed "
            "with a medical professional."
        )

    recommendations.extend(
        [
            "Maintain a balanced diet with reduced saturated fat and salt.",
            "Perform regular physical activity according to medical advice.",
            "Avoid smoking and excessive alcohol consumption.",
            "Maintain healthy sleep and stress-management habits."
        ]
    )

    return recommendations


def format_percentage_metric(value) -> str:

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
    or "Machine Learning Model"
)

st.sidebar.title("❤️ Heart Prediction")

st.sidebar.success(
    f"Model: {model_name}"
    + (
        " (Scaled)"
        if heart_scaler is not None
        else ""
    )
)

st.sidebar.info(
    "Enter the patient's clinical information and click "
    "**Analyse Heart Disease Risk**."
)

st.sidebar.warning(
    "This application is for educational purposes and does "
    "not replace professional medical diagnosis."
)


# ============================================================
# PAGE HEADER
# ============================================================

st.title("❤️ Heart Disease Risk Assessment")

st.write(
    "AI-assisted cardiovascular risk assessment using patient "
    "clinical measurements and a trained machine-learning model."
)

st.warning(
    "⚠️ This prediction is an educational screening estimate only. "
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
# PATIENT FORM
# ============================================================

st.subheader("📋 Patient Clinical Information")

with st.form("heart_prediction_form"):

    patient_name = st.text_input(
        "Patient Name or ID",
        placeholder="Enter patient name or reference ID"
    )

    column_1, column_2, column_3 = st.columns(3)

    with column_1:

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=50,
            step=1
        )

        sex_label = st.selectbox(
            "Sex",
            options=[
                "Female",
                "Male"
            ],
            index=0
        )

        chest_pain_label = st.selectbox(
            "Chest Pain Type",
            options=[
                "Typical Angina",
                "Atypical Angina",
                "Non-Anginal Pain",
                "Asymptomatic"
            ],
            index=0
        )

        resting_blood_pressure = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            min_value=70,
            max_value=250,
            value=120,
            step=1
        )

        cholesterol = st.number_input(
            "Serum Cholesterol (mg/dL)",
            min_value=100,
            max_value=700,
            value=220,
            step=1
        )

    with column_2:

        fasting_sugar_label = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL",
            options=[
                "No",
                "Yes"
            ],
            index=0
        )

        resting_ecg_label = st.selectbox(
            "Resting ECG Result",
            options=[
                "Normal",
                "ST-T Wave Abnormality",
                "Left Ventricular Hypertrophy"
            ],
            index=0
        )

        maximum_heart_rate = st.number_input(
            "Maximum Heart Rate Achieved",
            min_value=60,
            max_value=220,
            value=150,
            step=1
        )

        angina_label = st.selectbox(
            "Exercise-Induced Angina",
            options=[
                "No",
                "Yes"
            ],
            index=0
        )

        oldpeak = st.number_input(
            "ST Depression — Oldpeak",
            min_value=0.0,
            max_value=10.0,
            value=1.0,
            step=0.1,
            format="%.2f"
        )

    with column_3:

        slope_label = st.selectbox(
            "Slope of Peak Exercise ST Segment",
            options=[
                "Upsloping",
                "Flat",
                "Downsloping"
            ],
            index=0
        )

        major_vessels = st.selectbox(
            "Number of Major Vessels",
            options=[
                0,
                1,
                2,
                3
            ],
            index=0
        )

        thalassemia_label = st.selectbox(
            "Thalassemia",
            options=[
                "Normal",
                "Fixed Defect",
                "Reversible Defect"
            ],
            index=0
        )

    st.divider()

    consent = st.checkbox(
        "I understand that this result is an AI-generated estimate "
        "and not a confirmed medical diagnosis."
    )

    submitted = st.form_submit_button(
        "🔍 Analyse Heart Disease Risk",
        type="primary",
        width="stretch"
    )


# ============================================================
# ENCODING
# ============================================================

sex_mapping = {
    "Female": 0,
    "Male": 1
}

chest_pain_mapping = {
    "Typical Angina": 1,
    "Atypical Angina": 2,
    "Non-Anginal Pain": 3,
    "Asymptomatic": 4
}

fasting_sugar_mapping = {
    "No": 0,
    "Yes": 1
}

resting_ecg_mapping = {
    "Normal": 0,
    "ST-T Wave Abnormality": 1,
    "Left Ventricular Hypertrophy": 2
}

angina_mapping = {
    "No": 0,
    "Yes": 1
}

slope_mapping = {
    "Upsloping": 1,
    "Flat": 2,
    "Downsloping": 3
}

thalassemia_mapping = {
    "Normal": 3,
    "Fixed Defect": 6,
    "Reversible Defect": 7
}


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
                        "age": age,
                        "sex": sex_mapping[sex_label],
                        "cp": chest_pain_mapping[
                            chest_pain_label
                        ],
                        "trestbps": resting_blood_pressure,
                        "chol": cholesterol,
                        "fbs": fasting_sugar_mapping[
                            fasting_sugar_label
                        ],
                        "restecg": resting_ecg_mapping[
                            resting_ecg_label
                        ],
                        "thalach": maximum_heart_rate,
                        "exang": angina_mapping[
                            angina_label
                        ],
                        "oldpeak": oldpeak,
                        "slope": slope_mapping[
                            slope_label
                        ],
                        "ca": major_vessels,
                        "thal": thalassemia_mapping[
                            thalassemia_label
                        ]
                    }
                ]
            )

            prediction_data, ordered_patient_data = (
                prepare_prediction_data(
                    patient_data=patient_data,
                    model=heart_model,
                    scaler=heart_scaler,
                    metadata=model_metadata
                )
            )

            raw_prediction = heart_model.predict(
                prediction_data
            )[0]

            positive_prediction = is_positive_prediction(
                raw_prediction
            )

            heart_probability = calculate_positive_probability(
                model=heart_model,
                prediction_data=prediction_data,
                positive_prediction=positive_prediction
            )

            heart_probability = min(
                max(heart_probability, 0.0),
                1.0
            )

            prediction_confidence = (
                heart_probability
                if positive_prediction
                else 1.0 - heart_probability
            )

            risk_level, risk_icon = get_risk_level(
                heart_probability
            )

            prediction_text = (
                "Higher likelihood detected"
                if positive_prediction
                else "Lower likelihood detected"
            )

            # ================================================
            # SAVE TO SQLITE
            # ================================================

            database_saved = False
            database_error = None

            try:

                save_prediction(
                    patient_name=(
                        patient_name.strip()
                        or "Anonymous"
                    ),
                    disease="Heart Disease",
                    prediction=prediction_text,
                    probability=heart_probability,
                    risk_level=risk_level
                )

                database_saved = True

            except Exception as error:

                database_error = error

            # ================================================
            # RESULTS
            # ================================================

            st.divider()
            st.subheader("📊 Heart Disease Risk Assessment")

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
                    "Estimated Heart Disease Risk",
                    f"{heart_probability * 100:.2f}%"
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
                        "of heart disease."
                    )

                else:

                    st.success(
                        "✅ The model detected a lower likelihood "
                        "of heart disease."
                    )

            with gauge_column:

                st.plotly_chart(
                    create_risk_gauge(
                        heart_probability
                    ),
                    width="stretch"
                )

            # ================================================
            # PROBABILITY BREAKDOWN
            # ================================================

            st.subheader("📈 Probability Breakdown")

            lower_risk_probability = (
                1.0 - heart_probability
            )

            probability_1, probability_2 = st.columns(
                2
            )

            probability_1.metric(
                "Lower-Risk Probability",
                f"{lower_risk_probability * 100:.2f}%"
            )

            probability_2.metric(
                "Heart-Disease Probability",
                f"{heart_probability * 100:.2f}%"
            )

            st.progress(
                heart_probability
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
                "Age",
                f"{age} years"
            )

            summary_2.metric(
                "Blood Pressure",
                f"{resting_blood_pressure} mm Hg"
            )

            summary_3.metric(
                "Cholesterol",
                f"{cholesterol} mg/dL"
            )

            summary_4.metric(
                "Maximum Heart Rate",
                f"{maximum_heart_rate} bpm"
            )

            # ================================================
            # RECOMMENDATIONS
            # ================================================

            st.divider()
            st.subheader("💡 General Recommendations")

            recommendations = get_recommendations(
                probability=heart_probability,
                blood_pressure=resting_blood_pressure,
                cholesterol=cholesterol,
                fasting_sugar=fasting_sugar_mapping[
                    fasting_sugar_label
                ],
                exercise_angina=angina_mapping[
                    angina_label
                ]
            )

            for recommendation in recommendations:

                st.write(
                    f"• {recommendation}"
                )

            # ================================================
            # ENCODED DATA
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
                "Check that the Heart model and scaler were trained "
                "using the same 13 feature columns."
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
