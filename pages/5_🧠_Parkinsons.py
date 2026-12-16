# ============================================================
# PARKINSON'S DISEASE PREDICTION PAGE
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
    page_title="Parkinson's Disease Prediction",
    page_icon="🧠",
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


# ============================================================
# DEFAULT MODEL FEATURES
# ============================================================

DEFAULT_FEATURE_COLUMNS = [
    "Age",
    "Gender",
    "Ethnicity",
    "EducationLevel",
    "BMI",
    "Smoking",
    "AlcoholConsumption",
    "PhysicalActivity",
    "DietQuality",
    "SleepQuality",
    "FamilyHistoryParkinsons",
    "TraumaticBrainInjury",
    "Hypertension",
    "Diabetes",
    "Depression",
    "Stroke",
    "SystolicBP",
    "DiastolicBP",
    "CholesterolTotal",
    "CholesterolLDL",
    "CholesterolHDL",
    "CholesterolTriglycerides",
    "UPDRS",
    "MoCA",
    "FunctionalAssessment",
    "Tremor",
    "Rigidity",
    "Bradykinesia",
    "PosturalInstability",
    "SpeechProblems",
    "SleepDisorders",
    "Constipation"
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
    Find a model artifact using known names or a wildcard pattern.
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
        "parkinsons_model.pkl",
        "parkinson_model.pkl",
        "parkinsons_disease_model.pkl",
        "parkinson_disease_model.pkl"
    ],
    search_pattern="*parkin*.pkl",
    excluded_words=(
        "scaler",
        "metadata",
        "encoder"
    )
)

SCALER_PATH = find_existing_file(
    candidate_names=[
        "parkinsons_scaler.pkl",
        "parkinson_scaler.pkl",
        "parkinsons_disease_scaler.pkl",
        "parkinson_disease_scaler.pkl"
    ],
    search_pattern="*parkin*scaler*.pkl"
)

METADATA_PATH = find_existing_file(
    candidate_names=[
        "parkinsons_model_metadata.pkl",
        "parkinson_model_metadata.pkl",
        "parkinsons_metadata.pkl",
        "parkinson_metadata.pkl"
    ],
    search_pattern="*parkin*metadata*.pkl"
)


# ============================================================
# LOAD MODEL ARTIFACTS
# ============================================================

@st.cache_resource
def load_parkinsons_artifacts(
    model_path: str,
    scaler_path: str | None,
    metadata_path: str | None
):
    """
    Load the model, scaler and metadata.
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
        "Parkinson's model was not found inside the models folder."
    )

    st.info(
        "Expected model filename: `parkinsons_model.pkl`"
    )

    st.stop()


try:
    parkinsons_model, parkinsons_scaler, model_metadata = (
        load_parkinsons_artifacts(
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
        f"Unable to load the Parkinson's model: {error}"
    )

    st.stop()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def yes_no_input(
    label: str,
    key: str,
    default: str = "No"
) -> int:
    """
    Display a Yes/No selectbox and return 0 or 1.
    """

    default_index = 1 if default == "Yes" else 0

    answer = st.selectbox(
        label,
        options=["No", "Yes"],
        index=default_index,
        key=key
    )

    return 1 if answer == "Yes" else 0


def get_expected_feature_columns(
    model,
    scaler,
    metadata: dict
) -> list[str]:
    """
    Get the feature order used during training.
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
                    "Diagnosis",
                    "PatientID",
                    "DoctorInCharge"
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
    Arrange feature order and apply the scaler when necessary.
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
    Convert the predicted class into True or False.
    """

    if isinstance(prediction, str):
        return prediction.strip().lower() in {
            "1",
            "yes",
            "true",
            "positive",
            "parkinsons",
            "parkinson's"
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
    Return probability for the Parkinson's-positive class.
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
    Create the Plotly risk gauge.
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
                "text": "Estimated Parkinson's Risk"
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
    tremor: int,
    rigidity: int,
    bradykinesia: int,
    postural_instability: int,
    speech_problems: int,
    sleep_disorders: int,
    constipation: int
) -> list[str]:
    """
    Generate educational health recommendations.
    """

    recommendations = []

    if probability >= 0.60:
        recommendations.append(
            "Arrange a professional neurological evaluation."
        )

    elif probability >= 0.30:
        recommendations.append(
            "Consider discussing these symptoms with a doctor."
        )

    else:
        recommendations.append(
            "Continue routine health monitoring and preventive check-ups."
        )

    neurological_symptoms = sum(
        [
            tremor,
            rigidity,
            bradykinesia,
            postural_instability,
            speech_problems
        ]
    )

    if neurological_symptoms >= 2:
        recommendations.append(
            "Multiple movement-related symptoms were reported. "
            "A neurological assessment may be appropriate."
        )

    if postural_instability == 1:
        recommendations.append(
            "Take fall-prevention precautions and discuss balance "
            "problems with a healthcare professional."
        )

    if sleep_disorders == 1:
        recommendations.append(
            "Maintain a regular sleep schedule and discuss persistent "
            "sleep problems with a doctor."
        )

    if constipation == 1:
        recommendations.append(
            "Maintain hydration and appropriate dietary fibre. "
            "Seek medical advice for persistent constipation."
        )

    recommendations.extend(
        [
            "Maintain regular physical activity according to medical advice.",
            "Follow a balanced diet and maintain adequate hydration.",
            "Record changes in movement, speech and balance.",
            "Do not start or stop medication without professional advice."
        ]
    )

    return recommendations


def format_percentage_metric(value) -> str:
    """
    Format model metric values.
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

st.sidebar.title("🧠 Parkinson's Assessment")

st.sidebar.success(
    f"Model: {model_name}"
    + (
        " (Scaled)"
        if parkinsons_scaler is not None
        else ""
    )
)

st.sidebar.info(
    "Fill out the clinical indicators and click "
    "**Analyse Parkinson's Risk**."
)

st.sidebar.warning(
    "This application is for educational purposes and does "
    "not replace professional medical diagnosis."
)


# ============================================================
# PAGE HEADER
# ============================================================

st.title("🧠 Parkinson's Disease Prediction")

st.write(
    "AI-assisted clinical risk assessment based on neurological "
    "symptoms, cognitive scores, lifestyle factors and medical history."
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

st.subheader("📋 Patient Symptoms & Clinical Evaluation")

with st.form("parkinsons_prediction_form"):

    # --------------------------------------------------------
    # PATIENT NAME
    # --------------------------------------------------------

    patient_name = st.text_input(
        "Patient Name or ID",
        placeholder="Enter patient name or reference ID"
    )

    # --------------------------------------------------------
    # DEMOGRAPHICS AND LIFESTYLE
    # --------------------------------------------------------

    st.markdown("### 👤 Demographics & Lifestyle")

    column_1, column_2, column_3 = st.columns(3)

    with column_1:

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=65,
            step=1
        )

        gender_label = st.selectbox(
            "Gender",
            options=[
                "Male",
                "Female"
            ],
            index=0
        )

        ethnicity_label = st.selectbox(
            "Ethnicity",
            options=[
                "Caucasian",
                "African American",
                "Asian",
                "Other"
            ],
            index=0
        )

        education_label = st.selectbox(
            "Education Level",
            options=[
                "No formal education",
                "High school",
                "Bachelor's degree",
                "Higher education"
            ],
            index=1
        )

    with column_2:

        bmi = st.number_input(
            "BMI",
            min_value=10.0,
            max_value=60.0,
            value=24.0,
            step=0.1,
            format="%.2f"
        )

        smoking = yes_no_input(
            "Smoking",
            key="parkinsons_smoking"
        )

        alcohol_consumption = st.number_input(
            "Alcohol Consumption (units/week)",
            min_value=0.0,
            max_value=30.0,
            value=2.0,
            step=0.1,
            format="%.2f"
        )

    with column_3:

        physical_activity = st.number_input(
            "Physical Activity (hours/week)",
            min_value=0.0,
            max_value=20.0,
            value=4.0,
            step=0.1,
            format="%.2f"
        )

        diet_quality = st.slider(
            "Diet Quality Score",
            min_value=0.0,
            max_value=10.0,
            value=6.0,
            step=0.1
        )

        sleep_quality = st.slider(
            "Sleep Quality Score",
            min_value=0.0,
            max_value=10.0,
            value=7.0,
            step=0.1
        )

    st.divider()

    # --------------------------------------------------------
    # MEDICAL HISTORY
    # --------------------------------------------------------

    st.markdown("### 🏥 Medical History")

    history_1, history_2, history_3, history_4 = st.columns(
        4
    )

    with history_1:

        family_history = yes_no_input(
            "Family History of Parkinson's",
            key="parkinsons_family_history"
        )

        traumatic_brain_injury = yes_no_input(
            "Traumatic Brain Injury",
            key="parkinsons_brain_injury"
        )

    with history_2:

        hypertension = yes_no_input(
            "Hypertension",
            key="parkinsons_hypertension"
        )

        diabetes = yes_no_input(
            "Diabetes",
            key="parkinsons_diabetes"
        )

    with history_3:

        depression = yes_no_input(
            "Depression",
            key="parkinsons_depression"
        )

        stroke = yes_no_input(
            "Previous Stroke",
            key="parkinsons_stroke"
        )

    with history_4:

        sleep_disorders = yes_no_input(
            "Sleep Disorders",
            key="parkinsons_sleep_disorders"
        )

        constipation = yes_no_input(
            "Constipation",
            key="parkinsons_constipation"
        )

    st.divider()

    # --------------------------------------------------------
    # VITALS AND LABORATORY VALUES
    # --------------------------------------------------------

    st.markdown("### 🩺 Vitals & Laboratory Measurements")

    lab_1, lab_2, lab_3 = st.columns(3)

    with lab_1:

        systolic_bp = st.number_input(
            "Systolic Blood Pressure (mm Hg)",
            min_value=70,
            max_value=250,
            value=125,
            step=1
        )

        diastolic_bp = st.number_input(
            "Diastolic Blood Pressure (mm Hg)",
            min_value=40,
            max_value=150,
            value=80,
            step=1
        )

    with lab_2:

        cholesterol_total = st.number_input(
            "Total Cholesterol (mg/dL)",
            min_value=80.0,
            max_value=500.0,
            value=200.0,
            step=1.0
        )

        cholesterol_ldl = st.number_input(
            "LDL Cholesterol (mg/dL)",
            min_value=20.0,
            max_value=350.0,
            value=120.0,
            step=1.0
        )

    with lab_3:

        cholesterol_hdl = st.number_input(
            "HDL Cholesterol (mg/dL)",
            min_value=10.0,
            max_value=150.0,
            value=50.0,
            step=1.0
        )

        cholesterol_triglycerides = st.number_input(
            "Triglycerides (mg/dL)",
            min_value=30.0,
            max_value=700.0,
            value=150.0,
            step=1.0
        )

    st.divider()

    # --------------------------------------------------------
    # NEUROLOGICAL ASSESSMENT
    # --------------------------------------------------------

    st.markdown("### 🧠 Neurological & Cognitive Assessment")

    neuro_1, neuro_2, neuro_3 = st.columns(3)

    with neuro_1:

        updrs = st.number_input(
            "UPDRS Score",
            min_value=0.0,
            max_value=200.0,
            value=40.0,
            step=0.1,
            help=(
                "Unified Parkinson's Disease Rating Scale. "
                "Higher values generally indicate greater impairment."
            )
        )

        moca = st.number_input(
            "MoCA Cognitive Score",
            min_value=0.0,
            max_value=30.0,
            value=24.0,
            step=0.1
        )

        functional_assessment = st.number_input(
            "Functional Assessment Score",
            min_value=0.0,
            max_value=10.0,
            value=6.0,
            step=0.1
        )

    with neuro_2:

        tremor = yes_no_input(
            "Tremor",
            key="parkinsons_tremor"
        )

        rigidity = yes_no_input(
            "Muscle Rigidity",
            key="parkinsons_rigidity"
        )

        bradykinesia = yes_no_input(
            "Bradykinesia",
            key="parkinsons_bradykinesia"
        )

    with neuro_3:

        postural_instability = yes_no_input(
            "Postural Instability",
            key="parkinsons_postural_instability"
        )

        speech_problems = yes_no_input(
            "Speech Problems",
            key="parkinsons_speech_problems"
        )

    st.divider()

    consent = st.checkbox(
        "I understand that this result is an AI-generated estimate "
        "and not a confirmed medical diagnosis."
    )

    submitted = st.form_submit_button(
        "🔍 Analyse Parkinson's Disease Risk",
        type="primary",
        width="stretch"
    )


# ============================================================
# CATEGORY ENCODING
# ============================================================

gender_mapping = {
    "Male": 0,
    "Female": 1
}

ethnicity_mapping = {
    "Caucasian": 0,
    "African American": 1,
    "Asian": 2,
    "Other": 3
}

education_mapping = {
    "No formal education": 0,
    "High school": 1,
    "Bachelor's degree": 2,
    "Higher education": 3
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
                        "Age": age,
                        "Gender": gender_mapping[
                            gender_label
                        ],
                        "Ethnicity": ethnicity_mapping[
                            ethnicity_label
                        ],
                        "EducationLevel": education_mapping[
                            education_label
                        ],
                        "BMI": bmi,
                        "Smoking": smoking,
                        "AlcoholConsumption": alcohol_consumption,
                        "PhysicalActivity": physical_activity,
                        "DietQuality": diet_quality,
                        "SleepQuality": sleep_quality,
                        "FamilyHistoryParkinsons": family_history,
                        "TraumaticBrainInjury": traumatic_brain_injury,
                        "Hypertension": hypertension,
                        "Diabetes": diabetes,
                        "Depression": depression,
                        "Stroke": stroke,
                        "SystolicBP": systolic_bp,
                        "DiastolicBP": diastolic_bp,
                        "CholesterolTotal": cholesterol_total,
                        "CholesterolLDL": cholesterol_ldl,
                        "CholesterolHDL": cholesterol_hdl,
                        "CholesterolTriglycerides": (
                            cholesterol_triglycerides
                        ),
                        "UPDRS": updrs,
                        "MoCA": moca,
                        "FunctionalAssessment": functional_assessment,
                        "Tremor": tremor,
                        "Rigidity": rigidity,
                        "Bradykinesia": bradykinesia,
                        "PosturalInstability": postural_instability,
                        "SpeechProblems": speech_problems,
                        "SleepDisorders": sleep_disorders,
                        "Constipation": constipation
                    }
                ]
            )

            prediction_data, ordered_patient_data = (
                prepare_prediction_data(
                    patient_data=patient_data,
                    model=parkinsons_model,
                    scaler=parkinsons_scaler,
                    metadata=model_metadata
                )
            )

            raw_prediction = parkinsons_model.predict(
                prediction_data
            )[0]

            positive_prediction = is_positive_prediction(
                raw_prediction
            )

            parkinsons_probability = (
                calculate_positive_probability(
                    model=parkinsons_model,
                    prediction_data=prediction_data,
                    positive_prediction=positive_prediction
                )
            )

            parkinsons_probability = min(
                max(parkinsons_probability, 0.0),
                1.0
            )

            prediction_confidence = (
                parkinsons_probability
                if positive_prediction
                else 1.0 - parkinsons_probability
            )

            risk_level, risk_icon = get_risk_level(
                parkinsons_probability
            )

            prediction_text = (
                "Higher likelihood detected"
                if positive_prediction
                else "Lower likelihood detected"
            )

            # ================================================
            # SAVE PREDICTION TO SQLITE DATABASE
            # ================================================

            database_saved = False
            database_error = None

            try:
                save_prediction(
                    patient_name=(
                        patient_name.strip()
                        or "Anonymous"
                    ),
                    disease="Parkinson's Disease",
                    prediction=prediction_text,
                    probability=parkinsons_probability,
                    risk_level=risk_level
                )

                database_saved = True

            except Exception as error:
                database_error = error

            # ================================================
            # RESULT SECTION
            # ================================================

            st.divider()
            st.subheader("📊 Parkinson's Risk Assessment")

            if database_saved:
                st.success(
                    "✅ Prediction saved successfully in history."
                )

            elif database_error is not None:
                st.warning(
                    "Prediction was completed, but it could not be "
                    f"saved in the database: {database_error}"
                )

            result_column, gauge_column = st.columns(
                [1, 1.35]
            )

            with result_column:

                st.metric(
                    "Estimated Parkinson's Risk",
                    f"{parkinsons_probability * 100:.2f}%"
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
                        "of Parkinson's disease."
                    )

                else:
                    st.success(
                        "✅ The model detected a lower likelihood "
                        "of Parkinson's disease."
                    )

            with gauge_column:

                st.plotly_chart(
                    create_risk_gauge(
                        parkinsons_probability
                    ),
                    width="stretch"
                )

            # ================================================
            # PROBABILITY BREAKDOWN
            # ================================================

            st.subheader("📈 Probability Breakdown")

            lower_risk_probability = (
                1.0 - parkinsons_probability
            )

            probability_1, probability_2 = st.columns(
                2
            )

            probability_1.metric(
                "Lower-Risk Probability",
                f"{lower_risk_probability * 100:.2f}%"
            )

            probability_2.metric(
                "Parkinson's Probability",
                f"{parkinsons_probability * 100:.2f}%"
            )

            st.progress(
                parkinsons_probability
            )

            # ================================================
            # CLINICAL SUMMARY
            # ================================================

            st.divider()
            st.subheader("🧠 Clinical Summary")

            summary_1, summary_2, summary_3, summary_4 = (
                st.columns(4)
            )

            summary_1.metric(
                "UPDRS",
                f"{updrs:.1f}"
            )

            summary_2.metric(
                "MoCA",
                f"{moca:.1f}/30"
            )

            summary_3.metric(
                "Functional Score",
                f"{functional_assessment:.1f}/10"
            )

            movement_symptom_count = sum(
                [
                    tremor,
                    rigidity,
                    bradykinesia,
                    postural_instability,
                    speech_problems
                ]
            )

            summary_4.metric(
                "Movement Symptoms",
                f"{movement_symptom_count}/5"
            )

            # ================================================
            # RECOMMENDATIONS
            # ================================================

            st.divider()
            st.subheader("💡 General Recommendations")

            recommendations = get_recommendations(
                probability=parkinsons_probability,
                tremor=tremor,
                rigidity=rigidity,
                bradykinesia=bradykinesia,
                postural_instability=postural_instability,
                speech_problems=speech_problems,
                sleep_disorders=sleep_disorders,
                constipation=constipation
            )

            for recommendation in recommendations:
                st.write(
                    f"• {recommendation}"
                )

            # ================================================
            # SUBMITTED DATA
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
                "Check that the Parkinson's model and scaler were "
                "trained using the same 32 feature columns."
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
