import os
import glob
import joblib
import pandas as pd
import streamlit as st
from utils.styles import apply_global_styles
from utils.database import save_prediction


# =========================================================
# Page Configuration
# =========================================================

st.set_page_config(
    page_title="Kidney Disease Prediction",
    page_icon="🩺",
    layout="wide"
)
apply_global_styles()

# =========================================================
# Custom CSS
# =========================================================

st.markdown(
    """
    <style>
        .main .block-container {
            max-width: 1250px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        .hero-card {
            padding: 28px 30px;
            border-radius: 18px;
            border: 1px solid rgba(120, 120, 120, 0.25);
            background: linear-gradient(
                135deg,
                rgba(24, 98, 89, 0.18),
                rgba(20, 30, 42, 0.40)
            );
            margin-bottom: 22px;
        }

        .hero-title {
            font-size: 2rem;
            font-weight: 750;
            margin-bottom: 6px;
        }

        .hero-text {
            font-size: 1rem;
            opacity: 0.82;
            margin-bottom: 0;
        }

        .section-card {
            padding: 20px 22px;
            border-radius: 16px;
            border: 1px solid rgba(120, 120, 120, 0.22);
            margin-bottom: 18px;
        }

        .result-positive {
            padding: 22px;
            border-radius: 16px;
            border-left: 6px solid #ef5350;
            background: rgba(239, 83, 80, 0.10);
        }

        .result-negative {
            padding: 22px;
            border-radius: 16px;
            border-left: 6px solid #26a69a;
            background: rgba(38, 166, 154, 0.10);
        }

        div[data-testid="stMetric"] {
            border: 1px solid rgba(120, 120, 120, 0.20);
            padding: 14px;
            border-radius: 14px;
        }

        div.stButton > button,
        div[data-testid="stFormSubmitButton"] > button {
            min-height: 48px;
            border-radius: 12px;
            font-weight: 700;
        }
    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# Paths
# =========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "kidney_model.pkl"
)

METADATA_PATH = os.path.join(
    BASE_DIR,
    "models",
    "kidney_model_metadata.pkl"
)

DATASETS_DIR = os.path.join(
    BASE_DIR,
    "datasets"
)


# =========================================================
# Load Saved Model
# =========================================================

@st.cache_resource
def load_saved_files():
    model = joblib.load(MODEL_PATH)
    metadata = joblib.load(METADATA_PATH)

    return model, metadata


@st.cache_data
def find_kidney_dataset(required_columns):
    csv_files = glob.glob(
        os.path.join(DATASETS_DIR, "*.csv")
    )

    for file_path in csv_files:
        try:
            dataset = pd.read_csv(file_path)

            if set(required_columns).issubset(dataset.columns):
                return dataset

        except Exception:
            continue

    return None


# =========================================================
# Validation
# =========================================================

if not os.path.exists(MODEL_PATH):
    st.error("Kidney model file not found: models/kidney_model.pkl")
    st.stop()

if not os.path.exists(METADATA_PATH):
    st.error(
        "Kidney metadata file not found: "
        "models/kidney_model_metadata.pkl"
    )
    st.stop()


try:
    kidney_model, metadata = load_saved_files()

except Exception as error:
    st.error(f"Unable to load the Kidney model: {error}")
    st.stop()


feature_columns = metadata["feature_columns"]
numerical_columns = metadata["numerical_columns"]
categorical_columns = metadata["categorical_columns"]

kidney_dataset = find_kidney_dataset(feature_columns)

if kidney_dataset is None:
    st.error(
        "The Kidney dataset could not be matched with the trained model."
    )
    st.stop()


# =========================================================
# Helper Functions
# =========================================================

def readable_label(column_name):
    custom_labels = {
        "Age": "Age",
        "Gender": "Gender",
        "BMI": "Body Mass Index (BMI)",
        "SystolicBP": "Systolic Blood Pressure",
        "DiastolicBP": "Diastolic Blood Pressure",
        "FastingBloodSugar": "Fasting Blood Sugar",
        "HbA1c": "HbA1c Level",
        "SerumCreatinine": "Serum Creatinine",
        "BUNLevels": "Blood Urea Nitrogen (BUN)",
        "GFR": "Glomerular Filtration Rate (GFR)",
        "ProteinInUrine": "Protein in Urine",
        "FamilyHistoryKidneyDisease": "Family History of Kidney Disease",
        "FamilyHistoryHypertension": "Family History of Hypertension",
        "FamilyHistoryDiabetes": "Family History of Diabetes",
        "Hypertension": "Hypertension",
        "Diabetes": "Diabetes",
        "Smoking": "Smoking Status",
        "PhysicalActivity": "Physical Activity",
        "AlcoholConsumption": "Alcohol Consumption",
        "DietQuality": "Diet Quality",
        "CholesterolTotal": "Total Cholesterol",
        "CholesterolLDL": "LDL Cholesterol",
        "CholesterolHDL": "HDL Cholesterol",
        "Triglycerides": "Triglycerides"
    }

    if column_name in custom_labels:
        return custom_labels[column_name]

    return (
        column_name
        .replace("_", " ")
        .replace("-", " ")
        .title()
    )


def numerical_default(column_name):
    values = pd.to_numeric(
        kidney_dataset[column_name],
        errors="coerce"
    )

    median_value = values.median()

    if pd.isna(median_value):
        return 0.0

    return float(median_value)


def categorical_default(column_name):
    values = kidney_dataset[column_name].dropna()

    if values.empty:
        return "Unknown"

    mode_values = values.mode()

    if not mode_values.empty:
        return mode_values.iloc[0]

    return values.iloc[0]


def build_default_input():
    default_values = {}

    for feature in feature_columns:

        if feature in numerical_columns:
            default_values[feature] = numerical_default(feature)

        elif feature in categorical_columns:
            default_values[feature] = categorical_default(feature)

        else:
            default_values[feature] = ""

    return default_values


def create_numerical_input(feature, key):
    values = pd.to_numeric(
        kidney_dataset[feature],
        errors="coerce"
    ).dropna()

    default_value = numerical_default(feature)

    is_integer = pd.api.types.is_integer_dtype(
        kidney_dataset[feature].dtype
    )

    if values.empty:
        minimum_value = 0
        maximum_value = max(default_value + 1, 1)

    else:
        minimum_value = values.min()
        maximum_value = values.max()

        if minimum_value == maximum_value:
            maximum_value = minimum_value + 1

    label = readable_label(feature)

    if is_integer:
        return st.number_input(
            label,
            min_value=int(minimum_value),
            max_value=int(maximum_value),
            value=int(default_value),
            step=1,
            key=key
        )

    return st.number_input(
        label,
        min_value=float(minimum_value),
        max_value=float(maximum_value),
        value=float(default_value),
        step=0.01,
        format="%.2f",
        key=key
    )


def create_categorical_input(feature, key):
    original_values = (
        kidney_dataset[feature]
        .dropna()
        .unique()
        .tolist()
    )

    if not original_values:
        original_values = ["Unknown"]

    default_value = categorical_default(feature)

    try:
        default_index = original_values.index(default_value)
    except ValueError:
        default_index = 0

    return st.selectbox(
        readable_label(feature),
        options=original_values,
        index=default_index,
        key=key
    )


def display_feature_input(feature, key):
    if feature in numerical_columns:
        return create_numerical_input(feature, key)

    if feature in categorical_columns:
        return create_categorical_input(feature, key)

    return st.text_input(
        readable_label(feature),
        key=key
    )


# =========================================================
# Header
# =========================================================

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">
            🩺 Kidney Disease Risk Assessment
        </div>

        <p class="hero-text">
            Enter the patient's key clinical measurements to estimate
            the likelihood of chronic kidney disease using the trained
            machine-learning model.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


st.warning(
    "This prediction is intended for educational and screening "
    "purposes only. It is not a confirmed medical diagnosis."
)


# =========================================================
# Model Summary
# =========================================================

model_name = metadata.get(
    "model_name",
    "Machine Learning Model"
)

metrics = metadata.get("metrics", {})

with st.expander("🤖 View model performance"):
    st.write(f"**Selected model:** {model_name}")

    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

    metric_col1.metric(
        "Accuracy",
        f"{float(metrics.get('Accuracy', 0)) * 100:.2f}%"
    )

    metric_col2.metric(
        "Precision",
        f"{float(metrics.get('Precision', 0)) * 100:.2f}%"
    )

    metric_col3.metric(
        "Recall",
        f"{float(metrics.get('Recall', 0)) * 100:.2f}%"
    )

    metric_col4.metric(
        "F1 Score",
        f"{float(metrics.get('F1 Score', 0)) * 100:.2f}%"
    )


# =========================================================
# Select Important Visible Fields
# =========================================================

preferred_clinical_fields = [
    "Age",
    "Gender",
    "BMI",
    "SystolicBP",
    "DiastolicBP",
    "FastingBloodSugar",
    "HbA1c",
    "SerumCreatinine",
    "BUNLevels",
    "GFR",
    "ProteinInUrine"
]

preferred_history_fields = [
    "FamilyHistoryKidneyDisease",
    "FamilyHistoryHypertension",
    "FamilyHistoryDiabetes",
    "Hypertension",
    "Diabetes",
    "Smoking",
    "PhysicalActivity",
    "AlcoholConsumption",
    "DietQuality"
]

clinical_fields = [
    feature for feature in preferred_clinical_fields
    if feature in feature_columns
]

history_fields = [
    feature for feature in preferred_history_fields
    if feature in feature_columns
]

selected_visible_fields = clinical_fields + history_fields

# Fallback when dataset uses different column names
if len(selected_visible_fields) < 6:
    selected_visible_fields = feature_columns[:15]
    clinical_fields = selected_visible_fields[:9]
    history_fields = selected_visible_fields[9:]


# =========================================================
# Patient Form
# =========================================================

st.subheader("📋 Patient Information")

user_input = build_default_input()

with st.form("kidney_prediction_form"):

    patient_name = st.text_input(
        "Patient Name or ID",
        placeholder="Enter patient name or reference ID"
    )

    clinical_tab, history_tab = st.tabs(
        [
            "🧪 Clinical Measurements",
            "🧬 Medical & Lifestyle History"
        ]
    )

    with clinical_tab:
        st.caption(
            "Provide the patient's main examination and laboratory values."
        )

        clinical_columns = st.columns(3)

        for index, feature in enumerate(clinical_fields):
            with clinical_columns[index % 3]:
                user_input[feature] = display_feature_input(
                    feature,
                    key=f"kidney_clinical_{feature}"
                )

    with history_tab:
        st.caption(
            "Provide known medical history and lifestyle information."
        )

        history_columns = st.columns(3)

        for index, feature in enumerate(history_fields):
            with history_columns[index % 3]:
                user_input[feature] = display_feature_input(
                    feature,
                    key=f"kidney_history_{feature}"
                )

    st.markdown("---")

    consent = st.checkbox(
        "I understand that this result is an AI-based estimate "
        "and not a medical diagnosis."
    )

    predict_button = st.form_submit_button(
        "🔍 Analyse Kidney Disease Risk",
        width="stretch",
        disabled=not consent
    )


# =========================================================
# Prediction
# =========================================================

if predict_button:

    try:
        input_dataframe = pd.DataFrame(
            [user_input],
            columns=feature_columns
        )

        prediction = kidney_model.predict(input_dataframe)[0]

        try:
            positive_prediction = int(prediction) == 1
        except (TypeError, ValueError):
            positive_prediction = str(prediction).strip().lower() in {
                "1",
                "yes",
                "true",
                "positive",
                "kidney disease",
                "chronic kidney disease"
            }

        disease_probability = None

        if hasattr(kidney_model, "predict_proba"):
            probabilities = kidney_model.predict_proba(
                input_dataframe
            )[0]

            classes = list(kidney_model.classes_)
            positive_class_index = None

            for positive_class in [1, "1", True, "Yes", "Positive"]:
                if positive_class in classes:
                    positive_class_index = classes.index(
                        positive_class
                    )
                    break

            if positive_class_index is None:
                positive_class_index = len(probabilities) - 1

            disease_probability = float(
                probabilities[positive_class_index]
            )

        if disease_probability is None:
            disease_probability = 1.0 if positive_prediction else 0.0

        disease_probability = min(
            max(float(disease_probability), 0.0),
            1.0
        )

        percentage = disease_probability * 100

        if percentage < 35:
            risk_level = "Low Risk"
        elif percentage < 70:
            risk_level = "Moderate Risk"
        else:
            risk_level = "High Risk"

        prediction_text = (
            "Higher likelihood detected"
            if positive_prediction
            else "Lower likelihood detected"
        )

        # =====================================================
        # Save Prediction to SQLite
        # =====================================================

        database_saved = False
        database_error = None

        try:
            save_prediction(
                patient_name=patient_name.strip() or "Anonymous",
                disease="Kidney Disease",
                prediction=prediction_text,
                probability=disease_probability,
                risk_level=risk_level
            )

            database_saved = True

        except Exception as error:
            database_error = error

        # =====================================================
        # Result Display
        # =====================================================

        st.divider()
        st.subheader("📊 Risk Assessment Result")

        if database_saved:
            st.success(
                "✅ Prediction saved successfully in history."
            )

        elif database_error is not None:
            st.warning(
                "Prediction was completed, but it could not be saved "
                f"in the database: {database_error}"
            )

        st.progress(
            min(max(disease_probability, 0.0), 1.0)
        )

        result_col1, result_col2 = st.columns([1, 2])

        with result_col1:
            st.metric(
                "Estimated Risk",
                f"{percentage:.2f}%"
            )

        with result_col2:
            st.metric(
                "Risk Category",
                risk_level
            )

        if positive_prediction:
            st.html(
                """
                <div class="result-positive">
                    <h3>⚠️ Higher likelihood detected</h3>
                    <p>
                        The model identified a higher likelihood of
                        kidney disease based on the submitted values.
                    </p>
                </div>
                """
            )

            st.info(
                "Recommended next step: consult a qualified healthcare "
                "professional and consider kidney-function tests such as "
                "serum creatinine, eGFR and urine protein testing."
            )

        else:
            st.html(
                """
                <div class="result-negative">
                    <h3>✅ Lower likelihood detected</h3>
                    <p>
                        The submitted values indicate a lower likelihood
                        of kidney disease according to the model.
                    </p>
                </div>
                """
            )

            st.info(
                "Continue routine health screening, adequate hydration "
                "and regular monitoring of blood pressure and blood sugar."
            )

        with st.expander("🔎 View submitted information"):
            visible_data = {
                readable_label(feature): user_input[feature]
                for feature in selected_visible_fields
            }

            submitted_information = pd.DataFrame(
                visible_data.items(),
                columns=["Health Parameter", "Submitted Value"]
            )

            submitted_information.insert(
                0,
                "Patient Name / ID",
                patient_name.strip() or "Anonymous"
            )

            st.dataframe(
                submitted_information,
                width="stretch",
                hide_index=True
            )

    except Exception as error:
        st.error(
            f"Prediction could not be completed: {error}"
        )
