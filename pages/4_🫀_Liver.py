import os
import joblib
import pandas as pd
import streamlit as st
from utils.styles import apply_global_styles
from utils.database import save_prediction
from utils.prediction_results import render_prediction_result


# =========================================================
# Page Configuration
# =========================================================

st.set_page_config(
    page_title="Liver Disease Prediction",
    page_icon="🫀",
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
    "liver_model.pkl"
)

METADATA_PATH = os.path.join(
    BASE_DIR,
    "models",
    "liver_model_metadata.pkl"
)

DATASETS_DIR = os.path.join(
    BASE_DIR,
    "datasets"
)


# =========================================================
# Load Saved Model
# =========================================================

@st.cache_resource
def load_liver_artifacts():
    model = joblib.load(MODEL_PATH)
    metadata = joblib.load(METADATA_PATH)

    return model, metadata


@st.cache_data
def load_liver_dataset():
    dataset = pd.read_csv(
        os.path.join(DATASETS_DIR, "Indian Liver Patient Dataset.csv")
    )
    # Match training: the source CSV headers mislabel several laboratory columns.
    dataset.columns = [
        "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin",
        "Alkaline_Phosphotase", "Alamine_Aminotransferase",
        "Aspartate_Aminotransferase", "Total_Proteins", "Albumin",
        "Albumin_and_Globulin_Ratio", "Diagnosis"
    ]
    return dataset


# =========================================================
# Validation
# =========================================================

if not os.path.exists(MODEL_PATH):
    st.error("Liver model file not found: models/liver_model.pkl")
    st.stop()

if not os.path.exists(METADATA_PATH):
    st.error(
        "Liver metadata file not found: "
        "models/liver_model_metadata.pkl"
    )
    st.stop()


try:
    liver_model, metadata = load_liver_artifacts()
    liver_dataset = load_liver_dataset()

except Exception as error:
    st.error(f"Unable to load the Liver model or dataset: {error}")
    st.stop()


feature_columns = metadata["feature_columns"]
numerical_columns = metadata["numerical_columns"]
categorical_columns = metadata["categorical_columns"]

if not set(feature_columns).issubset(liver_dataset.columns):
    st.error(
        "The Liver dataset could not be matched with the trained model."
    )
    st.stop()


# =========================================================
# Helper Functions
# =========================================================

def readable_label(column_name):
    custom_labels = {
        "Age": "Age",
        "Gender": "Gender",
        "Total_Bilirubin": "Total Bilirubin (mg/dL)",
        "Direct_Bilirubin": "Direct Bilirubin (mg/dL)",
        "Alkaline_Phosphotase": "Alkaline Phosphatase (U/L)",
        "Alamine_Aminotransferase": "ALT (U/L)",
        "Aspartate_Aminotransferase": "AST (U/L)",
        "Total_Proteins": "Total Proteins (g/dL)",
        "Albumin": "Albumin (g/dL)",
        "Albumin_and_Globulin_Ratio": "Albumin / Globulin Ratio"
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
        liver_dataset[column_name],
        errors="coerce"
    )

    median_value = values.median()

    if pd.isna(median_value):
        return 0.0

    return float(median_value)


def categorical_default(column_name):
    values = liver_dataset[column_name].dropna()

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
        liver_dataset[feature],
        errors="coerce"
    ).dropna()

    default_value = numerical_default(feature)

    is_integer = pd.api.types.is_integer_dtype(
        liver_dataset[feature].dtype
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
        liver_dataset[feature]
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

st.html(
    """
    <div class="hero-card">
        <div class="hero-title">
            🫀 Liver Disease Risk Assessment
        </div>

        <p class="hero-text">
            Enter the patient's key clinical measurements to estimate
            the likelihood of liver disease using the trained
            machine-learning model.
        </p>
    </div>
    """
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

clinical_fields = [
    feature for feature in feature_columns
    if feature not in {"Age", "Gender"}
]

history_fields = ["Age", "Gender"]

selected_visible_fields = clinical_fields + history_fields


# =========================================================
# Patient Form
# =========================================================

st.subheader("📋 Patient Information")

user_input = build_default_input()

with st.form("liver_prediction_form"):

    patient_name = st.text_input(
        "Patient Name or ID",
        placeholder="Enter patient name or reference ID"
    )

    clinical_tab, history_tab = st.tabs(
        [
            "🧪 Clinical Measurements",
            "👤 Patient Details"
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
                    key=f"liver_clinical_{feature}"
                )

    with history_tab:
        st.caption(
            "Provide the patient's age and gender."
        )

        history_columns = st.columns(3)

        for index, feature in enumerate(history_fields):
            with history_columns[index % 3]:
                user_input[feature] = display_feature_input(
                    feature,
                    key=f"liver_history_{feature}"
                )

    st.markdown("---")

    consent = st.checkbox(
        "I understand that this result is an AI-based estimate "
        "and not a medical diagnosis."
    )

    predict_button = st.form_submit_button(
        "🔍 Analyse Liver Disease Risk",
        type="primary",
        width="stretch"
    )


# =========================================================
# Prediction
# =========================================================

if predict_button:

    if not consent:
        st.warning("Please confirm the educational-use statement before running the prediction.")
        st.stop()

    try:
        input_dataframe = pd.DataFrame(
            [user_input],
            columns=feature_columns
        )

        prediction = liver_model.predict(input_dataframe)[0]

        disease_probability = None

        if hasattr(liver_model, "predict_proba"):
            probabilities = liver_model.predict_proba(
                input_dataframe
            )[0]

            classes = list(liver_model.classes_)

            if 1 in classes:
                positive_class_index = classes.index(1)
                disease_probability = float(
                    probabilities[positive_class_index]
                )

        if disease_probability is None:
            raise ValueError("Liver model must provide probability for disease class 1.")

        risk_level = (
            "Low Risk" if disease_probability < 0.35
            else "Moderate Risk" if disease_probability < 0.70
            else "High Risk"
        )
        prediction_text = (
            "Higher likelihood detected" if int(prediction) == 1
            else "Lower likelihood detected"
        )
        try:
            save_prediction(
                patient_name=patient_name,
                disease="Liver Disease",
                prediction=prediction_text,
                probability=disease_probability,
                risk_level=risk_level
            )
            st.success("Prediction saved successfully in history.")
        except Exception as error:
            st.warning(
                "Prediction completed, but it could not be saved "
                f"in the database: {error}"
            )

        st.divider()
        st.subheader("📊 Liver Disease Risk Assessment")

        render_prediction_result(
            disease="Liver Disease",
            probability=disease_probability,
            positive_prediction=int(prediction) == 1,
            risk_level=risk_level,
            patient_summary=[
                ("Age", f"{user_input['Age']:.0f} years"),
                ("Total Bilirubin", f"{user_input['Total_Bilirubin']:.2f} mg/dL"),
                ("ALT", f"{user_input['Alamine_Aminotransferase']:.0f} U/L"),
                ("Albumin", f"{user_input['Albumin']:.2f} g/dL"),
            ]
        )

        st.divider()
        st.subheader("💡 General Recommendations")
        if int(prediction) == 1:

            st.info(
                "Recommended next step: consult a qualified healthcare "
                "professional for evaluation of liver-function tests."
            )

        else:
            st.info(
                "Continue routine health screening and discuss persistent "
                "symptoms or abnormal liver tests with a healthcare professional."
            )

        with st.expander("🔎 View submitted information"):
            visible_data = {
                readable_label(feature): user_input[feature]
                for feature in selected_visible_fields
            }

            st.dataframe(
                pd.DataFrame(
                    visible_data.items(),
                    columns=["Health Parameter", "Submitted Value"]
                ).astype({"Submitted Value": str}),
                width="stretch",
                hide_index=True
            )

    except Exception as error:
        st.error(f"Prediction could not be completed: {error}")
