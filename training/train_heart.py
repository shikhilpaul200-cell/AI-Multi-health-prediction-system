# ============================================================
# HEART DISEASE MODEL TRAINING PIPELINE
# AI Multi-Disease Prediction & Health Risk Analysis Platform
# ============================================================

from pathlib import Path
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "processed_cleveland_Heart Disease.csv"
)

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports" / "heart"

MODEL_PATH = MODELS_DIR / "heart_model.pkl"
PREPROCESSOR_PATH = MODELS_DIR / "heart_preprocessor.pkl"
SCALER_PATH = MODELS_DIR / "heart_scaler.pkl"
MODEL_RESULTS_PATH = REPORTS_DIR / "heart_model_comparison.csv"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

def load_dataset() -> pd.DataFrame:
    """
    Load the Cleveland Heart Disease dataset.
    """

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Heart disease dataset was not found:\n{DATASET_PATH}"
        )

    dataframe = pd.read_csv(DATASET_PATH)

    print("\n" + "=" * 60)
    print("HEART DISEASE DATASET LOADED")
    print("=" * 60)

    print(f"Dataset path: {DATASET_PATH}")
    print(f"Rows: {dataframe.shape[0]}")
    print(f"Columns: {dataframe.shape[1]}")

    return dataframe


# ============================================================
# 3. DATASET INFORMATION
# ============================================================

def inspect_dataset(dataframe: pd.DataFrame) -> None:
    """
    Display basic information about the dataset.
    """

    print("\n" + "=" * 60)
    print("DATASET INFORMATION")
    print("=" * 60)

    print("\nColumn names:")
    print(dataframe.columns.tolist())

    print("\nFirst five rows:")
    print(dataframe.head())

    print("\nData types:")
    print(dataframe.dtypes)

    print("\nDataset information:")
    dataframe.info()

    print("\nDuplicate rows:")
    print(dataframe.duplicated().sum())

    print("\nNormal missing values:")
    print(dataframe.isnull().sum())

    print("\nHidden '?' values:")
    print((dataframe.astype(str) == "?").sum())


# ============================================================
# 4. EXPLORATORY DATA ANALYSIS
# ============================================================

def perform_eda(dataframe: pd.DataFrame) -> None:
    """
    Perform basic exploratory data analysis and save charts.
    """

    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    eda_dataframe = dataframe.copy()

    # Replace hidden missing-value symbol for EDA.
    eda_dataframe.replace("?", np.nan, inplace=True)

    # Convert all columns to numeric where possible.
    for column in eda_dataframe.columns:
        eda_dataframe[column] = pd.to_numeric(
            eda_dataframe[column],
            errors="coerce",
        )

    print("\nMissing values after replacing '?':")
    print(eda_dataframe.isnull().sum())

    print("\nTarget distribution before binary conversion:")
    print(eda_dataframe["num"].value_counts().sort_index())

    binary_target = (eda_dataframe["num"] > 0).astype(int)

    print("\nBinary target distribution:")
    print(binary_target.value_counts().sort_index())

    # Save descriptive statistics.
    statistics = eda_dataframe.describe().transpose()
    statistics.to_csv(REPORTS_DIR / "heart_descriptive_statistics.csv")

    # Target distribution chart.
    plt.figure(figsize=(7, 5))
    binary_target.value_counts().sort_index().plot(kind="bar")
    plt.title("Heart Disease Target Distribution")
    plt.xlabel("Class: 0 = No Disease, 1 = Disease")
    plt.ylabel("Number of Patients")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(
        REPORTS_DIR / "heart_target_distribution.png",
        dpi=300,
    )
    plt.close()

    # Correlation matrix.
    correlation_dataframe = eda_dataframe.copy()
    correlation_dataframe["num"] = binary_target

    plt.figure(figsize=(13, 10))
    correlation_matrix = correlation_dataframe.corr()

    plt.imshow(
        correlation_matrix,
        aspect="auto",
        interpolation="nearest",
    )
    plt.colorbar()

    plt.xticks(
        range(len(correlation_matrix.columns)),
        correlation_matrix.columns,
        rotation=90,
    )
    plt.yticks(
        range(len(correlation_matrix.columns)),
        correlation_matrix.columns,
    )

    plt.title("Heart Disease Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(
        REPORTS_DIR / "heart_correlation_matrix.png",
        dpi=300,
    )
    plt.close()

    print(f"\nEDA reports saved in: {REPORTS_DIR}")


# ============================================================
# 5. DATA CLEANING
# ============================================================

def clean_dataset(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Replace hidden missing values, convert columns to numeric,
    remove duplicates, and convert the target to binary.
    """

    cleaned_dataframe = dataframe.copy()

    print("\n" + "=" * 60)
    print("DATA CLEANING")
    print("=" * 60)

    # Replace hidden missing values.
    cleaned_dataframe.replace("?", np.nan, inplace=True)

    # Convert all columns to numeric.
    for column in cleaned_dataframe.columns:
        cleaned_dataframe[column] = pd.to_numeric(
            cleaned_dataframe[column],
            errors="coerce",
        )

    # Remove duplicate rows.
    duplicate_count = cleaned_dataframe.duplicated().sum()

    if duplicate_count > 0:
        cleaned_dataframe.drop_duplicates(inplace=True)

    # Convert the target to binary.
    cleaned_dataframe["num"] = (
        cleaned_dataframe["num"] > 0
    ).astype(int)

    print(f"Duplicates removed: {duplicate_count}")

    print("\nMissing values before preprocessing:")
    print(cleaned_dataframe.isnull().sum())

    print("\nCleaned data types:")
    print(cleaned_dataframe.dtypes)

    print("\nBinary target distribution:")
    print(cleaned_dataframe["num"].value_counts())

    return cleaned_dataframe


# ============================================================
# 6. PREPARE FEATURES AND TARGET
# ============================================================

def prepare_features(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate the independent features and target column.
    """

    if "num" not in dataframe.columns:
        raise ValueError("Target column 'num' was not found.")

    features = dataframe.drop(columns=["num"])
    target = dataframe["num"]

    print("\n" + "=" * 60)
    print("FEATURES AND TARGET")
    print("=" * 60)

    print(f"Feature matrix shape: {features.shape}")
    print(f"Target shape: {target.shape}")
    print(f"Features: {features.columns.tolist()}")

    return features, target


# ============================================================
# 7. TRAIN-TEST SPLIT
# ============================================================

def split_dataset(
    features: pd.DataFrame,
    target: pd.Series,
):
    """
    Split the dataset into training and testing portions.

    Stratify preserves the same target-class ratio in both sets.
    """

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.20,
        random_state=42,
        stratify=target,
    )

    print("\n" + "=" * 60)
    print("TRAIN-TEST SPLIT")
    print("=" * 60)

    print(f"Training samples: {x_train.shape[0]}")
    print(f"Testing samples: {x_test.shape[0]}")
    print(f"Number of features: {x_train.shape[1]}")

    return x_train, x_test, y_train, y_test


# ============================================================
# 8. PREPROCESSING PIPELINE
# ============================================================

def create_preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    """
    Create a preprocessing pipeline.

    The pipeline:
    1. Fills missing numeric values with the median.
    2. Standardizes numerical features.
    """

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                feature_columns,
            )
        ],
        remainder="drop",
    )

    return preprocessor


# ============================================================
# 9. MODEL DEFINITIONS
# ============================================================

def create_models() -> dict:
    """
    Define the machine learning algorithms to compare.
    """

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=42,
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_split=5,
            random_state=42,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_split=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    # XGBoost is optional so that the script still runs
    # when the package is not installed.
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=42,
        )

    except ImportError:
        print(
            "\nWarning: XGBoost is not installed. "
            "Install it using: pip install xgboost"
        )

    return models


# ============================================================
# 10. TRAIN AND EVALUATE MODELS
# ============================================================

def train_and_evaluate_models(
    models: dict,
    preprocessor: ColumnTransformer,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
):
    """
    Train every model, calculate evaluation metrics,
    and return the best fitted pipeline.
    """

    results = []
    fitted_pipelines = {}

    print("\n" + "=" * 60)
    print("MODEL TRAINING AND EVALUATION")
    print("=" * 60)

    for model_name, model in models.items():

        print(f"\nTraining: {model_name}")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        pipeline.fit(x_train, y_train)

        predictions = pipeline.predict(x_test)

        if hasattr(pipeline, "predict_proba"):
            probabilities = pipeline.predict_proba(x_test)[:, 1]

        elif hasattr(pipeline, "decision_function"):
            decision_scores = pipeline.decision_function(x_test)

            probabilities = (
                decision_scores - decision_scores.min()
            ) / (
                decision_scores.max()
                - decision_scores.min()
                + 1e-8
            )

        else:
            probabilities = predictions

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test,
            predictions,
            zero_division=0,
        )
        recall = recall_score(
            y_test,
            predictions,
            zero_division=0,
        )
        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0,
        )
        roc_auc = roc_auc_score(y_test, probabilities)

        results.append(
            {
                "Model": model_name,
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1 Score": f1,
                "ROC AUC": roc_auc,
            }
        )

        fitted_pipelines[model_name] = pipeline

        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1 Score : {f1:.4f}")
        print(f"ROC AUC  : {roc_auc:.4f}")

        print("\nClassification Report:")
        print(
            classification_report(
                y_test,
                predictions,
                target_names=[
                    "No Heart Disease",
                    "Heart Disease",
                ],
                zero_division=0,
            )
        )

        # Save confusion matrix.
        confusion_display = ConfusionMatrixDisplay(
            confusion_matrix=confusion_matrix(
                y_test,
                predictions,
            ),
            display_labels=[
                "No Disease",
                "Disease",
            ],
        )

        confusion_display.plot()
        plt.title(f"{model_name} - Confusion Matrix")
        plt.tight_layout()

        safe_model_name = (
            model_name.lower()
            .replace(" ", "_")
        )

        plt.savefig(
            REPORTS_DIR
            / f"{safe_model_name}_confusion_matrix.png",
            dpi=300,
        )
        plt.close()

        # Save ROC curve.
        RocCurveDisplay.from_predictions(
            y_test,
            probabilities,
            name=model_name,
        )
        plt.title(f"{model_name} - ROC Curve")
        plt.tight_layout()
        plt.savefig(
            REPORTS_DIR / f"{safe_model_name}_roc_curve.png",
            dpi=300,
        )
        plt.close()

    results_dataframe = pd.DataFrame(results)

    # Sort primarily by ROC-AUC and secondarily by F1 score.
    results_dataframe.sort_values(
        by=["ROC AUC", "F1 Score"],
        ascending=False,
        inplace=True,
    )

    results_dataframe.reset_index(
        drop=True,
        inplace=True,
    )

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    print(results_dataframe.to_string(index=False))

    results_dataframe.to_csv(
        MODEL_RESULTS_PATH,
        index=False,
    )

    best_model_name = results_dataframe.iloc[0]["Model"]
    best_pipeline = fitted_pipelines[best_model_name]

    print(f"\nBest model: {best_model_name}")
    print(
        f"Best ROC-AUC: "
        f"{results_dataframe.iloc[0]['ROC AUC']:.4f}"
    )

    return best_model_name, best_pipeline, results_dataframe


# ============================================================
# 11. SAVE MODEL AND PREPROCESSOR
# ============================================================

def save_artifacts(
    best_model_name: str,
    best_pipeline: Pipeline,
    feature_columns: list[str],
) -> None:
    """
    Save the complete prediction pipeline and related artifacts.
    """

    # Save the complete pipeline.
    joblib.dump(best_pipeline, MODEL_PATH)

    # Save the fitted preprocessor separately.
    fitted_preprocessor = best_pipeline.named_steps["preprocessor"]
    joblib.dump(fitted_preprocessor, PREPROCESSOR_PATH)

    # Save scaler separately for compatibility with the project roadmap.
    scaler = (
        fitted_preprocessor
        .named_transformers_["numeric"]
        .named_steps["scaler"]
    )

    joblib.dump(scaler, SCALER_PATH)

    metadata = {
        "model_name": best_model_name,
        "feature_columns": feature_columns,
        "target_column": "num",
        "negative_class": 0,
        "positive_class": 1,
    }

    joblib.dump(
        metadata,
        MODELS_DIR / "heart_model_metadata.pkl",
    )

    print("\n" + "=" * 60)
    print("MODEL FILES SAVED")
    print("=" * 60)

    print(f"Complete pipeline: {MODEL_PATH}")
    print(f"Preprocessor: {PREPROCESSOR_PATH}")
    print(f"Scaler: {SCALER_PATH}")
    print(
        "Metadata: "
        f"{MODELS_DIR / 'heart_model_metadata.pkl'}"
    )
    print(f"Comparison report: {MODEL_RESULTS_PATH}")


# ============================================================
# 12. VERIFY SAVED MODEL
# ============================================================

def verify_saved_model(
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """
    Reload the saved model and verify that it can make predictions.
    """

    loaded_model = joblib.load(MODEL_PATH)

    sample_patient = x_test.iloc[[0]]
    actual_result = int(y_test.iloc[0])

    prediction = int(
        loaded_model.predict(sample_patient)[0]
    )

    probability = float(
        loaded_model.predict_proba(sample_patient)[0][1]
    )

    print("\n" + "=" * 60)
    print("SAVED MODEL VERIFICATION")
    print("=" * 60)

    print("\nSample patient:")
    print(sample_patient.to_string(index=False))

    print(f"\nActual class: {actual_result}")
    print(f"Predicted class: {prediction}")
    print(
        f"Heart disease probability: "
        f"{probability * 100:.2f}%"
    )

    print("\nSaved model verification completed successfully.")


# ============================================================
# MAIN PROGRAM
# ============================================================

def main() -> None:
    """
    Run the complete Heart Disease training workflow.
    """

    dataframe = load_dataset()

    inspect_dataset(dataframe)

    perform_eda(dataframe)

    cleaned_dataframe = clean_dataset(dataframe)

    features, target = prepare_features(cleaned_dataframe)

    x_train, x_test, y_train, y_test = split_dataset(
        features,
        target,
    )

    preprocessor = create_preprocessor(
        feature_columns=features.columns.tolist(),
    )

    models = create_models()

    best_model_name, best_pipeline, results = (
        train_and_evaluate_models(
            models=models,
            preprocessor=preprocessor,
            x_train=x_train,
            x_test=x_test,
            y_train=y_train,
            y_test=y_test,
        )
    )

    save_artifacts(
        best_model_name=best_model_name,
        best_pipeline=best_pipeline,
        feature_columns=features.columns.tolist(),
    )

    verify_saved_model(
        x_test=x_test,
        y_test=y_test,
    )

    print("\n" + "=" * 60)
    print("HEART DISEASE TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()