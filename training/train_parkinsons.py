import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# =====================================
# Load Dataset
# =====================================

dataset_path = "datasets/parkinsons_disease_data.csv"
if not os.path.exists(dataset_path):
    dataset_path = "../datasets/parkinsons_disease_data.csv"

dataset = pd.read_csv(dataset_path)

print("Dataset shape:", dataset.shape)
print(dataset.head())
print(dataset.isnull().sum())


# =====================================
# Remove Unnecessary Columns & Separate Target
# =====================================

drop_cols = []
for col in ["name", "PatientID", "DoctorInCharge"]:
    if col in dataset.columns:
        drop_cols.append(col)

if drop_cols:
    dataset = dataset.drop(columns=drop_cols)

target_col = "Diagnosis" if "Diagnosis" in dataset.columns else "status"

X = dataset.drop(columns=[target_col])
y = dataset[target_col]


# =====================================
# Split Dataset
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# =====================================
# Scale Features
# =====================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# =====================================
# Train Model
# =====================================

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

model.fit(X_train_scaled, y_train)


# =====================================
# Evaluate Model
# =====================================

predictions = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy:", accuracy)
print("\nClassification Report:")
print(classification_report(y_test, predictions))


# =====================================
# Save Model, Scaler and Feature Names
# =====================================

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/parkinsons_model.pkl")
joblib.dump(scaler, "models/parkinsons_scaler.pkl")
joblib.dump(list(X.columns), "models/parkinsons_features.pkl")

print("\nFiles saved successfully:")
print("models/parkinsons_model.pkl")
print("models/parkinsons_scaler.pkl")
print("models/parkinsons_features.pkl")