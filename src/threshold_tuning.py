import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_auc_score
)

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# Load training data
print("\nLoading training data...")

X = pd.read_csv(os.path.join(DATA_DIR, "X_train.csv"))
y = pd.read_csv(os.path.join(DATA_DIR, "y_train.csv")).values.ravel()

X = X.loc[:, ~X.columns.str.startswith("Unnamed:")]

print("Dataset shape:", X.shape)


# Split training and validation data
X_fit, X_val, y_fit, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_fit))
print("Validation samples:", len(X_val))


# Load tuned model and create fresh estimator
saved_model = joblib.load(
    os.path.join(MODEL_DIR, "best_xgboost.pkl")
)

model = clone(saved_model)


# Train model
print("\nTraining XGBoost on training split...")

model.fit(X_fit, y_fit)


# Validation probabilities
probabilities = model.predict_proba(X_val)[:, 1]

print("\nValidation ROC-AUC:",
      round(roc_auc_score(y_val, probabilities), 4))


# Test different thresholds
thresholds = np.arange(0.10, 0.81, 0.05)

results = []

for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    accuracy = accuracy_score(y_val, predictions)

    results.append({
        "Threshold": round(float(threshold), 2),
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })


# Results table
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n" + "=" * 65)
print("THRESHOLD COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))


# Select best threshold
best_result = results_df.iloc[0]

best_threshold = float(best_result["Threshold"])

print("\n" + "=" * 50)
print("BEST THRESHOLD")
print("=" * 50)

print("Threshold:", best_threshold)
print("Accuracy:", round(best_result["Accuracy"], 4))
print("Precision:", round(best_result["Precision"], 4))
print("Recall:", round(best_result["Recall"], 4))
print("F1 Score:", round(best_result["F1 Score"], 4))


# Save results
results_df.to_csv(
    os.path.join(REPORT_DIR, "threshold_comparison.csv"),
    index=False
)


# Save threshold-optimized model
joblib.dump(
    model,
    os.path.join(MODEL_DIR, "threshold_optimized_xgboost.pkl")
)


# Save selected threshold
with open(
    os.path.join(MODEL_DIR, "best_threshold.json"),
    "w"
) as file:

    json.dump(
        {"best_threshold": best_threshold},
        file,
        indent=4
    )


print("\nThreshold optimization completed!")
print("Model and threshold saved successfully!")