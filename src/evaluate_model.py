import os
import joblib
import pandas as pd
import numpy as np

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(REPORT_DIR, exist_ok=True)

# Load test data
X_test = pd.read_csv(os.path.join(DATA_DIR, "X_test.csv"))
y_test = pd.read_csv(os.path.join(DATA_DIR, "y_test.csv")).values.ravel()

X_test = X_test.loc[:, ~X_test.columns.str.startswith("Unnamed:")]

# Models
model_files = {
    "Original XGBoost": "xgboost.pkl",
    "Tuned XGBoost": "best_xgboost.pkl",
    "Random Forest": "random_forest.pkl"
}

results = []

for name, filename in model_files.items():

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    model = joblib.load(os.path.join(MODEL_DIR, filename))

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 4))

    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))

    print("Precision:", round(precision_score(y_test, predictions, zero_division=0), 4))

    print("Recall:", round(recall_score(y_test, predictions, zero_division=0), 4))

    print("F1 Score:", round(f1_score(y_test, predictions, zero_division=0), 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    results.append({
        "Model": name,
        "ROC_AUC": roc_auc_score(y_test, probabilities),
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1_Score": f1_score(y_test, predictions, zero_division=0)
    })

df = pd.DataFrame(results)

df.to_csv(
    os.path.join(REPORT_DIR, "final_model_evaluation.csv"),
    index=False
)

print("\nFINAL MODEL COMPARISON")
print(df.to_string(index=False))

print("\nEvaluation completed successfully!")