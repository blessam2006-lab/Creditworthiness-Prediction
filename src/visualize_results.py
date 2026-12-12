import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)

# Paths
DATA_DIR = "data/processed"
MODEL_DIR = "models"
REPORT_DIR = "reports"
GRAPH_DIR = "reports/graphs"

os.makedirs(GRAPH_DIR, exist_ok=True)

# Load data
X_train = pd.read_csv(f"{DATA_DIR}/X_train.csv")
X_test = pd.read_csv(f"{DATA_DIR}/X_test.csv")
y_train = pd.read_csv(f"{DATA_DIR}/y_train.csv").values.ravel()
y_test = pd.read_csv(f"{DATA_DIR}/y_test.csv").values.ravel()

# Load tuned model
tuned_model = joblib.load(f"{MODEL_DIR}/best_xgboost.pkl")

# Load selected threshold
with open(f"{MODEL_DIR}/best_threshold.json", "r") as file:
    threshold_data = json.load(file)

threshold = float(
    threshold_data.get("best_threshold",
    threshold_data.get("threshold", 0.75))
)

print("Selected Threshold:", threshold)

# Train final model using complete training data
final_model = clone(tuned_model)
final_model.fit(X_train, y_train)

joblib.dump(final_model, f"{MODEL_DIR}/final_xgboost.pkl")

# Predictions
y_probability = final_model.predict_proba(X_test)[:, 1]
y_prediction = (y_probability >= threshold).astype(int)

# Evaluation
metrics = {
    "Accuracy": accuracy_score(y_test, y_prediction),
    "Precision": precision_score(y_test, y_prediction, zero_division=0),
    "Recall": recall_score(y_test, y_prediction, zero_division=0),
    "F1 Score": f1_score(y_test, y_prediction, zero_division=0),
    "ROC-AUC": roc_auc_score(y_test, y_probability)
}

print("\nFINAL MODEL RESULTS")
for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

pd.DataFrame([metrics]).to_csv(
    f"{REPORT_DIR}/final_model_metrics.csv",
    index=False
)

# 1. Confusion Matrix
cm = confusion_matrix(y_test, y_prediction)

plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(f"{GRAPH_DIR}/confusion_matrix.png")
plt.close()

# 2. ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_probability)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"ROC-AUC = {metrics['ROC-AUC']:.4f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig(f"{GRAPH_DIR}/roc_curve.png")
plt.close()

# 3. Precision-Recall Curve
precision, recall, _ = precision_recall_curve(
    y_test, y_probability
)

plt.figure(figsize=(7, 5))
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.tight_layout()
plt.savefig(f"{GRAPH_DIR}/precision_recall_curve.png")
plt.close()

# 4. Feature Importance
xgb_model = final_model.named_steps["model"]

importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": xgb_model.feature_importances_
}).sort_values(by="Importance", ascending=False)

plt.figure(figsize=(9, 6))
sns.barplot(data=importance, x="Importance", y="Feature")
plt.title("XGBoost Feature Importance")
plt.tight_layout()
plt.savefig(f"{GRAPH_DIR}/feature_importance.png")
plt.close()

# 5. Threshold vs F1
threshold_results = pd.read_csv(
    f"{REPORT_DIR}/threshold_comparison.csv"
)

threshold_column = next(
    (c for c in threshold_results.columns if "threshold" in c.lower()),
    None
)

f1_column = next(
    (c for c in threshold_results.columns if c.lower() in ["f1", "f1_score"]),
    None
)

if threshold_column and f1_column:
    plt.figure(figsize=(8, 5))
    plt.plot(
        threshold_results[threshold_column],
        threshold_results[f1_column],
        marker="o"
    )
    plt.axvline(threshold, linestyle="--", label=f"Selected: {threshold}")
    plt.xlabel("Threshold")
    plt.ylabel("F1 Score")
    plt.title("Threshold vs F1 Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{GRAPH_DIR}/threshold_vs_f1.png")
    plt.close()

print("\nAll visualizations saved in:", GRAPH_DIR)
print("Final model saved in:", f"{MODEL_DIR}/final_xgboost.pkl")
print("Visualization completed successfully!")