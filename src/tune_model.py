import pandas as pd
import numpy as np
import joblib
import os

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier


# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# Load training data
print("\nLoading training data...")

X_train = pd.read_csv(os.path.join(DATA_DIR, "X_train.csv"))
y_train = pd.read_csv(os.path.join(DATA_DIR, "y_train.csv")).values.ravel()

X_train = X_train.loc[:, ~X_train.columns.str.startswith("Unnamed:")]

print("Training shape:", X_train.shape)


# Class imbalance
negative = np.sum(y_train == 0)
positive = np.sum(y_train == 1)

scale_weight = negative / positive


# Create pipeline
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("model", XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        random_state=42,
        n_jobs=4,
        scale_pos_weight=scale_weight
    ))
])


# Hyperparameter search space
param_grid = {

    "model__n_estimators": [150, 200, 250, 300],

    "model__max_depth": [3, 4, 5, 6],

    "model__learning_rate": [0.03, 0.05, 0.08, 0.1],

    "model__subsample": [0.8, 0.9, 1.0],

    "model__colsample_bytree": [0.8, 0.9, 1.0],

    "model__min_child_weight": [1, 3, 5],

    "model__gamma": [0, 0.1, 0.2]
}


# Cross validation
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)


# Randomized Search
print("\nStarting Hyperparameter Tuning...")
print("Please wait...\n")

search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_grid,
    n_iter=8,
    scoring="roc_auc",
    cv=cv,
    verbose=2,
    random_state=42,
    n_jobs=1,
    refit=True
)


# Train
search.fit(X_train, y_train)


# Best results
print("\n" + "=" * 50)
print("HYPERPARAMETER TUNING RESULTS")
print("=" * 50)

print("\nBest Parameters:")
print(search.best_params_)

print("\nBest Cross Validation ROC-AUC:")
print(round(search.best_score_, 4))


# Save best model
best_model = search.best_estimator_

joblib.dump(
    best_model,
    os.path.join(MODEL_DIR, "best_xgboost.pkl")
)


# Save tuning results
results = pd.DataFrame(search.cv_results_)

results.to_csv(
    os.path.join(REPORT_DIR, "hyperparameter_results.csv"),
    index=False
)


print("\nBest model saved successfully!")
print("Location:", MODEL_DIR)

print("\nTuning completed successfully!")