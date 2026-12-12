import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "creditworthiness_cleaned.csv"

OUTPUT_DIR = BASE_DIR / "data" / "processed"

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("Loading processed dataset...")

df = pd.read_csv(DATA_PATH)

print("Original Dataset Shape:", df.shape)

# ==========================================
# 3. FEATURE ENGINEERING
# ==========================================

print("\nCreating new features...")

late_columns = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberOfTime60-89DaysPastDueNotWorse"
]

# Total late payments
df["TotalLatePayments"] = df[late_columns].sum(
    axis=1,
    min_count=1
)

# Identify customers with late payment history
df["HasLatePaymentHistory"] = (
    df[late_columns].gt(0).any(axis=1).astype(int)
)

print("New features created:")
print("- TotalLatePayments")
print("- HasLatePaymentHistory")

# ==========================================
# 4. SEPARATE FEATURES AND TARGET
# ==========================================

TARGET = "SeriousDlqin2yrs"

X = df.drop(columns=[TARGET])
y = df[TARGET]

print("\nFeature Shape:", X.shape)
print("Target Shape:", y.shape)

# ==========================================
# 5. TRAIN TEST SPLIT
# ==========================================

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==========================================
# 6. SAVE DATASETS
# ==========================================

X_train.to_csv(OUTPUT_DIR / "X_train.csv", index=False)
X_test.to_csv(OUTPUT_DIR / "X_test.csv", index=False)

y_train.to_frame().to_csv(
    OUTPUT_DIR / "y_train.csv",
    index=False
)

y_test.to_frame().to_csv(
    OUTPUT_DIR / "y_test.csv",
    index=False
)

# ==========================================
# 7. RESULTS
# ==========================================

print("\n" + "=" * 45)

print("FEATURE ENGINEERING COMPLETED!")

print("=" * 45)

print("\nTraining Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())

print("\nSaved Files:")

print("- X_train.csv")
print("- X_test.csv")
print("- y_train.csv")
print("- y_test.csv")

print("\nNext step: Model Training Preparation")