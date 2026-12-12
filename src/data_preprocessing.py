import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_PATH = BASE_DIR / "data" / "raw" / "cs-training.csv"
PROCESSED_PATH = BASE_DIR / "data" / "processed" / "creditworthiness_cleaned.csv"


def preprocess_data():

    print("Loading dataset...")

    df = pd.read_csv(RAW_PATH)

    print("Original shape:", df.shape)

    # Remove unnecessary index column
    df = df.drop(columns=["Unnamed: 0"])

    # Create anomaly indicator
    late_columns = [
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
        "NumberOfTime60-89DaysPastDueNotWorse"
    ]

    df["LatePaymentAnomaly"] = (
        df[late_columns].isin([96, 98]).any(axis=1).astype(int)
    )

    # Replace suspicious late payment values
    for col in late_columns:
        df[col] = df[col].replace([96, 98], float("nan"))

    # Treat age 0 as missing
    df.loc[df["age"] == 0, "age"] = float("nan")

    # Save processed dataset
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(PROCESSED_PATH, index=False)

    print("\nPreprocessing completed!")

    print("Processed shape:", df.shape)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nAnomaly records:", df["LatePaymentAnomaly"].sum())

    print("\nSaved to:", PROCESSED_PATH)


if __name__ == "__main__":
    preprocess_data()