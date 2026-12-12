import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "creditworthiness_cleaned.csv"

OUTPUT_DIR = BASE_DIR / "reports" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("Loading processed dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

sns.set_theme(style="whitegrid")


# ==========================================
# 3. TARGET DISTRIBUTION
# ==========================================

print("\nGenerating default distribution...")

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="SeriousDlqin2yrs"
)

plt.title("Credit Default Distribution")
plt.xlabel("Default (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "default_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 4. AGE DISTRIBUTION
# ==========================================

print("Generating age distribution...")

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="age",
    bins=30,
    kde=True
)

plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "age_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 5. MONTHLY INCOME DISTRIBUTION
# ==========================================

print("Generating income distribution...")

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="MonthlyIncome",
    bins=50
)

plt.title("Monthly Income Distribution")
plt.xlabel("Monthly Income")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "income_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 6. CORRELATION HEATMAP
# ==========================================

print("Generating correlation heatmap...")

plt.figure(figsize=(14, 10))

correlation = df.corr(numeric_only=True)

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Feature Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 7. COMPLETION
# ==========================================

print("\n" + "=" * 45)

print("EDA COMPLETED SUCCESSFULLY!")

print("=" * 45)

print("\nGenerated Visualizations:")

for file in OUTPUT_DIR.glob("*.png"):
    print(" -", file.name)

print("\nTotal figures:", len(list(OUTPUT_DIR.glob("*.png"))))

print("\nSaved location:")
print(OUTPUT_DIR)