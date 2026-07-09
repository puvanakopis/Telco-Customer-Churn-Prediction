import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def data_quality_report(df: pd.DataFrame) -> dict:
    """Return a dict summarizing shape, dtypes, missing values, duplicates."""
    report = {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum()[df.isnull().sum() > 0].to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_customer_ids": int(df["customerID"].duplicated().sum()) if "customerID" in df else None,
    }
    return report


def print_data_quality_report(df: pd.DataFrame) -> None:
    r = data_quality_report(df)
    print("=" * 60)
    print("DATA QUALITY REPORT")
    print("=" * 60)
    print(f"Shape: {r['shape'][0]} rows x {r['shape'][1]} columns")
    print(f"Duplicate rows: {r['duplicate_rows']}")
    print(f"Duplicate customer IDs: {r['duplicate_customer_ids']}")
    print("\nMissing values by column:")
    if r["missing_values"]:
        for col, n in r["missing_values"].items():
            print(f"  {col}: {n} ({n/r['shape'][0]:.2%})")
    else:
        print("  None")
    print("\nDtypes:")
    for col, dt in r["dtypes"].items():
        print(f"  {col}: {dt}")


def plot_churn_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df["Churn"].value_counts()
    ax.bar(counts.index, counts.values, color=["#2E86AB", "#E63946"])
    ax.set_title("Churn Class Distribution")
    ax.set_ylabel("Number of customers")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 20, f"{v} ({v/len(df):.1%})", ha="center")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_churn_distribution.png")
    plt.close(fig)


def plot_numeric_distributions(df: pd.DataFrame) -> None:
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, numeric_cols):
        sns.histplot(data=df, x=col, hue="Churn", kde=True, ax=ax, palette=["#2E86AB", "#E63946"], element="step")
        ax.set_title(f"Distribution of {col} by Churn")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_numeric_distributions.png")
    plt.close(fig)


def plot_churn_rate_by_categorical(df: pd.DataFrame) -> None:
    cat_cols = ["Contract", "InternetService", "PaymentMethod", "PaperlessBilling"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, col in zip(axes.flatten(), cat_cols):
        rate = df.groupby(col)["Churn"].apply(lambda s: (s == "Yes").mean()).sort_values(ascending=False)
        sns.barplot(x=rate.values, y=rate.index, ax=ax, color="#E63946")
        ax.set_xlabel("Churn rate")
        ax.set_title(f"Churn rate by {col}")
        for i, v in enumerate(rate.values):
            ax.text(v + 0.01, i, f"{v:.1%}", va="center")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_churn_rate_by_categorical.png")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    tmp = df.copy()
    tmp["Churn_binary"] = (tmp["Churn"] == "Yes").astype(int)
    numeric = tmp[["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "Churn_binary"]]
    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, ax=ax, fmt=".2f")
    ax.set_title("Correlation Matrix (numeric features + Churn)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_correlation_heatmap.png")
    plt.close(fig)


def plot_tenure_vs_charges(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    sample = df.sample(min(1500, len(df)), random_state=42)
    sns.scatterplot(
        data=sample, x="tenure", y="MonthlyCharges", hue="Churn",
        palette=["#2E86AB", "#E63946"], alpha=0.6, ax=ax
    )
    ax.set_title("Tenure vs Monthly Charges (colored by Churn)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_tenure_vs_charges.png")
    plt.close(fig)


def generate_key_insights(df: pd.DataFrame) -> list:
    """Compute and return plain-English data-driven insights."""
    insights = []

    overall_rate = (df["Churn"] == "Yes").mean()
    insights.append(f"Overall churn rate is {overall_rate:.1%} — the dataset is moderately imbalanced, "
                     f"so accuracy alone will be a misleading evaluation metric.")

    mtm_rate = df.loc[df["Contract"] == "Month-to-month", "Churn"].eq("Yes").mean()
    two_yr_rate = df.loc[df["Contract"] == "Two year", "Churn"].eq("Yes").mean()
    insights.append(f"Contract type is the strongest churn driver: month-to-month customers churn at "
                     f"{mtm_rate:.1%} vs only {two_yr_rate:.1%} for two-year contracts "
                     f"({mtm_rate/max(two_yr_rate,1e-6):.1f}x higher).")

    low_tenure = df.loc[df["tenure"] <= 6, "Churn"].eq("Yes").mean()
    high_tenure = df.loc[df["tenure"] >= 48, "Churn"].eq("Yes").mean()
    insights.append(f"Tenure matters a lot: customers with <=6 months tenure churn at {low_tenure:.1%}, "
                     f"vs {high_tenure:.1%} for customers with 48+ months tenure — loyalty compounds.")

    fiber_no_support = df[(df["InternetService"] == "Fiber optic") & (df["TechSupport"] == "No")]["Churn"].eq("Yes").mean()
    insights.append(f"Fiber-optic customers without tech support churn at {fiber_no_support:.1%}, "
                     f"suggesting service frustration (high price, no support) is a churn amplifier.")

    echeck_rate = df.loc[df["PaymentMethod"] == "Electronic check", "Churn"].eq("Yes").mean()
    other_rate = df.loc[df["PaymentMethod"] != "Electronic check", "Churn"].eq("Yes").mean()
    insights.append(f"Electronic-check payers churn at {echeck_rate:.1%} vs {other_rate:.1%} for all other "
                     f"payment methods — possibly a proxy for lower engagement/automatic billing.")

    return insights


def run_eda(csv_path: str = None) -> None:
    csv_path = csv_path or (ROOT / "data" / "raw" / "telco_churn.csv")
    df = pd.read_csv(csv_path)

    print_data_quality_report(df)

    plot_churn_distribution(df)
    plot_numeric_distributions(df)
    plot_churn_rate_by_categorical(df)
    plot_correlation_heatmap(df)
    plot_tenure_vs_charges(df)
    print(f"\nSaved 5 figures to {FIG_DIR}")

    print("\n" + "=" * 60)
    print("KEY INSIGHTS")
    print("=" * 60)
    for i, insight in enumerate(generate_key_insights(df), 1):
        print(f"{i}. {insight}")


if __name__ == "__main__":
    run_eda()
