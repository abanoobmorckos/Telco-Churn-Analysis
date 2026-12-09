"""Exploratory analysis of churn: churn rates by segment, charts and statistical tests.

Usage:  python analysis/eda.py   (after src/clean_data.py)
Writes: reports/churn_by_segment.csv, reports/statistical_tests.csv, reports/figures/*.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CLEAN_PATH = ROOT / "data" / "processed" / "telco_clean.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

BLUE = "#2b6cb0"
RED = "#c53030"
GREY = "#a0aec0"

plt.rcParams.update({
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
})

SEGMENTS = ["Contract", "tenure_group", "InternetService", "PaymentMethod", "SeniorCitizen",
            "PaperlessBilling", "TechSupport", "OnlineSecurity", "Partner", "Dependents", "gender"]
CATEGORICAL_TESTS = SEGMENTS + ["PhoneService", "MultipleLines", "OnlineBackup", "DeviceProtection",
                                "StreamingTV", "StreamingMovies"]
NUMERIC_TESTS = ["MonthlyCharges", "tenure", "TotalCharges"]


def churn_by(df, column):
    out = (df.groupby(column)["Churn"].agg(customers="size", churned="sum").reset_index()
             .rename(columns={column: "value"}))
    out.insert(0, "feature", column)
    out["value"] = out["value"].astype(str)
    out["churn_rate_pct"] = (100 * out["churned"] / out["customers"]).round(1)
    return out


def chi_square(df, column):
    table = pd.crosstab(df[column], df["Churn"])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    cramers_v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return {"feature": column, "test": "chi-square", "statistic": chi2, "p_value": p,
            "effect_size": cramers_v, "effect_measure": "Cramer's V",
            "detail": f"dof={dof}"}


def mann_whitney(df, column):
    churned = df.loc[df["Churn"] == 1, column]
    stayed = df.loc[df["Churn"] == 0, column]
    u, p = stats.mannwhitneyu(churned, stayed, alternative="two-sided")
    rank_biserial = 2 * u / (len(churned) * len(stayed)) - 1
    return {"feature": column, "test": "Mann-Whitney U", "statistic": u, "p_value": p,
            "effect_size": rank_biserial, "effect_measure": "rank-biserial r (churned vs stayed)",
            "detail": f"median churned={churned.median():.2f}, median stayed={stayed.median():.2f}"}


def bar_chart(segment_table, feature, title, filename, order=None, overall=None, rotate=0):
    data = segment_table[segment_table["feature"] == feature].copy()
    if order:
        data = data.set_index("value").loc[order].reset_index()
    colors = [RED if overall is not None and v > overall else BLUE for v in data["churn_rate_pct"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(data["value"], data["churn_rate_pct"], color=colors)
    for x, (rate, n) in enumerate(zip(data["churn_rate_pct"], data["customers"])):
        ax.text(x, rate + 0.8, f"{rate}%\n(n={n:,})", ha="center", fontsize=8)
    if overall is not None:
        ax.axhline(overall, color="black", linestyle="--", linewidth=1)
        ax.text(len(data) - 0.5, overall + 0.8, f"overall {overall:.1f}%", ha="right", fontsize=8)
    ax.set_ylim(0, max(data["churn_rate_pct"]) * 1.25)
    ax.set_ylabel("Churn rate (%)")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=rotate)
    fig.tight_layout()
    fig.savefig(FIGURES / filename, bbox_inches="tight")
    plt.close(fig)


def monthly_charges_chart(df):
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(df["MonthlyCharges"].min(), df["MonthlyCharges"].max(), 30)
    ax.hist(df.loc[df["Churn"] == 0, "MonthlyCharges"], bins=bins, alpha=0.6, color=BLUE,
            label="Stayed", density=True)
    ax.hist(df.loc[df["Churn"] == 1, "MonthlyCharges"], bins=bins, alpha=0.6, color=RED,
            label="Churned", density=True)
    ax.set_xlabel("Monthly charges (USD)")
    ax.set_ylabel("Share of customers (density)")
    ax.set_title("Monthly charges: churned vs. stayed")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "06_monthly_charges.png", bbox_inches="tight")
    plt.close(fig)


def key_numbers(df):
    """A few combined-segment numbers used in the findings."""
    churners = df["Churn"].sum()
    m2m = df["Contract"] == "Month-to-month"
    new = df["tenure_group"] == "0-12"
    fiber = df["InternetService"] == "Fiber optic"
    echeck = df["PaymentMethod"] == "Electronic check"
    rows = [
        ("customers", len(df)),
        ("churned_customers", churners),
        ("churn_rate_pct", 100 * df["Churn"].mean()),
        ("month_to_month_share_of_customers_pct", 100 * m2m.mean()),
        ("month_to_month_share_of_churners_pct", 100 * df.loc[m2m, "Churn"].sum() / churners),
        ("month_to_month_and_tenure_0_12_customers", (m2m & new).sum()),
        ("month_to_month_and_tenure_0_12_churn_rate_pct", 100 * df.loc[m2m & new, "Churn"].mean()),
        ("electronic_check_share_of_churners_pct", 100 * df.loc[echeck, "Churn"].sum() / churners),
        ("fiber_without_tech_support_customers", (fiber & (df["TechSupport"] == "No")).sum()),
        ("fiber_without_tech_support_churn_rate_pct",
         100 * df.loc[fiber & (df["TechSupport"] == "No"), "Churn"].mean()),
        ("fiber_with_tech_support_churn_rate_pct",
         100 * df.loc[fiber & (df["TechSupport"] == "Yes"), "Churn"].mean()),
    ]
    out = pd.DataFrame(rows, columns=["metric", "value"])
    out["value"] = out["value"].astype(float).round(1)
    out.to_csv(REPORTS / "key_numbers.csv", index=False)
    print(out.to_string(index=False))


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CLEAN_PATH)
    overall = 100 * df["Churn"].mean()
    print(f"customers: {len(df):,}, churned: {df['Churn'].sum():,}, churn rate: {overall:.1f}%")

    segments = pd.concat([churn_by(df, c) for c in SEGMENTS], ignore_index=True)
    segments.to_csv(REPORTS / "churn_by_segment.csv", index=False)

    tests = pd.DataFrame([chi_square(df, c) for c in CATEGORICAL_TESTS]
                         + [mann_whitney(df, c) for c in NUMERIC_TESTS])
    tests = tests.sort_values("effect_size", key=abs, ascending=False)
    tests.to_csv(REPORTS / "statistical_tests.csv", index=False)

    bar_chart(segments, "Contract", "Churn rate by contract type", "01_churn_by_contract.png",
              order=["Month-to-month", "One year", "Two year"], overall=overall)
    bar_chart(segments, "tenure_group", "Churn rate by tenure (months)", "02_churn_by_tenure.png",
              order=["0-12", "13-24", "25-48", "49-72"], overall=overall)
    bar_chart(segments, "InternetService", "Churn rate by internet service",
              "03_churn_by_internet.png", order=["DSL", "Fiber optic", "No"], overall=overall)
    bar_chart(segments, "PaymentMethod", "Churn rate by payment method", "04_churn_by_payment.png",
              overall=overall, rotate=15)
    bar_chart(segments, "SeniorCitizen", "Churn rate: senior citizens (1) vs. others (0)",
              "05_churn_by_senior.png", order=["0", "1"], overall=overall)
    monthly_charges_chart(df)
    key_numbers(df)

    with pd.option_context("display.width", 160, "display.max_columns", 10):
        print(segments.to_string(index=False))
        print(tests[["feature", "test", "p_value", "effect_size", "detail"]].to_string(index=False))


if __name__ == "__main__":
    main()
