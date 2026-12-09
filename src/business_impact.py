"""Illustrative revenue estimate for a retention program.

Usage:  python src/business_impact.py   (after src/clean_data.py)
Writes: reports/business_impact.csv

This is an ILLUSTRATIVE estimate, not a forecast. Assumptions:
- Revenue at risk = the MonthlyCharges of customers who churned in this dataset.
- A retained customer keeps paying the same MonthlyCharges for 12 more months.
- The retention rates (10%, 20%) are scenarios, not measured results; the cost of
  the retention offer (discounts, calls) is not subtracted.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLEAN_PATH = ROOT / "data" / "processed" / "telco_clean.csv"
REPORTS = ROOT / "reports"

SCENARIOS = [0.10, 0.20]
MONTHS = 12


def revenue_at_risk(df, mask):
    churned = df[mask & (df["Churn"] == 1)]
    return len(churned), churned["MonthlyCharges"].sum()


def main():
    df = pd.read_csv(CLEAN_PATH)
    groups = {
        "All churned customers": pd.Series(True, index=df.index),
        "Month-to-month contract": df["Contract"] == "Month-to-month",
        "First 12 months (tenure 0-12)": df["tenure_group"] == "0-12",
    }
    total_monthly = df["MonthlyCharges"].sum()
    rows = []
    for name, mask in groups.items():
        customers, monthly = revenue_at_risk(df, mask)
        row = {
            "group": name,
            "churned_customers": customers,
            "monthly_revenue_lost": round(monthly, 2),
            "pct_of_all_monthly_revenue": round(100 * monthly / total_monthly, 1),
        }
        for rate in SCENARIOS:
            row[f"retain_{int(rate * 100)}pct_annual_revenue"] = round(rate * monthly * MONTHS, 2)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "business_impact.csv", index=False)
    print(f"total monthly revenue (all customers): {total_monthly:,.2f}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
