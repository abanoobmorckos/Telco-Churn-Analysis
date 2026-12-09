"""Clean the raw IBM Telco Customer Churn CSV.

Usage:  python src/clean_data.py
Reads:  data/raw/Telco-Customer-Churn.csv
Writes: data/processed/telco_clean.csv

Cleaning decisions:
1. TotalCharges is stored as text. 11 rows have a blank value, and all of them have
   tenure = 0: these customers joined in the current month and have not been billed
   yet. Their TotalCharges is set to 0 instead of dropping them.
2. Churn and the Yes/No columns (Partner, Dependents, PhoneService, PaperlessBilling)
   become 1/0 integers. SeniorCitizen is already 0/1.
3. "No internet service" / "No phone service" are kept as their own category in the
   service columns: they describe a real customer type, not missing data.
4. customerID must be unique; it is kept as an identifier and never used as a feature.
5. A tenure_group column (0-12, 13-24, 25-48, 49-72 months) is added for analysis.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "telco_clean.csv"

BINARY_COLUMNS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling", "Churn"]
TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-12", "13-24", "25-48", "49-72"]


def fix_total_charges(df):
    """Convert TotalCharges to float; blanks (customers with tenure 0) become 0."""
    df = df.copy()
    text = df["TotalCharges"].astype(str).str.strip()
    blank = text == ""
    if (df.loc[blank, "tenure"] != 0).any():
        raise ValueError("Blank TotalCharges found for a customer with tenure > 0")
    df["TotalCharges"] = pd.to_numeric(text.where(~blank, "0"), errors="raise")
    return df


def encode_binary(df, columns=BINARY_COLUMNS):
    """Map Yes/No columns to 1/0. Any other value raises an error."""
    df = df.copy()
    for column in columns:
        values = df[column].astype(str).str.strip()
        unknown = set(values) - {"Yes", "No"}
        if unknown:
            raise ValueError(f"{column} has unexpected values: {sorted(unknown)}")
        df[column] = (values == "Yes").astype(int)
    return df


def add_tenure_group(df):
    """Add tenure_group with yearly-style buckets."""
    df = df.copy()
    df["tenure_group"] = pd.cut(df["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS).astype(str)
    return df


def clean(df):
    """Run every cleaning step and return a new DataFrame."""
    if df["customerID"].duplicated().any():
        raise ValueError("customerID is not unique")
    df = fix_total_charges(df)
    df = encode_binary(df)
    df = add_tenure_group(df)
    return df


def main():
    raw = pd.read_csv(RAW_PATH)
    blanks = (raw["TotalCharges"].astype(str).str.strip() == "").sum()
    cleaned = clean(raw)
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(CLEAN_PATH, index=False)
    print(f"raw rows: {len(raw):,}, columns: {raw.shape[1]}")
    print(f"blank TotalCharges set to 0: {blanks}")
    print(f"clean rows: {len(cleaned):,}, churn rate: {cleaned['Churn'].mean():.1%}")
    print(f"saved {CLEAN_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
