"""Tests for the cleaning functions in src/clean_data.py. Run with:  pytest -q"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from clean_data import (  # noqa: E402
    add_tenure_group, clean, encode_binary, fix_total_charges,
)


def make_raw(**overrides):
    """A small raw-like DataFrame with the columns the cleaning steps use."""
    data = {
        "customerID": ["A", "B", "C"],
        "tenure": [0, 5, 60],
        "TotalCharges": [" ", "250.5", "4000"],
        "Partner": ["Yes", "No", "Yes"],
        "Dependents": ["No", "No", "Yes"],
        "PhoneService": ["Yes", "Yes", "No"],
        "PaperlessBilling": ["No", "Yes", "Yes"],
        "Churn": ["No", "Yes", "No"],
    }
    data.update(overrides)
    return pd.DataFrame(data)


# ---------- fix_total_charges ----------

def test_total_charges_becomes_float():
    out = fix_total_charges(make_raw())
    assert out["TotalCharges"].dtype == float


def test_blank_total_charges_with_tenure_zero_becomes_zero():
    out = fix_total_charges(make_raw())
    assert out.loc[0, "TotalCharges"] == 0.0


def test_numeric_total_charges_kept():
    out = fix_total_charges(make_raw())
    assert out.loc[1, "TotalCharges"] == 250.5
    assert out.loc[2, "TotalCharges"] == 4000.0


def test_blank_total_charges_with_positive_tenure_raises():
    raw = make_raw(TotalCharges=["10", " ", "4000"])
    with pytest.raises(ValueError):
        fix_total_charges(raw)


def test_non_numeric_total_charges_raises():
    raw = make_raw(TotalCharges=["10", "abc", "4000"])
    with pytest.raises(ValueError):
        fix_total_charges(raw)


def test_fix_total_charges_does_not_change_input():
    raw = make_raw()
    fix_total_charges(raw)
    assert raw.loc[0, "TotalCharges"] == " "


# ---------- encode_binary ----------

def test_yes_no_mapped_to_one_zero():
    out = encode_binary(make_raw())
    assert out["Churn"].tolist() == [0, 1, 0]
    assert out["Partner"].tolist() == [1, 0, 1]


def test_all_binary_columns_are_integers():
    out = encode_binary(make_raw())
    for column in ["Partner", "Dependents", "PhoneService", "PaperlessBilling", "Churn"]:
        assert set(out[column].unique()) <= {0, 1}
        assert pd.api.types.is_integer_dtype(out[column])


def test_whitespace_around_yes_no_is_ignored():
    out = encode_binary(make_raw(Churn=[" Yes", "No ", "Yes"]))
    assert out["Churn"].tolist() == [1, 0, 1]


def test_unexpected_binary_value_raises():
    with pytest.raises(ValueError):
        encode_binary(make_raw(Churn=["No", "Maybe", "Yes"]))


# ---------- add_tenure_group ----------

@pytest.mark.parametrize("tenure, group", [
    (0, "0-12"), (12, "0-12"), (13, "13-24"), (24, "13-24"),
    (25, "25-48"), (48, "25-48"), (49, "49-72"), (72, "49-72"),
])
def test_tenure_group_edges(tenure, group):
    out = add_tenure_group(pd.DataFrame({"tenure": [tenure]}))
    assert out.loc[0, "tenure_group"] == group


# ---------- clean ----------

def test_clean_keeps_all_rows():
    assert len(clean(make_raw())) == 3


def test_clean_rejects_duplicate_customer_ids():
    with pytest.raises(ValueError):
        clean(make_raw(customerID=["A", "A", "C"]))


def test_clean_output_has_tenure_group_and_numeric_charges():
    out = clean(make_raw())
    assert "tenure_group" in out.columns
    assert out["TotalCharges"].dtype == float
