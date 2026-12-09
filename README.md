# Telco Customer Churn Analysis

Which telecom customers are about to leave, and why? This project analyzes 7,043 customers of a telecom company, tests which factors are really linked to churn, trains a model that flags at-risk customers, and turns the results into retention recommendations with an illustrative revenue estimate.

## Key findings

- **26.5%** of customers churned (1,869 of 7,043).
- **Contract type matters most:** month-to-month customers churn at 42.7%, two-year customers at 2.8%. Month-to-month customers are 55.0% of customers but 88.6% of churners.
- **The first year is the danger zone:** 47.4% churn in the first 12 months, 9.5% after 4 years. Median tenure is 10 months for churned customers vs 38 for those who stayed.
- **Fiber without tech support:** fiber optic customers churn at 41.9%; without tech support 49.4%, with it 22.6%.
- **Payment method:** electronic check users churn at 45.3% and are 57.3% of all churners.
- **No effect:** gender (p = 0.49) and phone service (p = 0.34).

Full write-up with charts, 3 recommendations and the revenue estimate: [reports/findings.md](reports/findings.md).

![Churn by contract](reports/figures/01_churn_by_contract.png)

## Model

Stratified 80/20 split (seed 42), numeric features scaled, categorical features one-hot encoded. Results on the 1,409-customer test set (374 churners):

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.842 | 0.806 | 0.657 | 0.559 | 0.604 |
| **Logistic Regression (balanced)** | **0.842** | 0.738 | 0.504 | **0.783** | 0.614 |
| Random Forest (balanced) | 0.842 | 0.773 | 0.554 | 0.738 | 0.633 |

5-fold cross-validated ROC-AUC on the training set: 0.845-0.846 for all three models.

The chosen model is the **balanced Logistic Regression**. Only 26.5% of customers churn, so a model can reach high accuracy while missing many churners: the unbalanced version has the best accuracy (80.6%) but finds only 55.9% of churners. The balanced version finds 78.3% (293 of 374) at the cost of more false alarms (288). It is also easy to explain: its strongest drivers are tenure and two-year contracts (lower churn) and fiber optic and month-to-month contracts (higher churn).

## Statistical tests

Each feature is tested against churn (results in `reports/statistical_tests.csv`):

- Categorical features: chi-square test of independence, effect size Cramér's V. Largest: Contract (V = 0.41), tenure group (0.35), OnlineSecurity (0.35), TechSupport (0.34).
- Numeric features: Mann-Whitney U test (the distributions are not normal), effect size rank-biserial r. tenure r = -0.48, TotalCharges r = -0.30, MonthlyCharges r = 0.24.

With 7,043 customers almost every p-value is tiny, so the effect sizes are the better guide to what matters.

## Dataset

IBM Telco Customer Churn sample dataset: 7,043 customers, 21 columns (demographics, services, contract, billing and a Churn flag). The data is fictional, created by IBM for demos.

- Source: [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d) (`data/Telco-Customer-Churn.csv`), license Apache-2.0. The same file is on Kaggle as "Telco Customer Churn" (blastchar).
- The data is not included in this repository.

Cleaning decisions (details in `src/clean_data.py`):

1. `TotalCharges` is text with 11 blank values, all for customers with tenure 0 (not billed yet). They are set to 0 instead of dropping the rows.
2. Yes/No columns and `Churn` become 1/0.
3. "No internet service" / "No phone service" stay as their own category, since they describe real customers rather than missing data.
4. `customerID` is checked for duplicates and never used as a feature.
5. A `tenure_group` column (0-12, 13-24, 25-48, 49-72 months) is added for the analysis.

## Project structure

```
├── src/
│   ├── clean_data.py       # raw CSV -> data/processed/telco_clean.csv
│   ├── model.py            # train/compare models, metrics, drivers, charts
│   └── business_impact.py  # illustrative revenue estimate
├── analysis/
│   └── eda.py              # churn by segment, statistical tests, charts
├── tests/
│   └── test_clean_data.py  # pytest tests for the cleaning functions
├── reports/
│   ├── *.csv               # results
│   ├── figures/            # charts
│   └── findings.md         # findings and recommendations
├── data/                   # not committed
└── requirements.txt
```

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

mkdir -p data/raw
curl -L -o data/raw/Telco-Customer-Churn.csv \
  https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

python src/clean_data.py
python analysis/eda.py
python src/model.py
python src/business_impact.py
pytest -q
```

Everything runs on a CPU in well under a minute.

## Limitations

- The data is a fictional IBM sample and a single snapshot: it shows who churned, not when, so the model cannot say how soon a customer will leave.
- Churn is measured over one month only, and there is no information on retention offers, complaints or customer service contacts, which usually matter a lot.
- The tests show association, not cause. For example, fiber customers may churn because of price or service quality; the data cannot tell which.
- Logistic regression coefficients are conditional on the other features. `TotalCharges` is close to tenure × monthly charges, so the individual coefficients of these three features should not be read alone (for example, `MonthlyCharges` gets a negative coefficient even though churned customers pay more).
- The model uses a 0.5 probability threshold. In practice the threshold should be chosen from the cost of a retention offer and the value of a saved customer.
- The revenue estimate is illustrative: the retention rates are assumptions and the cost of the offers is not included.
