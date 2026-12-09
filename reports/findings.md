# Findings: Telco Customer Churn

All numbers come from running the scripts in this repository (`reports/*.csv`).
Dataset: 7,043 customers of a fictional telecom company (IBM sample data), of whom
**1,869 (26.5%) churned**, meaning they left within the last month.

## 1. Contract type is the strongest signal

- Month-to-month customers churn at **42.7%**, against 11.3% on one-year and **2.8%** on two-year contracts.
- Month-to-month customers are 55.0% of all customers but **88.6% of all churners**.
- Chi-square test: p < 0.001, Cramér's V = 0.41 (the largest effect of all categorical features).

![Churn by contract](figures/01_churn_by_contract.png)

## 2. The first year is the danger zone

- Customers in their first 12 months churn at **47.4%**; after 4 years (49-72 months) only 9.5%.
- Median tenure is 10 months for churned customers and 38 months for those who stayed
  (Mann-Whitney p < 0.001, rank-biserial r = -0.48).
- Month-to-month customers in their first year: 1,994 customers, **51.4%** churn.

![Churn by tenure](figures/02_churn_by_tenure.png)

## 3. Fiber customers without support leave

- Fiber optic customers churn at **41.9%**, against 19.0% for DSL and 7.4% for customers without internet.
- Among fiber customers, those without tech support churn at **49.4%** (2,230 customers), those with tech support at 22.6%.
- Customers who churned paid more per month: median $79.65 against $64.43 (Mann-Whitney p < 0.001, r = 0.24).

![Churn by internet service](figures/03_churn_by_internet.png)
![Monthly charges](figures/06_monthly_charges.png)

## 4. Payment method and customer profile

- Electronic check users churn at **45.3%** and make up 57.3% of all churners; automatic payments (bank transfer, credit card) churn at 15-17%.
- Senior citizens churn at 41.7% against 23.6% for others.
- Gender has no measurable effect (26.9% vs 26.2%, chi-square p = 0.49), and neither does having a phone line (p = 0.34).

![Churn by payment method](figures/04_churn_by_payment.png)

## 5. Model results

Test set: 1,409 customers (20%, stratified, seed 42), 374 of whom churned.

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.842 | 0.806 | 0.657 | 0.559 | 0.604 |
| **Logistic Regression (balanced)** | **0.842** | 0.738 | 0.504 | **0.783** | 0.614 |
| Random Forest (balanced) | 0.842 | 0.773 | 0.554 | 0.738 | 0.633 |

- All three models rank customers equally well (ROC-AUC 0.842 on test, 0.845-0.846 in 5-fold cross-validation on the training set).
- The **balanced Logistic Regression** is the chosen model: it finds **293 of 374 churners (78.3%)**, at the cost of 288 false alarms. For a retention team, missing a churner usually costs more than an extra call, so recall matters more than accuracy here.
- Without class balancing the model looks better on accuracy (80.6%) but misses 44% of churners.
- Strongest drivers (logistic regression coefficients): longer tenure and a two-year contract lower churn; fiber optic and a month-to-month contract raise it (odds ratio 2.03 and 1.90).

![Confusion matrix](figures/07_confusion_matrix.png)

## Recommendations

1. **Move month-to-month customers to longer contracts.** They are 88.6% of churners. A discount or extra service for switching to a one-year contract targets the group where churn is 42.7% against 11.3%.
2. **Run a first-year onboarding program.** Churn is 47.4% in the first 12 months and 51.4% for month-to-month customers in that period. Check-ins at months 1, 3 and 6, and free tech support for new fiber customers (49.4% churn without support vs 22.6% with it).
3. **Use the model to rank customers each month and push automatic payments.** The balanced model catches 78% of churners; the retention team can call the highest-risk customers first. Moving electronic-check users (45.3% churn) to automatic payment is a cheap action to test.

## Illustrative revenue estimate

**This is an illustration, not a forecast.** Assumptions: lost revenue = the monthly charges of
customers who churned; a retained customer keeps paying the same amount for 12 months; the
retention rates are scenarios, and the cost of the retention offer is not subtracted.

| Group | Churned customers | Monthly revenue lost | Annual revenue kept if 10% retained | if 20% retained |
| --- | --- | --- | --- | --- |
| All churned customers | 1,869 | $139,130.85 (30.5% of monthly revenue) | $166,957.02 | $333,914.04 |
| Month-to-month contract | 1,655 | $120,847.10 | $145,016.52 | $290,033.04 |
| First 12 months | 1,037 | $68,954.25 | $82,745.10 | $165,490.20 |

Example: if a contract-upgrade offer kept 10% of the month-to-month customers who would have
churned, the company would keep about **$145,000 a year** before the cost of the offer.
