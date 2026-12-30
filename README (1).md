# Credit Default Risk Scorecard

Predicts whether a borrower will become 90+ days delinquent within two years, turns the
probability into a credit score and approve / review / reject bands, and estimates expected loss.

**Data:** Kaggle *Give Me Some Credit* (`cs-training.csv`, 150,000 borrowers, 6.7% default).
Download it from Kaggle and place it beside the script. Do not commit it.

    pip install -r requirements.txt
    python credit_scorecard.py --data cs-training.csv --out outputs

## Method
1. Cleaning: codes 96/98 and impossible ages treated as missing; debt ratio dropped where income is missing.
2. Stratified 60/20/20 train/validation/test split.
3. Monotonic binning, Weight of Evidence and Information Value, fitted on train only.
4. Features kept if IV >= 0.02, correlation < 0.7 and the coefficient sign is logical.
5. Logistic regression (scorecard) against XGBoost (challenger, early stopping on validation).
6. Points scaling: 600 points = 50:1 odds, 20 points doubles the odds.
7. Expected loss = PD x LGD x EAD.

## Test results (30,000 borrowers)
| Model | AUC | Gini | KS |
|---|---|---|---|
| Logistic regression (WoE) | 0.858 | 0.716 | 0.558 |
| XGBoost | 0.867 | 0.733 | 0.581 |

| Band | Rule | Share | Actual default rate | Expected loss rate |
|---|---|---|---|---|
| Approve | PD < 5% | 70.5% | 1.8% | 1.5% |
| Review | 5% to 20% | 21.3% | 10.4% | 6.7% |
| Reject | PD >= 20% | 8.2% | 39.0% | 29.3% |

The scorecard is used for decisions because each point is explainable and XGBoost adds only about 0.009 AUC.
SHAP plots in `outputs/` explain the XGBoost model.

## Assumptions and limits
- LGD (75%), EAD (3 x monthly income, capped at 25,000) and the band cut-offs are assumptions; the data has none of them.
- Data is from a 2011 competition, not an Indian loan book.
- No out-of-time validation, reject inference or fairness review. Age is a feature, which a real lender would need to justify.
