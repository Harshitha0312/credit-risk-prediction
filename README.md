# Credit Risk Prediction — Explainable Loan Default Model

Predicting whether a loan applicant is likely to default, and explaining **why** — because in lending, a model that can't justify its decision isn't good enough to use.

🔗 **Live demo:** *(add your Streamlit Cloud link here after deploying)*
📓 **Full analysis notebook:** [`notebooks/01_credit_risk_analysis.ipynb`](notebooks/01_credit_risk_analysis.ipynb)

---

## Why this project

Lending decisions directly affect people's lives — and in most countries, regulations require lenders to explain *why* someone was denied credit, not just deliver a yes/no. This project builds a credit risk model that:

- Predicts default probability for a loan applicant
- Explains each prediction with **SHAP values** — the specific factors that pushed the decision
- Uses a **cost-sensitive decision threshold** instead of the default 0.5, since missing an actual defaulter is more expensive to a lender than a false alarm
- Includes a basic **fairness check** across sex and age groups — a step most similar projects skip

## Dataset

[German Credit Data](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) (Prof. Hans Hofmann, UCI/Statlog) — 1,000 loan applicants, 20 features (checking account status, credit history, loan purpose, savings, employment, demographics, etc.), labeled good/bad credit risk. Categorical codes were decoded into readable labels (see `data/german_credit_clean.csv`).

## Key findings

- **~30% default rate** in the data — meaningfully imbalanced, so accuracy alone is a misleading metric.
- **Checking account status is the strongest single signal** — but counter-intuitively, applicants with *no* checking account default *less* often (~11%) than those with a negative balance (~49%). This likely reflects a mix of applicant types in the data rather than a simple "no account = risky" rule, and it's exactly the kind of pattern worth digging into before trusting a model blindly.
- Credit history, loan duration, and credit amount are also strong predictors — all consistent with how a human loan officer would reason.

![Default rate by checking account status](notebooks/figs_02_checking.png)

## Modeling

Three models were compared: Logistic Regression, Random Forest, and XGBoost.

| Model | ROC-AUC | Recall (default class) | Precision (default class) |
|---|---|---|---|
| Logistic Regression | 0.808 | 0.787 | 0.557 |
| Random Forest | 0.804 | 0.427 | 0.681 |
| **XGBoost** | **0.812** | 0.627 | 0.560 |

XGBoost was selected for the small AUC edge, then tuned with a **cost-sensitive threshold** (missing a defaulter weighted 3x costlier than a false alarm) rather than the default 0.5 cutoff. This moved the decision threshold to **0.356**, flagging 42.8% of applicants as high-risk against a true default rate of 30% — catching 76% of actual defaulters, up from ~50% at the default threshold.

*Note: an earlier, more aggressive cost ratio (5:1) pushed the threshold so low it flagged 74% of all applicants — technically "cost-optimal" but not a usable lending policy. The final 3:1 ratio was chosen deliberately to keep the flagged rate realistic. This kind of check matters — a cost-sensitive threshold can look mathematically correct while being practically useless.*

## Explainability (SHAP)

Every prediction comes with an explanation, not just a score.

![SHAP summary plot](notebooks/figs_08_shap_summary.png)

The Streamlit app shows this per-applicant — e.g. *"flagged mainly due to short loan duration and high credit amount, not applicant demographics."*

## Fairness check

A basic check compares predicted default rates across sex and age groups against actual historical rates, to catch cases where the model might be systematically over- or under-flagging a group. This is a first pass, not a full audit — see the notebook for details and limitations.

## Project structure

```
credit-risk-project/
├── data/
│   ├── german_credit_raw.csv       # original coded data
│   └── german_credit_clean.csv     # decoded, human-readable
├── notebooks/
│   ├── 01_credit_risk_analysis.ipynb   # full EDA + modeling + SHAP + fairness
│   └── figs_*.png                      # exported charts
├── app/
│   ├── streamlit_app.py            # interactive prediction app
│   ├── credit_model.pkl            # trained pipeline
│   ├── best_threshold.pkl
│   └── feature_columns.pkl
├── requirements.txt
└── README.md
```

## Running it locally

```bash
git clone <your-repo-url>
cd credit-risk-project
pip install -r requirements.txt

# Run the notebook
jupyter notebook notebooks/01_credit_risk_analysis.ipynb

# Run the app
cd app
streamlit run streamlit_app.py
```

## Limitations & honest caveats

- Trained on a small (1,000-row), decades-old public dataset — not representative of any current lending market.
- The fairness check is a first pass (rate comparison), not a rigorous audit (e.g. no equalized-odds analysis).
- This is a portfolio/educational project and is **not** suitable for real lending decisions.

## Tech stack

Python · pandas · scikit-learn · XGBoost · SHAP · Streamlit · matplotlib/seaborn
