# Credit Risk Modeling — Predicting Loan Default
 The goal is to predict whether a loan applicant is likely to **default** (not repay), so a lender
can make a smarter approve/reject decision instead of guessing.

I built the whole thing around the **data science lifecycle** we were taught during
the internship, and stuck to the tools we actually covered — Python, Pandas, NumPy,
Matplotlib, Seaborn and Scikit-learn — so I can explain every part of it.

---

## The problem

Banks make money by lending and lose money when borrowers default. If you can
estimate the *probability* that someone won't pay a loan back, you can flag the risky
applications before approving them. That's what this model does: it looks at an
applicant's details and predicts **Risk** or **No Risk**.

## The data

A real credit-risk dataset from IBM's public `watson-machine-learning-samples`
repository — **5,000 borrowers, 20 features**. Each row is one loan applicant, with
things like loan amount, duration, credit history, savings, employment and housing,
plus a `Risk` label. About **33% of the loans defaulted**, so it's a mildly imbalanced
problem.

## What I did (following the lifecycle)

1. **Cleaning** — encoded the target to 0/1, checked for missing values and
   duplicates, and **dropped `Sex` and `ForeignWorker`** because making lending
   decisions based on gender or nationality is discriminatory and not something the
   model should learn.
2. **EDA** — looked at what separates defaulters from non-defaulters. Credit history
   and checking-account status turned out to be strong signals; bigger and longer
   loans were slightly riskier.
3. **Feature engineering** — built a few affordability ratios
   (`monthly_installment_est`, `credit_per_account`, `loan_to_age`) as proxies for
   credit utilization, since the dataset didn't have real balance/limit columns.
4. **Modelling** — trained three models we studied (Logistic Regression, Decision
   Tree, Random Forest), using `class_weight='balanced'` to handle the imbalance.
5. **Evaluation** — compared them on accuracy, precision, recall, F1 and ROC-AUC, with
   5-fold cross-validation.

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC |
|-------|:--------:|:---------:|:------:|:--:|:-------:|:----------:|
| **Logistic Regression** | 0.751 | 0.598 | **0.775** | **0.675** | **0.864** | **0.856** |
| Decision Tree | 0.720 | 0.573 | 0.638 | 0.603 | 0.792 | 0.799 |
| Random Forest | **0.767** | **0.645** | 0.674 | 0.659 | 0.845 | 0.840 |

**Logistic Regression came out best** — highest AUC and the best recall, meaning it
catches the most actual defaulters. Nice outcome, because it's also the most
explainable model of the three. For a credit decision, being able to justify *why*
someone was flagged matters as much as the accuracy.

### A few of the plots

![Default rate by key features](results/03_eda_key_features.png)

![ROC curves](results/04_roc_curves.png)

![Feature importance](results/06_feature_importance.png)

## Repo structure

```
credit-risk-modeling/
├── credit_risk_modeling.ipynb   # the full project, start to finish
├── data/
│   └── credit_risk.csv          # the dataset
├── results/                     # saved plots + metrics table
├── requirements.txt
└── README.md
```

## How to run it

```bash
pip install -r requirements.txt
jupyter notebook credit_risk_modeling.ipynb
```

Then run the cells top to bottom.

## Honest limitations

- The dataset is medium-sized and a bit cleaner than messy real-world bank data.
- The "utilization" features are proxies, since the true balance/limit columns
  weren't in the data.
- I deliberately kept to the models we studied — a boosting model like LightGBM or
  XGBoost might do slightly better, and that'd be the natural next thing to try.

---


