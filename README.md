# Credit Risk Prediction (LendingClub)

I built this to predict which LendingClub loans default, explain each prediction, and put the model in
a dashboard that anyone can try.

**Live dashboard:** https://guntej-khurana2923.github.io/Credit-Risk-Prediction/

![Model performance page](docs/model-performance.png)

## What's in it

- Default prediction on 100,000 LendingClub loans issued between 2007 and 2018
- Logistic Regression, Random Forest and XGBoost compared on the same train/test split
- SHAP explanations for the model overall and for each applicant
- Five risk tiers and a simple approval cut-off analysis
- A FastAPI scoring service
- A React dashboard that runs the model in the browser, so it needs no server

## Results

I sampled 100,000 finished loans (paid off or defaulted) at random from the 1.37 million in
LendingClub's 2007–2018 file. 21.2% of them defaulted. All numbers below are on a held-out test set
of 20,000 loans. Recall and precision use a 0.5 threshold.

| Features | Model | ROC-AUC | PR-AUC | KS | Recall | Precision |
|---|---|---|---|---|---|---|
| All, incl. interest rate and grade | Logistic Regression | 0.710 | 0.388 | 0.304 | 66.5% | 32.9% |
| | Random Forest | 0.708 | 0.384 | 0.301 | 59.9% | 34.8% |
| | XGBoost | 0.711 | 0.392 | 0.305 | 65.1% | 33.6% |
| Borrower data only | Logistic Regression | 0.694 | 0.373 | 0.285 | 63.7% | 32.6% |
| | Random Forest | 0.692 | 0.368 | 0.283 | 53.8% | 34.4% |
| | XGBoost (used in the dashboard) | 0.697 | 0.378 | 0.293 | 62.2% | 33.0% |

A few things I took from this:

- The three algorithms finish within 0.005 AUC of each other. The data limits performance more than
  the choice of model does.
- LendingClub's interest rate and grade are known when the loan is issued, so they aren't leakage.
  But they are LendingClub's own risk assessment, so I also trained without them. That only costs
  0.014 AUC, which means most of the signal comes from the borrower's data. The dashboard uses this
  borrower-only model.
- The biggest SHAP drivers are interest rate, debt-to-income, loan term, home ownership and FICO.
  Without interest rate and grade, loan term and FICO move to the top.
- Accuracy is about 65%, lower than the 79% you would get by predicting "no default" for everyone.
  That is on purpose: I weighted the classes (`scale_pos_weight` 3.72) so the model catches around
  two thirds of defaults instead of none.

Risk tiers from the borrower-only XGBoost model (cut-offs set on the training scores, applied to the
test loans):

| Tier | Very low | Low | Medium | High | Very high |
|---|---|---|---|---|---|
| Default rate | 7.7% | 13.6% | 19.2% | 26.4% | 39.8% |

If a lender declined only the "Very high" tier, it would still approve 80.2% of applicants, the
default rate would drop from 21.2% to 16.6%, and 37.1% of all defaults would be avoided. This
ignores interest income and loss severity, so treat it as an illustration, not a lending policy.

## How it works

1. **Target.** Charged off, defaulted, or 31–120 days late = 1. Fully paid = 0. Loans still running
   are dropped because their outcome isn't known yet.
2. **No leakage.** Only fields available when someone applies are used. Payments, recoveries,
   settlements and later FICO pulls are left out.
3. **Features.** Loan amount, term, income, DTI, FICO, inquiries, delinquencies, public records,
   credit lines, revolving balance and utilization, employment length, home ownership, income
   verification, purpose, state and application type. The full model also gets interest rate,
   grade and sub-grade.
4. **Preprocessing.** Median or most-frequent imputation and one-hot encoding, inside a
   scikit-learn pipeline. Scaling for Logistic Regression only. The one-hot output is dense on
   purpose, because XGBoost treats zeros in a sparse matrix as missing values.
5. **Models.** Class-weighted Logistic Regression, Random Forest (300 trees) and XGBoost (100 trees,
   depth 5, learning rate 0.1), all trained on the same stratified 80/20 split.
6. **Explanations.** TreeSHAP on XGBoost. The one-hot columns are added back together so each
   original feature, like state, gets one value.

### The dashboard runs the model in your browser

GitHub Pages can only serve static files, so instead of calling a server, the dashboard downloads
the model itself. `pipeline/export_browser_model.py` writes the 100 XGBoost trees and the
preprocessing to `web/public/data/model.json` (293 KB). `web/src/model.js` rebuilds the inputs, adds
up the trees and computes exact TreeSHAP values in JavaScript, which takes about 4 ms per applicant.

To check it, `web/scripts/check-model.mjs` scores 25 reference applicants and compares them with
Python. Probabilities and SHAP values match to within 1e-6, and the risk tier is the same in all 25.

### Where this started

The first version was a notebook that used the first 100,000 rows of the file. Running that setup
again gives the same 88,333 loans, a 20.43% default rate and an AUC of 0.736. Those rows turned out
to be only loans issued in October–December 2015, so this version samples across all years. The
lower AUC (0.711) comes from a harder and more representative test, not a worse model.

## Project layout

```
pipeline/train.py                   data prep, model comparison, SHAP, risk tiers, JSON export
pipeline/export_browser_model.py    exports the served model for in-browser scoring
api/main.py                         FastAPI service: /score, /metrics, /insights, /health
artifacts/                          trained model, metrics.json, insights.json
web/                                React dashboard (Vite, Tailwind, Recharts)
web/src/model.js                    in-browser scoring and TreeSHAP
web/scripts/check-model.mjs         checks the browser model against Python
docs/                               screenshots
```

## Running it yourself

```bash
pip install -r requirements.txt

# Download accepted_2007_to_2018Q4.csv.gz from Kaggle (wordsforthewise/lending-club)
# into data/, then train. Takes about a minute.
python pipeline/train.py --data data/accepted_2007_to_2018Q4.csv.gz --sample 100000

# Dashboard
cd web && npm install && npm run dev

# Optional: the API
uvicorn api.main:app --port 8000
```

The trained model and results are already in the repo, so the dashboard and the API work without
retraining.

Every push to `main` rebuilds the dashboard and publishes it to GitHub Pages through
`.github/workflows/pages.yml`. `render.yaml` can deploy the API to Render if you want it online,
but the dashboard doesn't depend on it.

## Limitations

- The test split is random, not out-of-time. A lender would validate on newer loans than it trained on.
- Loans from 2016–2018 are under-represented among finished loans, because many were still being
  repaid when the data was published.
- Class weighting inflates the raw probabilities. The tiers rank risk well, but the percentage isn't
  a calibrated probability of default.
- The cut-off example leaves out interest income and loss given default.

Things I'd add next: out-of-time validation, probability calibration, a profit-based cut-off and
hyperparameter tuning with cross-validation.

## Data

LendingClub accepted loans, 2007–2018Q4, from Kaggle. The raw data isn't in this repo because of
its size. This is a learning project, not a lending tool.

---
Guntej Singh Khurana · [LinkedIn](https://www.linkedin.com/in/guntej-singh-khurana)
