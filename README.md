# CreditGuard – LendingClub Credit Risk Model & Dashboard

An end-to-end credit risk project: probability-of-default models trained on LendingClub loans issued
2007–2018, compared across three algorithms, explained with SHAP, turned into risk tiers, served through
a FastAPI endpoint and shown in a React dashboard.

**Live dashboard:** https://guntej-khurana2923.github.io/Credit-Risk-Prediction/ (scores applicants
directly in your browser; nothing to install).

![Model performance page](docs/model-performance.png)

## Results

Random sample of **100,000 finished loans** (fully paid or defaulted) out of 1,369,566 in LendingClub's
2007–2018 accepted-loans file. Default rate 21.2%. Stratified 80/20 split, so all metrics below are on
**20,000 held-out loans**. Recall, precision and accuracy use a 0.5 threshold.

| Feature set | Model | ROC-AUC | PR-AUC | KS | Recall (defaults) | Precision (defaults) |
|---|---|---|---|---|---|---|
| Full (incl. interest rate & grade) | Logistic Regression | 0.710 | 0.388 | 0.304 | 66.5% | 32.9% |
| | Random Forest | 0.708 | 0.384 | 0.301 | 59.9% | 34.8% |
| | **XGBoost** | **0.711** | **0.392** | **0.305** | 65.1% | 33.6% |
| Borrower-only | Logistic Regression | 0.694 | 0.373 | 0.285 | 63.7% | 32.6% |
| | Random Forest | 0.692 | 0.368 | 0.283 | 53.8% | 34.4% |
| | **XGBoost** (served) | **0.697** | **0.378** | **0.293** | 62.2% | 33.0% |

**What the numbers say**

- **The three algorithms land within 0.005 AUC of each other.** The signal is in the features, not the
  algorithm, so a simple logistic regression is a defensible production choice.
- **LendingClub's own pricing adds about 0.014 AUC.** Interest rate and grade are known at origination, so
  they are not leakage, but they already encode LendingClub's internal scorecard. The dashboard scores with
  the **borrower-only** model, since a lender's rate is an output of its risk view, not an input to it.
- **Top SHAP drivers:** interest rate, debt-to-income, loan term (60 vs 36 months), home ownership and FICO.
  Without the pricing fields, loan term and FICO lead.
- **Accuracy (≈65%) is below the 79% from predicting "no default" for everyone.** That is deliberate:
  class weighting (`scale_pos_weight` 3.72) trades accuracy for catching about 62–65% of defaults.

**Risk tiers** (borrower-only XGBoost, quintile cut-offs set on training scores, applied to test loans):

| Tier | Very low | Low | Medium | High | Very high |
|---|---|---|---|---|---|
| Observed default rate | 7.7% | 13.6% | 19.2% | 26.4% | 39.8% |

Declining only the "Very high" tier would approve 80.2% of applicants, cut the default rate from 21.2% to
16.6% and avoid 37.1% of all defaults. This is illustrative: it ignores interest income and loss severity.

## Method

1. **Target:** charged off, defaulted or 31–120 days late = 1; fully paid = 0. Loans still running
   (Current, In Grace Period, 16–30 days late) are dropped.
2. **Leakage control:** only fields known when the loan is issued are used. Payments received,
   recoveries, settlement and hardship fields, and later FICO pulls are never selected.
3. **Features:** loan amount, term, annual income, DTI, FICO, inquiries, delinquencies, public records,
   open/total credit lines, revolving balance and utilization, employment length, home ownership,
   verification status, purpose, state, application type (+ interest rate, grade, sub-grade in the full set).
4. **Preprocessing:** median/mode imputation, one-hot encoding (dense, because XGBoost reads zeros in a
   sparse matrix as missing values), scaling for logistic regression only.
5. **Models:** class-weighted Logistic Regression, Random Forest (300 trees) and XGBoost (100 trees, depth 5,
   learning rate 0.1), all on the same split.
6. **Explainability:** SHAP TreeExplainer on XGBoost; one-hot columns are summed back to their original
   feature before ranking.

### Reproducing the original notebook

This started as an exploratory notebook that used the **first 100,000 rows** of the file. Running the same
setup here reproduces it: 88,333 finished loans, 20.43% default rate, XGBoost ROC-AUC **0.736**. Those rows
only cover loans issued **October–December 2015**, so this version samples randomly across all years
instead. The lower AUC (0.711) reflects a harder, more representative test, not a worse model.

## Project structure

```
pipeline/train.py      data prep, model comparison, SHAP, risk tiers, JSON export
pipeline/export_browser_model.py   exports the served model's trees for in-browser scoring
api/main.py            FastAPI: /score, /metrics, /insights, /health
web/src/model.js       in-browser scoring + exact TreeSHAP (matches XGBoost to < 1e-6)
artifacts/             trained model + metrics.json + insights.json
web/                   React (Vite + Tailwind + Recharts) dashboard
docs/                  screenshots
```

## Run it locally

```bash
# 1. Python environment
pip install -r requirements.txt

# 2. Data: download accepted_2007_to_2018Q4.csv.gz from Kaggle
#    (wordsforthewise/lending-club) into data/, then train (~1 minute)
python pipeline/train.py --data data/accepted_2007_to_2018Q4.csv.gz --sample 100000

# 3. Scoring API
uvicorn api.main:app --port 8000

# 4. Dashboard (new terminal)
cd web && npm install && npm run dev
```

The trained model and metrics are committed, so steps 3 and 4 work without retraining.

### How the live dashboard scores applicants

The training script exports the served XGBoost model (all 100 trees plus the preprocessing) to
`web/public/data/model.json`. `web/src/model.js` rebuilds the input features, sums the trees and computes
exact TreeSHAP values in JavaScript. On 25 reference applicants scored in Python, the browser version
matches XGBoost's probabilities and SHAP values to within 1e-6 and assigns the same risk tier every time.
So the hosted site needs no server.

### Deploy

- **Dashboard:** `.github/workflows/pages.yml` builds `web/` and publishes it to GitHub Pages on every push
  to `main` (Settings → Pages → Source: "GitHub Actions").
- **API (optional):** the FastAPI service is for programmatic access. `render.yaml` deploys it to Render's
  free tier; the dashboard does not depend on it.

## Limitations

- The train/test split is random, not out-of-time; a production model would be validated on later vintages.
- Loans issued 2016–2018 are under-represented among finished loans, because many were still running
  when the data was published.
- Class weighting inflates raw probabilities. Tiers rank risk well, but the percentage is not a calibrated PD.
- The cut-off example ignores interest income and loss given default.

## Data

LendingClub accepted-loans data, 2007–2018Q4, as published on Kaggle. Raw data is not included in this
repository. Built for learning purposes; not a lending tool.

---
Guntej Singh Khurana · [LinkedIn](https://www.linkedin.com/in/guntej-singh-khurana)
