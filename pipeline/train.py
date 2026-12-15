"""
Credit risk training pipeline for LendingClub loan data.

Reproduces the original exploratory notebook (target definition, leakage
removal, stratified 80/20 split, class-weighted XGBoost) and extends it with:
  * Logistic Regression and Random Forest baselines on the same split
  * a "borrower-only" feature set that excludes LendingClub's own pricing
    (int_rate, grade, sub_grade) to show how much signal comes from the
    applicant's data alone
  * SHAP explanations aggregated back to the original (pre-encoding) features
  * score-based risk tiers and an illustrative approval cut-off
  * JSON exports consumed by the API and the React dashboard

Usage:
    python pipeline/train.py --data data/lc_100k.csv.gz --out artifacts
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42

# --- Target definition (same as the original notebook) ----------------------
DEFAULT_STATUSES = [
    "Charged Off",
    "Default",
    "Does not meet the credit policy. Status:Charged Off",
    "Late (31-120 days)",
]
PAID_STATUSES = ["Fully Paid", "Does not meet the credit policy. Status:Fully Paid"]

# --- Feature sets -------------------------------------------------------------
# Every feature below is known when the loan is issued. Fields that are only
# populated after funding (payments received, recoveries, settlements,
# hardship plans, last FICO pull, ...) are never selected, so they cannot leak.
NUMERIC_BORROWER = [
    "loan_amnt",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "fico_range_low",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "emp_length_yrs",
]
CATEGORICAL_BORROWER = [
    "term",
    "home_ownership",
    "verification_status",
    "purpose",
    "addr_state",
    "application_type",
]
# LendingClub's own risk pricing. Known at origination (so not leakage), but it
# already encodes LendingClub's internal scorecard.
LC_PRICING_NUMERIC = ["int_rate"]
LC_PRICING_CATEGORICAL = ["grade", "sub_grade"]

FEATURE_SETS = {
    "full": {
        "label": "Full (incl. LendingClub interest rate & grade)",
        "numeric": NUMERIC_BORROWER + LC_PRICING_NUMERIC,
        "categorical": CATEGORICAL_BORROWER + LC_PRICING_CATEGORICAL,
    },
    "borrower": {
        "label": "Borrower-only (excl. interest rate & grade)",
        "numeric": NUMERIC_BORROWER,
        "categorical": CATEGORICAL_BORROWER,
    },
}

READABLE = {
    "loan_amnt": "Loan amount",
    "annual_inc": "Annual income",
    "dti": "Debt-to-income",
    "delinq_2yrs": "Delinquencies (2 yrs)",
    "fico_range_low": "FICO score",
    "inq_last_6mths": "Credit inquiries (6 mo)",
    "open_acc": "Open credit lines",
    "pub_rec": "Public records",
    "revol_bal": "Revolving balance",
    "revol_util": "Revolving utilization",
    "total_acc": "Total credit lines",
    "emp_length_yrs": "Employment length",
    "term": "Loan term",
    "home_ownership": "Home ownership",
    "verification_status": "Income verification",
    "purpose": "Loan purpose",
    "addr_state": "State",
    "application_type": "Application type",
    "int_rate": "Interest rate",
    "grade": "LC grade",
    "sub_grade": "LC sub-grade",
}


# =============================================================================
# Data preparation
# =============================================================================
def parse_emp_length(s: pd.Series) -> pd.Series:
    """'10+ years' -> 10, '< 1 year' -> 0, '3 years' -> 3, missing -> NaN."""
    s = s.astype("string").str.strip()
    out = s.str.extract(r"(\d+)")[0].astype(float)
    out[s.str.startswith("<", na=False)] = 0.0
    return out


NEEDED_RAW = set(
    NUMERIC_BORROWER + CATEGORICAL_BORROWER + LC_PRICING_NUMERIC + LC_PRICING_CATEGORICAL
    + ["loan_status", "emp_length", "issue_d"]
) - {"emp_length_yrs"}


def load_and_prepare(path: str, sample: int | None = None) -> tuple[pd.DataFrame, dict]:
    header = pd.read_csv(path, nrows=0).columns
    usecols = [c for c in header if c in NEEDED_RAW]
    # Read in chunks and keep only resolved loans, so multi-GB exports fit in memory.
    status_counts = pd.Series(dtype=float)
    keep, n_rows = [], 0
    text_cols = [c for c in usecols if c in CATEGORICAL_BORROWER + LC_PRICING_CATEGORICAL
                 + ["loan_status", "emp_length", "issue_d"]]
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=200_000, low_memory=False,
                             dtype={c: "category" for c in text_cols}):
        n_rows += len(chunk)
        status = chunk["loan_status"].astype(str)
        status_counts = status_counts.add(status.value_counts(), fill_value=0)
        keep.append(chunk[status.isin(DEFAULT_STATUSES + PAID_STATUSES)])
    raw = pd.concat(keep, ignore_index=True)
    for c in text_cols:
        raw[c] = raw[c].astype(str).replace("nan", np.nan)
    log = {
        "source_file": Path(path).name,
        "raw_rows": int(n_rows),
        "missing_features": sorted(NEEDED_RAW - set(header)),
    }

    df = raw.copy()
    df["is_default"] = np.nan
    df.loc[df["loan_status"].isin(DEFAULT_STATUSES), "is_default"] = 1
    df.loc[df["loan_status"].isin(PAID_STATUSES), "is_default"] = 0
    log["status_mix_pct"] = (status_counts / n_rows * 100).round(2).sort_values(ascending=False).to_dict()
    df = df.dropna(subset=["is_default"]).copy()
    df["is_default"] = df["is_default"].astype(int)
    log["resolved_rows_available"] = int(len(df))
    log["dropped_unresolved"] = log["raw_rows"] - log["resolved_rows_available"]
    if sample and sample < len(df):
        # Random sample of resolved loans (not the first N rows of the file).
        df = df.sample(n=sample, random_state=RANDOM_STATE).copy()
    log["resolved_rows"] = int(len(df))
    log["sampled"] = bool(sample and log["resolved_rows"] < log["resolved_rows_available"])

    for col in ["int_rate", "revol_util"]:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.strip().str.rstrip("%").astype(float)
    df["term"] = df["term"].astype(str).str.strip()
    df["emp_length_yrs"] = parse_emp_length(df["emp_length"])
    if "issue_d" in df.columns:
        issued = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
        log["issue_date_range"] = [
            str(issued.min().date()) if issued.notna().any() else None,
            str(issued.max().date()) if issued.notna().any() else None,
        ]
    log["default_rate"] = float(df["is_default"].mean())
    return df, log


def make_preprocessor(numeric, categorical, scale: bool) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), numeric),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            # Dense output on purpose: XGBoost treats zeros in a sparse
                            # matrix as missing values, which corrupts one-hot columns and
                            # genuine zero counts (e.g. 0 delinquencies).
                            OneHotEncoder(handle_unknown="ignore", min_frequency=20,
                                          sparse_output=False),
                        ),
                    ]
                ),
                categorical,
            ),
        ],
        verbose_feature_names_out=True,
    )


def make_models(scale_pos_weight: float, numeric, categorical) -> dict:
    return {
        "logistic_regression": Pipeline(
            [
                ("prep", make_preprocessor(numeric, categorical, scale=True)),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced", max_iter=2000, C=1.0
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("prep", make_preprocessor(numeric, categorical, scale=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=20,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        # Same hyper-parameters as the original notebook.
        "xgboost": Pipeline(
            [
                ("prep", make_preprocessor(numeric, categorical, scale=False)),
                (
                    "clf",
                    xgb.XGBClassifier(
                        objective="binary:logistic",
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="logloss",
                        n_estimators=100,
                        max_depth=5,
                        learning_rate=0.1,
                        # Fixed intercept (log-odds 0). XGBoost 3 otherwise estimates one,
                        # which SHAP's tree explainer does not read correctly.
                        base_score=0.5,
                        random_state=RANDOM_STATE,
                        n_jobs=2,
                    ),
                ),
            ]
        ),
    }


MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


# =============================================================================
# Evaluation helpers
# =============================================================================
def ks_statistic(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def evaluate(y, p, threshold=0.5) -> dict:
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "ks": ks_statistic(y, p),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float((tp + tn) / len(y)),
        "precision_default": float(precision_score(y, pred, zero_division=0)),
        "recall_default": float(recall_score(y, pred)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def roc_points(y, p, n=60) -> list:
    fpr, tpr, _ = roc_curve(y, p)
    idx = np.unique(np.linspace(0, len(fpr) - 1, n).astype(int))
    return [{"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)} for i in idx]


def raw_feature_of(encoded_name: str, numeric, categorical) -> str:
    """Map 'cat__purpose_small_business' -> 'purpose', 'num__dti' -> 'dti'."""
    name = encoded_name.split("__", 1)[1]
    if name in numeric:
        return name
    for c in sorted(categorical, key=len, reverse=True):
        if name.startswith(c + "_"):
            return c
    return name


# =============================================================================
# Exploratory insights for the dashboard
# =============================================================================
def rate_by(df, col, order=None, min_count=100) -> list:
    g = df.groupby(col)["is_default"].agg(["mean", "count"]).reset_index()
    g = g[g["count"] >= min_count]
    if order is not None:
        g[col] = pd.Categorical(g[col], categories=order, ordered=True)
        g = g.sort_values(col)
    else:
        g = g.sort_values("mean", ascending=False)
    return [
        {"name": str(r[col]), "default_rate": round(float(r["mean"]) * 100, 2), "loans": int(r["count"])}
        for _, r in g.iterrows()
    ]


def binned(df, col, bins, labels) -> list:
    b = pd.cut(df[col], bins=bins, labels=labels, include_lowest=True)
    g = df.groupby(b, observed=False)["is_default"].agg(["sum", "count"])
    return [
        {
            "name": str(k),
            "paid": int(v["count"] - v["sum"]),
            "defaulted": int(v["sum"]),
            "default_rate": round(float(v["sum"] / v["count"]) * 100, 2) if v["count"] else None,
        }
        for k, v in g.iterrows()
    ]


def build_insights(df: pd.DataFrame) -> dict:
    emp_order = [f"{i}" for i in range(0, 11)]
    emp = df.assign(emp=df["emp_length_yrs"].map(lambda x: None if pd.isna(x) else str(int(x))))
    emp_rates = rate_by(emp.dropna(subset=["emp"]), "emp", order=emp_order)
    for r in emp_rates:
        r["name"] = {"0": "< 1 yr", "1": "1 yr", "10": "10+ yrs"}.get(r["name"], f"{r['name']} yrs")

    numeric_for_corr = [c for c in NUMERIC_BORROWER + ["int_rate"] if c in df.columns]
    corr = (
        df[numeric_for_corr + ["is_default"]]
        .corr(numeric_only=True)["is_default"]
        .drop("is_default")
        .sort_values(key=np.abs, ascending=False)
    )

    return {
        "kpis": {
            "loans": int(len(df)),
            "default_rate": round(float(df["is_default"].mean()) * 100, 2),
            "avg_loan_amount": round(float(df["loan_amnt"].mean())),
            "avg_fico": round(float(df["fico_range_low"].mean())) if "fico_range_low" in df else None,
        },
        "by_grade": rate_by(df, "grade", order=list("ABCDEFG")),
        "by_term": rate_by(df, "term"),
        "by_purpose": rate_by(df, "purpose"),
        "by_home_ownership": rate_by(df, "home_ownership"),
        "by_emp_length": emp_rates,
        "distributions": {
            **({"fico_range_low": binned(df, "fico_range_low", [0, 659, 679, 699, 719, 749, 900],
                                         ["<660", "660-679", "680-699", "700-719", "720-749", "750+"])}
               if "fico_range_low" in df else {}),
            "int_rate": binned(df, "int_rate", [0, 8, 12, 16, 20, 25, 100],
                               ["<8%", "8-12%", "12-16%", "16-20%", "20-25%", "25%+"]),
            "dti": binned(df, "dti", [-1, 10, 20, 30, 40, 1000],
                          ["0-10", "10-20", "20-30", "30-40", "40+"]),
            "revol_util": binned(df, "revol_util", [-1, 20, 40, 60, 80, 1000],
                                 ["0-20%", "20-40%", "40-60%", "60-80%", "80%+"]),
            "inq_last_6mths": binned(df, "inq_last_6mths", [-1, 0, 1, 2, 3, 100],
                                     ["0", "1", "2", "3", "4+"]),
        },
        "correlation_with_default": [
            {"feature": READABLE.get(k, k), "corr": round(float(v), 3)} for k, v in corr.items()
        ],
    }


# =============================================================================
# Main
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--sample", type=int, default=None,
                    help="Randomly sample this many resolved loans (default: use all)")
    ap.add_argument(
        "--web-data",
        default="web/public/data",
        help="Also copy metrics.json and insights.json here for the dashboard ('' to skip)",
    )
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df, data_log = load_and_prepare(args.data, args.sample)
    print(f"Resolved loans used: {data_log['resolved_rows']:,} of {data_log['resolved_rows_available']:,}  "
          f"default rate: {data_log['default_rate']:.2%}")
    if data_log["missing_features"]:
        print(f"Not in this file (skipped): {data_log['missing_features']}")

    # Keep only features this file actually has (e.g. some LendingClub exports omit FICO).
    for fs in FEATURE_SETS.values():
        fs["numeric"] = [c for c in fs["numeric"] if c in df.columns]
        fs["categorical"] = [c for c in fs["categorical"] if c in df.columns]

    all_cols = sorted(set(FEATURE_SETS["full"]["numeric"] + FEATURE_SETS["full"]["categorical"]))
    X = df[all_cols]
    y = df["is_default"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    spw = float((y_train == 0).sum() / (y_train == 1).sum())
    print(f"Train {len(X_train):,} / Test {len(X_test):,}  scale_pos_weight={spw:.2f}")

    results = {}
    fitted = {}
    test_scores = {}
    for fs_key, fs in FEATURE_SETS.items():
        results[fs_key] = {"label": fs["label"], "models": {}}
        cols = fs["numeric"] + fs["categorical"]
        for m_key, model in make_models(spw, fs["numeric"], fs["categorical"]).items():
            model.fit(X_train[cols], y_train)
            p = model.predict_proba(X_test[cols])[:, 1]
            metrics = evaluate(y_test, p)
            metrics["roc_curve"] = roc_points(y_test, p)
            metrics["label"] = MODEL_LABELS[m_key]
            results[fs_key]["models"][m_key] = metrics
            fitted[(fs_key, m_key)] = model
            test_scores[(fs_key, m_key)] = p
            print(f"  [{fs_key:8s}] {MODEL_LABELS[m_key]:20s} AUC={metrics['roc_auc']:.4f} "
                  f"PR-AUC={metrics['pr_auc']:.4f} recall={metrics['recall_default']:.3f} "
                  f"precision={metrics['precision_default']:.3f}")

    # --- The model served by the API: borrower-only XGBoost ------------------
    serve_key = ("borrower", "xgboost")
    serve_model = fitted[serve_key]
    fs = FEATURE_SETS["borrower"]
    serve_cols = fs["numeric"] + fs["categorical"]

    # --- SHAP (global, aggregated to raw features) -----------------------------
    shap_summary = {}
    for fs_key in FEATURE_SETS:
        model = fitted[(fs_key, "xgboost")]
        fset = FEATURE_SETS[fs_key]
        cols = fset["numeric"] + fset["categorical"]
        sample = X_test[cols].sample(n=min(5000, len(X_test)), random_state=RANDOM_STATE)
        Xt = model.named_steps["prep"].transform(sample)
        Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt
        explainer = shap.TreeExplainer(model.named_steps["clf"])
        sv = explainer.shap_values(Xt)
        names = model.named_steps["prep"].get_feature_names_out()
        agg = {}
        for j, nm in enumerate(names):
            raw = raw_feature_of(nm, fset["numeric"], fset["categorical"])
            # Sum signed contributions of a feature's one-hot columns per row first,
            # then take |.|; summing |SHAP| per column would inflate many-level features.
            agg[raw] = agg.get(raw, 0.0) + sv[:, j]
        imp = sorted(((k, float(np.abs(v).mean())) for k, v in agg.items()), key=lambda kv: -kv[1])
        shap_summary[fs_key] = [
            {"feature": READABLE.get(k, k), "key": k, "mean_abs_shap": round(v, 4)} for k, v in imp
        ]

    # --- Risk tiers on the served model ---------------------------------------
    p_train = serve_model.predict_proba(X_train[serve_cols])[:, 1]
    p_test = test_scores[serve_key]
    # Quintile cut-points fixed on the TRAINING set, then applied to the test set.
    edges = np.quantile(p_train, [0.2, 0.4, 0.6, 0.8]).tolist()
    tier_names = ["Very low", "Low", "Medium", "High", "Very high"]
    tier_idx = np.searchsorted(edges, p_test, side="right")
    tiers = []
    for i, name in enumerate(tier_names):
        mask = tier_idx == i
        tiers.append(
            {
                "tier": name,
                "score_range": [
                    round(0.0 if i == 0 else edges[i - 1], 4),
                    round(1.0 if i == 4 else edges[i], 4),
                ],
                "share_of_loans": round(float(mask.mean()) * 100, 1),
                "observed_default_rate": round(float(y_test[mask].mean()) * 100, 1) if mask.any() else None,
            }
        )
    overall = float(y_test.mean())
    approved = tier_idx < 4  # decline only the "Very high" tier
    cutoff = {
        "rule": "Decline the 'Very high' tier only",
        "approval_rate": round(float(approved.mean()) * 100, 1),
        "default_rate_all": round(overall * 100, 1),
        "default_rate_approved": round(float(y_test[approved].mean()) * 100, 1),
        "defaults_avoided_share": round(
            float(y_test[~approved].sum() / y_test.sum()) * 100, 1
        ),
    }

    # --- Defaults for the scoring form (training medians / modes) -------------
    form_defaults = {}
    for c in fs["numeric"]:
        form_defaults[c] = float(X_train[c].median())
    for c in fs["categorical"]:
        form_defaults[c] = str(X_train[c].mode().iloc[0])
    form_options = {
        c: sorted(X_train[c].dropna().astype(str).value_counts().loc[lambda s: s >= 20].index.tolist())
        for c in fs["categorical"]
    }

    # --- Save ------------------------------------------------------------------
    joblib.dump(
        {
            "model": serve_model,
            "numeric": fs["numeric"],
            "categorical": fs["categorical"],
            "tier_edges": edges,
            "tier_names": tier_names,
            "readable": READABLE,
            "form_defaults": form_defaults,
        },
        out / "model_borrower_xgb.joblib",
    )

    metrics_payload = {
        "data": data_log,
        "split": {
            "method": "Stratified 80/20 train/test split, random_state=42",
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_default_rate": round(overall * 100, 2),
            "scale_pos_weight": round(spw, 2),
        },
        "feature_sets": results,
        "served_model": {"feature_set": "borrower", "model": "xgboost"},
        "shap_importance": shap_summary,
        "risk_tiers": tiers,
        "cutoff_example": cutoff,
        "form": {"defaults": form_defaults, "options": form_options, "readable": READABLE},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    insights_payload = build_insights(df)
    targets = [out]
    if args.web_data:
        targets.append(Path(args.web_data))
    for t in targets:
        t.mkdir(parents=True, exist_ok=True)
        (t / "metrics.json").write_text(json.dumps(metrics_payload, indent=2))
        (t / "insights.json").write_text(json.dumps(insights_payload, indent=2))
    if args.web_data:
        # Lets the dashboard score applicants in the browser, without the API.
        from export_browser_model import export
        export(out, Path(args.web_data) / "model.json")
    print(f"Saved artifacts to {out.resolve()} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
