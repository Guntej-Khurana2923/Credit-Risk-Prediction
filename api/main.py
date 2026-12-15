"""
FastAPI scoring service for the borrower-only XGBoost credit risk model.

Run:
    uvicorn api.main:app --reload --port 8000
Endpoints:
    GET  /health
    GET  /metrics    model comparison, SHAP importance, risk tiers
    GET  /insights   exploratory data aggregates
    POST /score      probability of default, risk tier and SHAP drivers for one applicant
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ART = Path(os.environ.get("ARTIFACTS_DIR", Path(__file__).resolve().parent.parent / "artifacts"))

bundle = joblib.load(ART / "model_borrower_xgb.joblib")
MODEL = bundle["model"]
NUMERIC = bundle["numeric"]
CATEGORICAL = bundle["categorical"]
EDGES = bundle["tier_edges"]
TIERS = bundle["tier_names"]
READABLE = bundle["readable"]
DEFAULTS = bundle["form_defaults"]
PREP = MODEL.named_steps["prep"]
CLF = MODEL.named_steps["clf"]
EXPLAINER = shap.TreeExplainer(CLF)
ENCODED_NAMES = PREP.get_feature_names_out()

METRICS = json.loads((ART / "metrics.json").read_text())
INSIGHTS = json.loads((ART / "insights.json").read_text())

app = FastAPI(title="Credit Risk Scoring API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class Applicant(BaseModel):
    """Any field left out falls back to the training-set median / most common value."""

    loan_amnt: Optional[float] = Field(None, ge=500, le=40000)
    annual_inc: Optional[float] = Field(None, ge=0)
    dti: Optional[float] = Field(None, ge=0, le=100, description="Debt-to-income, in percent")
    delinq_2yrs: Optional[float] = Field(None, ge=0)
    fico_range_low: Optional[float] = Field(None, ge=300, le=850)
    inq_last_6mths: Optional[float] = Field(None, ge=0)
    open_acc: Optional[float] = Field(None, ge=0)
    pub_rec: Optional[float] = Field(None, ge=0)
    revol_bal: Optional[float] = Field(None, ge=0)
    revol_util: Optional[float] = Field(None, ge=0, le=200, description="Percent")
    total_acc: Optional[float] = Field(None, ge=0)
    emp_length_yrs: Optional[float] = Field(None, ge=0, le=10)
    term: Optional[str] = None
    home_ownership: Optional[str] = None
    verification_status: Optional[str] = None
    purpose: Optional[str] = None
    addr_state: Optional[str] = None
    application_type: Optional[str] = None


def _raw_feature(encoded: str) -> str:
    name = encoded.split("__", 1)[1]
    if name in NUMERIC:
        return name
    for c in sorted(CATEGORICAL, key=len, reverse=True):
        if name.startswith(c + "_"):
            return c
    return name


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return METRICS


@app.get("/insights")
def insights():
    return INSIGHTS


@app.post("/score")
def score(applicant: Applicant):
    values = {**DEFAULTS, **{k: v for k, v in applicant.model_dump().items() if v is not None}}
    row = pd.DataFrame([{c: values[c] for c in NUMERIC + CATEGORICAL}])
    try:
        pd_hat = float(MODEL.predict_proba(row)[:, 1][0])
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=400, detail=str(exc))

    tier_i = int(np.searchsorted(EDGES, pd_hat, side="right"))
    Xt = PREP.transform(row)
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt
    sv = EXPLAINER.shap_values(Xt)[0]

    contrib: dict[str, float] = {}
    for j, nm in enumerate(ENCODED_NAMES):
        raw = _raw_feature(nm)
        contrib[raw] = contrib.get(raw, 0.0) + float(sv[j])
    drivers = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:6]

    tier_rows = METRICS["risk_tiers"]
    return {
        "probability_of_default": round(pd_hat, 4),
        "risk_tier": TIERS[tier_i],
        "tier_index": tier_i,
        "tier_observed_default_rate": tier_rows[tier_i]["observed_default_rate"],
        "drivers": [
            {
                "feature": READABLE.get(k, k),
                "key": k,
                "value": values[k],
                "shap": round(v, 4),
                "direction": "raises risk" if v > 0 else "lowers risk",
            }
            for k, v in drivers
        ],
        "inputs_used": values,
    }
