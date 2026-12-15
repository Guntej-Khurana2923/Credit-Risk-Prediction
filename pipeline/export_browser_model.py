"""
Export the served model (borrower-only XGBoost) to JSON so the dashboard can
score applicants and compute SHAP values directly in the browser, with no server.

The JSON holds:
  * preprocessing: training medians / modes and the one-hot column layout
  * every XGBoost tree as flat arrays (split feature, threshold, children, leaf
    value and cover, which TreeSHAP needs)
  * risk-tier cut-offs and readable feature names
  * test cases scored in Python, so the browser implementation can be checked

Usage:
    python pipeline/export_browser_model.py --artifacts artifacts --out web/public/data/model.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb


def flatten_tree(tree: dict) -> dict:
    nodes = {}

    def walk(n):
        nodes[n["nodeid"]] = n
        for c in n.get("children", []):
            walk(c)

    walk(tree)
    size = max(nodes) + 1
    out = {k: [None] * size for k in ["f", "t", "yes", "no", "miss", "v", "c"]}
    for i, n in nodes.items():
        out["c"][i] = float(n["cover"])
        if "leaf" in n:
            out["f"][i] = -1
            out["v"][i] = float(n["leaf"])
        else:
            out["f"][i] = int(n["split"][1:])  # "f12" -> 12
            out["t"][i] = float(n["split_condition"])
            out["yes"][i] = int(n["yes"])
            out["no"][i] = int(n["no"])
            out["miss"][i] = int(n["missing"])
    return out


def export(artifacts: Path, out: Path, n_tests: int = 25) -> dict:
    bundle = joblib.load(artifacts / "model_borrower_xgb.joblib")
    model = bundle["model"]
    prep = model.named_steps["prep"]
    clf = model.named_steps["clf"]
    numeric, categorical = bundle["numeric"], bundle["categorical"]
    names = list(prep.get_feature_names_out())

    num_imputer = prep.named_transformers_["num"].named_steps["impute"]
    cat_pipe = prep.named_transformers_["cat"]
    cat_imputer = cat_pipe.named_steps["impute"]
    onehot = cat_pipe.named_steps["onehot"]

    cat_spec = []
    for j, feat in enumerate(categorical):
        inf = onehot.infrequent_categories_[j]
        infrequent = set() if inf is None else set(inf)
        cats = {}
        for cat in onehot.categories_[j]:
            col = f"cat__{feat}_infrequent_sklearn" if cat in infrequent else f"cat__{feat}_{cat}"
            cats[str(cat)] = names.index(col)
        cat_spec.append({"name": feat, "mode": str(cat_imputer.statistics_[j]), "columns": cats})

    booster = clf.get_booster()
    config = json.loads(booster.save_config())
    base_score = float(config["learner"]["learner_model_param"]["base_score"].strip("[]"))
    base_margin = float(np.log(base_score / (1 - base_score)))
    trees = [flatten_tree(json.loads(t)) for t in booster.get_dump(dump_format="json", with_stats=True)]

    # Reference cases scored by Python/XGBoost for checking the browser version.
    rng = np.random.default_rng(0)
    defaults = bundle["form_defaults"]
    cases = []
    for i in range(n_tests):
        row = dict(defaults)
        row["fico_range_low"] = float(rng.integers(660, 830))
        row["dti"] = float(np.round(rng.uniform(0, 40), 2))
        row["annual_inc"] = float(rng.integers(15, 250) * 1000)
        row["loan_amnt"] = float(rng.integers(1, 40) * 1000)
        row["revol_util"] = float(np.round(rng.uniform(0, 110), 1))
        row["inq_last_6mths"] = float(rng.integers(0, 6))
        row["delinq_2yrs"] = float(rng.integers(0, 3))
        row["emp_length_yrs"] = float(rng.integers(0, 11))
        for spec in cat_spec:
            row[spec["name"]] = str(rng.choice(list(spec["columns"].keys())))
        if i == 0:
            row["addr_state"] = "ZZ"  # unseen category -> all-zero one-hot
        Xt = prep.transform(pd.DataFrame([{c: row[c] for c in numeric + categorical}]))
        Xt = np.asarray(Xt, dtype=np.float32)
        dm = xgb.DMatrix(Xt)
        contribs = booster.predict(dm, pred_contribs=True)[0]
        cases.append(
            {
                "input": row,
                "probability": float(model.predict_proba(pd.DataFrame([{c: row[c] for c in numeric + categorical}]))[0, 1]),
                "contribs": [float(v) for v in contribs[:-1]],
                "bias": float(contribs[-1]),
            }
        )

    payload = {
        "format": "xgboost-trees-v1",
        "feature_names": names,
        "numeric": [{"name": n, "median": float(m)} for n, m in zip(numeric, num_imputer.statistics_)],
        "categorical": cat_spec,
        "base_margin": base_margin,
        "trees": trees,
        "tier_edges": bundle["tier_edges"],
        "tier_names": bundle["tier_names"],
        "readable": bundle["readable"],
        "test_cases": cases,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, separators=(",", ":")))
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", default="web/public/data/model.json")
    args = ap.parse_args()
    p = export(Path(args.artifacts), Path(args.out))
    print(f"Exported {len(p['trees'])} trees, {len(p['feature_names'])} features -> {args.out} "
          f"({Path(args.out).stat().st_size / 1024:.0f} KB)")
