from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ..common.config import ensure_dirs, load_config
from ..common.metrics import RECALL_AT_TOP10, classification_metrics, recall_at_top_fraction
from ..common.schema import ID_COL, LABEL_COL

ENSEMBLE_FEATURES = ["lgbm_score", "sequence_score"]


def train(config_path: str = "configs/default.yaml") -> dict:
    config = load_config(config_path)
    ensure_dirs(config)
    reports_dir = Path(config["paths"]["reports_dir"])
    lgbm_path = reports_dir / "valid_lgbm_scores.csv"
    seq_path = reports_dir / "valid_sequence_scores.csv"
    if not lgbm_path.exists():
        raise FileNotFoundError("缺少 LightGBM 验证集分数，请先运行 python -m src.train_lgbm")

    lgbm = pd.read_csv(lgbm_path)
    if seq_path.exists():
        seq = pd.read_csv(seq_path)
        valid = lgbm.merge(seq[[ID_COL, "sequence_score"]], on=ID_COL, how="left")
    else:
        valid = lgbm.assign(sequence_score=np.nan)
    valid["sequence_score"] = valid["sequence_score"].fillna(valid["lgbm_score"])

    best = {"sequence_weight": 0.0, RECALL_AT_TOP10: -1.0}
    for seq_w in np.linspace(0, 1, 21):
        score = (1 - seq_w) * valid["lgbm_score"].to_numpy() + seq_w * valid["sequence_score"].to_numpy()
        metric = recall_at_top_fraction(valid[LABEL_COL], score, 0.1)
        if metric > best[RECALL_AT_TOP10]:
            best = {"sequence_weight": float(seq_w), RECALL_AT_TOP10: float(metric)}
    linear_score = (1 - best["sequence_weight"]) * valid["lgbm_score"] + best["sequence_weight"] * valid["sequence_score"]
    lr_model = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=config["seed"])
    lr_model.fit(valid[ENSEMBLE_FEATURES], valid[LABEL_COL])
    ensemble_score = lr_model.predict_proba(valid[ENSEMBLE_FEATURES])[:, 1]
    metrics = {
        "type": "logistic_regression",
        "features": ENSEMBLE_FEATURES,
        "coefficients": {
            "intercept": float(lr_model.intercept_[0]),
            "lgbm_score": float(lr_model.coef_[0][0]),
            "sequence_score": float(lr_model.coef_[0][1]),
        },
        "linear_fallback": {
            "sequence_weight": best["sequence_weight"],
            "lgbm_weight": 1 - best["sequence_weight"],
            "valid": classification_metrics(valid[LABEL_COL], linear_score),
        },
        "valid": classification_metrics(valid[LABEL_COL], ensemble_score),
    }
    model = {
        "type": "logistic_regression",
        "model": lr_model,
        "features": ENSEMBLE_FEATURES,
        "fallback": {
            "sequence_weight": best["sequence_weight"],
            "lgbm_weight": 1 - best["sequence_weight"],
        },
        "optimize_metric": config["ensemble"]["optimize_metric"],
    }
    joblib.dump(model, Path(config["paths"]["models_dir"]) / "ensemble.joblib")
    (reports_dir / "ensemble_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
