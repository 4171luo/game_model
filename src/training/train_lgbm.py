from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

from ..common.config import ensure_dirs, load_config
from ..common.metrics import classification_metrics
from ..common.schema import BUSINESS_FEATURES, ID_COL, LABEL_COL
from ..common.splits import split_users
from ..data.simulator import main as generate_data_cli
from ..data.validation import apply_column_aliases


def load_lightgbm():
    try:
        from lightgbm import LGBMClassifier

        return LGBMClassifier
    except ImportError:
        return None


def build_model(config: dict):
    LGBMClassifier = load_lightgbm()
    if LGBMClassifier is not None:
        return LGBMClassifier(**config["lgbm"]["params"]), "lightgbm"
    return GradientBoostingClassifier(n_estimators=220, learning_rate=0.045, max_depth=3, random_state=config["seed"]), "sklearn_gradient_boosting"


def train(config_path: str = "configs/default.yaml") -> dict:
    config = load_config(config_path)
    ensure_dirs(config)
    users_path = Path(config["paths"]["users"])
    if not users_path.exists():
        generate_data_cli()
    users = apply_column_aliases(pd.read_csv(users_path))
    splits = split_users(users, LABEL_COL, config["seed"], config["data"]["valid_size"], config["data"]["test_size"])

    model, backend = build_model(config)
    model.fit(splits.train[BUSINESS_FEATURES], splits.train[LABEL_COL])

    valid_score = model.predict_proba(splits.valid[BUSINESS_FEATURES])[:, 1]
    test_score = model.predict_proba(splits.test[BUSINESS_FEATURES])[:, 1]
    metrics = {
        "backend": backend,
        "valid": classification_metrics(splits.valid[LABEL_COL], valid_score),
        "test": classification_metrics(splits.test[LABEL_COL], test_score),
        "features": BUSINESS_FEATURES,
    }

    models_dir = Path(config["paths"]["models_dir"])
    reports_dir = Path(config["paths"]["reports_dir"])
    joblib.dump({"model": model, "features": BUSINESS_FEATURES, "backend": backend}, models_dir / "lgbm_model.joblib")
    splits.valid[[ID_COL, LABEL_COL]].assign(lgbm_score=valid_score).to_csv(reports_dir / "valid_lgbm_scores.csv", index=False)
    splits.test[[ID_COL, LABEL_COL]].assign(lgbm_score=test_score).to_csv(reports_dir / "test_lgbm_scores.csv", index=False)

    if hasattr(model, "feature_importances_"):
        importance = np.asarray(model.feature_importances_, dtype=float)
    else:
        importance = np.zeros(len(BUSINESS_FEATURES), dtype=float)
    pd.DataFrame({"feature": BUSINESS_FEATURES, "importance": importance}).sort_values("importance", ascending=False).to_csv(
        reports_dir / "lgbm_feature_importance.csv", index=False
    )
    (reports_dir / "lgbm_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
