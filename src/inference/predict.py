from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..common.config import load_config
from ..common.schema import BUSINESS_FEATURES, ID_COL
from ..data.validation import apply_column_aliases
from ..models.sequence import build_lstm_transformer, require_torch
from .reasons import reason_tags, risk_level


def load_lgbm(models_dir: Path):
    path = models_dir / "lgbm_model.joblib"
    if not path.exists():
        raise FileNotFoundError("缺少 models/lgbm_model.joblib，请先训练 LightGBM。")
    return joblib.load(path)


def predict_lgbm(users: pd.DataFrame, models_dir: Path) -> np.ndarray:
    pack = load_lgbm(models_dir)
    features = pack["features"]
    for feature in features:
        if feature not in users.columns:
            users[feature] = 0.0
    return pack["model"].predict_proba(users[features].fillna(0.0))[:, 1]


def predict_sequence(users: pd.DataFrame, events: pd.DataFrame | None, models_dir: Path, batch_size: int = 512) -> np.ndarray | None:
    model_path = models_dir / "sequence_model.pt"
    vec_path = models_dir / "sequence_vectorizer.joblib"
    if events is None or not model_path.exists() or not vec_path.exists():
        return None
    torch, _ = require_torch()
    vectorizer = joblib.load(vec_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model = build_lstm_transformer(checkpoint["vocab_size"], vectorizer.numeric_dim, checkpoint["config"])
    model.to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    event_ids, numeric, mask = vectorizer.transform(users, events)
    scores = []
    with torch.no_grad():
        for start in range(0, len(users), batch_size):
            end = start + batch_size
            logits = model(
                torch.tensor(event_ids[start:end], dtype=torch.long, device=device),
                torch.tensor(numeric[start:end], dtype=torch.float32, device=device),
                torch.tensor(mask[start:end], dtype=torch.float32, device=device),
            )
            scores.append(torch.sigmoid(logits).detach().cpu().numpy())
    return np.concatenate(scores) if scores else np.array([])


def predict_dataframe(users: pd.DataFrame, events: pd.DataFrame | None, config_path: str = "configs/default.yaml") -> pd.DataFrame:
    config = load_config(config_path)
    users = apply_column_aliases(users.copy())
    events = apply_column_aliases(events.copy()) if events is not None else None
    models_dir = Path(config["paths"]["models_dir"])
    lgbm_score = predict_lgbm(users, models_dir)
    try:
        sequence_score = predict_sequence(users, events, models_dir, int(config["sequence"]["batch_size"]))
    except ImportError:
        sequence_score = None
    if sequence_score is None:
        sequence_score = lgbm_score
        churn_prob = lgbm_score
    else:
        ensemble_path = models_dir / "ensemble.joblib"
        ensemble = joblib.load(ensemble_path) if ensemble_path.exists() else {}
        if ensemble.get("type") == "logistic_regression":
            ensemble_features = pd.DataFrame({"lgbm_score": lgbm_score, "sequence_score": sequence_score})
            churn_prob = ensemble["model"].predict_proba(ensemble_features[ensemble["features"]])[:, 1]
        else:
            seq_weight = ensemble.get("sequence_weight", config["ensemble"]["default_sequence_weight"])
            lgbm_weight = 1.0 - float(seq_weight)
            churn_prob = lgbm_weight * lgbm_score + float(seq_weight) * sequence_score
    out = pd.DataFrame(
        {
            ID_COL: users[ID_COL].astype(str),
            "churn_probability": churn_prob,
            "risk_level": [risk_level(float(p), config["risk"]["high_threshold"], config["risk"]["medium_threshold"]) for p in churn_prob],
            "lgbm_score": lgbm_score,
            "sequence_score": sequence_score,
            "reason_tags": [";".join(reason_tags(row)) for _, row in users.iterrows()],
        }
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--input", required=True)
    parser.add_argument("--events")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    users = pd.read_csv(args.input)
    events = pd.read_csv(args.events) if args.events and Path(args.events).exists() else None
    output = predict_dataframe(users, events, args.config)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(json.dumps({"rows": len(output), "output": args.output}, ensure_ascii=False))


if __name__ == "__main__":
    main()
