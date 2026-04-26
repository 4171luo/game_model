from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..common.config import ensure_dirs, load_config
from ..common.metrics import RECALL_AT_TOP10, classification_metrics
from ..common.schema import ID_COL, LABEL_COL
from ..common.splits import split_users
from ..data.simulator import main as generate_data_cli
from ..data.validation import apply_column_aliases
from ..models.sequence import SequenceVectorizer, build_lstm_transformer, require_torch


def resolve_device(config, torch):
    wanted = config["sequence"].get("device", "auto")
    if wanted == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(wanted)


def make_loader(torch, event_ids, numeric, mask, y, batch_size: int, shuffle: bool):
    ds = torch.utils.data.TensorDataset(
        torch.tensor(event_ids, dtype=torch.long),
        torch.tensor(numeric, dtype=torch.float32),
        torch.tensor(mask, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def predict_scores(torch, model, loader, device):
    model.eval()
    scores = []
    with torch.no_grad():
        for event_ids, numeric, mask, _ in loader:
            logits = model(event_ids.to(device), numeric.to(device), mask.to(device))
            scores.append(torch.sigmoid(logits).detach().cpu().numpy())
    return np.concatenate(scores) if scores else np.array([])


def train(config_path: str = "configs/default.yaml") -> dict:
    torch, nn = require_torch()
    config = load_config(config_path)
    ensure_dirs(config)
    if not Path(config["paths"]["users"]).exists() or not Path(config["paths"]["events"]).exists():
        generate_data_cli()
    users = apply_column_aliases(pd.read_csv(config["paths"]["users"]))
    events = apply_column_aliases(pd.read_csv(config["paths"]["events"]))
    splits = split_users(users, LABEL_COL, config["seed"], config["data"]["valid_size"], config["data"]["test_size"])

    vectorizer = SequenceVectorizer(max_len=int(config["sequence"]["max_len"])).fit(events[events[ID_COL].isin(splits.train[ID_COL])])
    train_x = vectorizer.transform(splits.train, events)
    valid_x = vectorizer.transform(splits.valid, events)
    test_x = vectorizer.transform(splits.test, events)

    device = resolve_device(config, torch)
    model = build_lstm_transformer(vectorizer.vocab_size, vectorizer.numeric_dim, config).to(device)
    pos = float(splits.train[LABEL_COL].sum())
    neg = float(len(splits.train) - pos)
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["sequence"]["learning_rate"]), weight_decay=1e-4)

    batch_size = int(config["sequence"]["batch_size"])
    train_loader = make_loader(torch, *train_x, splits.train[LABEL_COL].to_numpy(), batch_size, True)
    valid_loader = make_loader(torch, *valid_x, splits.valid[LABEL_COL].to_numpy(), batch_size, False)
    test_loader = make_loader(torch, *test_x, splits.test[LABEL_COL].to_numpy(), batch_size, False)

    best_state = None
    best_metric = -1.0
    history = []
    for epoch in range(int(config["sequence"]["epochs"])):
        model.train()
        losses = []
        try:
            for event_ids, numeric, mask, y in train_loader:
                optimizer.zero_grad()
                logits = model(event_ids.to(device), numeric.to(device), mask.to(device))
                loss = loss_fn(logits, y.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and device.type == "cuda":
                raise RuntimeError("GPU 显存不足，请降低 configs/default.yaml 中 sequence.batch_size 或改为 device: cpu。") from exc
            raise
        valid_score = predict_scores(torch, model, valid_loader, device)
        valid_metrics = classification_metrics(splits.valid[LABEL_COL], valid_score)
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), **valid_metrics})
        if valid_metrics[RECALL_AT_TOP10] > best_metric:
            best_metric = valid_metrics[RECALL_AT_TOP10]
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    valid_score = predict_scores(torch, model, valid_loader, device)
    test_score = predict_scores(torch, model, test_loader, device)
    metrics = {
        "device": str(device),
        "valid": classification_metrics(splits.valid[LABEL_COL], valid_score),
        "test": classification_metrics(splits.test[LABEL_COL], test_score),
        "history": history,
    }
    reports_dir = Path(config["paths"]["reports_dir"])
    models_dir = Path(config["paths"]["models_dir"])
    torch.save({"state_dict": model.state_dict(), "config": config, "vocab_size": vectorizer.vocab_size}, models_dir / "sequence_model.pt")
    joblib.dump(vectorizer, models_dir / "sequence_vectorizer.joblib")
    splits.valid[[ID_COL, LABEL_COL]].assign(sequence_score=valid_score).to_csv(reports_dir / "valid_sequence_scores.csv", index=False)
    splits.test[[ID_COL, LABEL_COL]].assign(sequence_score=test_score).to_csv(reports_dir / "test_sequence_scores.csv", index=False)
    (reports_dir / "sequence_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
