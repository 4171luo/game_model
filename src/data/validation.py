from __future__ import annotations

import argparse
import json

import pandas as pd

from ..common.config import load_config
from ..common.schema import BUSINESS_FEATURES, COLUMN_ALIASES, EVENT_NUMERIC_FEATURES, EVENT_TIME_COL, EVENT_TYPE_COL, EVENT_TYPES, ID_COL, LABEL_COL


def apply_column_aliases(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={col: COLUMN_ALIASES[col] for col in df.columns if col in COLUMN_ALIASES})


def validate(users: pd.DataFrame, events: pd.DataFrame | None, observation_hours: float = 72.0) -> dict:
    result = {"ok": True, "errors": [], "warnings": []}
    users = apply_column_aliases(users)
    events = apply_column_aliases(events) if events is not None else None
    required_user_cols = [ID_COL, *BUSINESS_FEATURES, LABEL_COL]
    missing_users = [c for c in required_user_cols if c not in users.columns]
    if missing_users:
        result["ok"] = False
        result["errors"].append({"missing_user_columns": missing_users})
    if ID_COL in users.columns and users[ID_COL].duplicated().any():
        result["ok"] = False
        result["errors"].append({"duplicated_users": int(users[ID_COL].duplicated().sum())})
    if LABEL_COL in users.columns:
        label_values = set(users[LABEL_COL].dropna().unique().tolist())
        if not label_values.issubset({0, 1}):
            result["ok"] = False
            result["errors"].append({"invalid_labels": sorted(map(str, label_values))})

    if events is not None:
        required_event_cols = [ID_COL, EVENT_TIME_COL, EVENT_TYPE_COL, *EVENT_NUMERIC_FEATURES]
        missing_events = [c for c in required_event_cols if c not in events.columns]
        if missing_events:
            result["ok"] = False
            result["errors"].append({"missing_event_columns": missing_events})
        if EVENT_TIME_COL in events.columns and (events[EVENT_TIME_COL] > observation_hours).any():
            result["ok"] = False
            result["errors"].append({"label_leakage_risk_events_after_observation_window": int((events[EVENT_TIME_COL] > observation_hours).sum())})
        if EVENT_TYPE_COL in events.columns:
            unknown_events = sorted(set(events[EVENT_TYPE_COL].dropna()) - set(EVENT_TYPES))
            if unknown_events:
                result["warnings"].append({"unknown_event_types": unknown_events[:20]})
    missing_rate = users[[c for c in BUSINESS_FEATURES if c in users.columns]].isna().mean().sort_values(ascending=False)
    result["top_missing_rates"] = {k: float(v) for k, v in missing_rate.head(10).items()}
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--users")
    parser.add_argument("--events")
    args = parser.parse_args()
    config = load_config(args.config)
    users = pd.read_csv(args.users or config["paths"]["users"])
    events_path = args.events or config["paths"]["events"]
    events = pd.read_csv(events_path) if events_path else None
    result = validate(users, events, config["data"]["observation_hours"])
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
