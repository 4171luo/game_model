from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..common.config import ensure_dirs, load_config
from ..common.schema import (
    BUSINESS_FEATURES,
    BUSINESS_FEATURES_EN,
    EVENT_NUMERIC_FEATURES,
    EVENT_NUMERIC_FEATURES_EN,
    EVENT_NUMERIC_NAME_ZH,
    EVENT_TIME_COL,
    EVENT_TYPE_COL,
    EVENT_TYPES,
    FEATURE_NAME_ZH,
    ID_COL,
    LABEL_COL,
)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate_users(n_users: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    engagement = rng.beta(2.2, 2.8, n_users)
    skill = rng.beta(2.4, 2.2, n_users)
    social = rng.beta(1.8, 3.2, n_users)
    payer = rng.beta(1.2, 8.0, n_users)

    df = pd.DataFrame({ID_COL: [f"u_{i:06d}" for i in range(n_users)]})
    df["login_days_0_3"] = np.clip(np.floor(engagement * 4 + rng.normal(0, 0.7, n_users)), 0, 4)
    df["session_count_0_3"] = np.clip(np.round(engagement * 18 + rng.poisson(2, n_users)), 0, None)
    df["total_playtime_min_0_3"] = np.clip(df["session_count_0_3"] * rng.normal(13, 5, n_users), 0, None)
    df["avg_session_min"] = df["total_playtime_min_0_3"] / np.maximum(df["session_count_0_3"], 1)
    df["hours_since_last_active"] = np.clip(72 - engagement * 64 + rng.normal(0, 8, n_users), 0, 72)
    df["night_session_ratio"] = np.clip(rng.beta(1.5, 4.0, n_users) + (1 - engagement) * 0.15, 0, 1)
    df["fragmented_session_ratio"] = np.clip(rng.beta(2.0, 3.0, n_users) + (1 - engagement) * 0.2, 0, 1)

    df["tutorial_completion_rate"] = np.clip(engagement * 0.75 + skill * 0.3 + rng.normal(0, 0.12, n_users), 0, 1)
    df["main_chapter"] = np.clip(np.round(engagement * 8 + skill * 4 + rng.normal(0, 1.5, n_users)), 0, 14)
    df["season_task_progress"] = np.clip(engagement * 0.65 + skill * 0.25 + rng.normal(0, 0.1, n_users), 0, 1)
    df["unlocked_feature_count"] = np.clip(np.round(df["main_chapter"] / 2 + engagement * 4), 0, 10)
    df["first_map_enter_hour"] = np.clip(18 - engagement * 16 + rng.normal(0, 4, n_users), 0, 72)

    df["gather_count"] = np.clip(np.round(engagement * 14 + rng.poisson(1, n_users)), 0, None)
    df["march_count"] = np.clip(np.round(engagement * 18 + skill * 5), 0, None)
    df["scout_count"] = np.clip(np.round(engagement * 8 + rng.poisson(1, n_users)), 0, None)
    df["relocation_count"] = rng.binomial(2, engagement * 0.25)
    df["territory_claim_count"] = np.clip(np.round(engagement * 8 + skill * 2), 0, None)
    df["wild_monster_count"] = np.clip(np.round(engagement * 12 + skill * 4), 0, None)
    df["stamina_spent"] = np.clip(engagement * 360 + skill * 90 + rng.normal(0, 45, n_users), 0, None)
    df["march_queue_utilization"] = np.clip(engagement * 0.75 + rng.normal(0, 0.12, n_users), 0, 1)

    df["castle_level"] = np.clip(np.round(1 + engagement * 9 + skill * 3), 1, 15)
    df["building_upgrade_count"] = np.clip(np.round(engagement * 18 + rng.poisson(2, n_users)), 0, None)
    df["hero_level_max"] = np.clip(np.round(1 + engagement * 22 + skill * 8), 1, 35)
    df["power_growth"] = np.clip(engagement * 2500 + skill * 1400 + rng.normal(0, 400, n_users), 0, None)
    df["equipment_upgrade_count"] = np.clip(np.round(engagement * 8 + skill * 4), 0, None)
    df["skill_upgrade_count"] = np.clip(np.round(engagement * 7 + skill * 3), 0, None)
    df["resource_gap_ratio"] = np.clip((1 - engagement) * 0.55 + rng.beta(1.2, 4.5, n_users), 0, 1)

    fail_pressure = np.clip((1 - skill) * 0.65 + (1 - engagement) * 0.25, 0, 1)
    df["pve_win_rate"] = np.clip(1 - fail_pressure + rng.normal(0, 0.12, n_users), 0, 1)
    df["consecutive_failures_max"] = np.clip(np.round(fail_pressure * 6 + rng.poisson(0.4, n_users)), 0, 10)
    df["stuck_hours"] = np.clip(fail_pressure * 18 + rng.normal(0, 3, n_users), 0, 48)
    df["battle_loss_ratio"] = np.clip(fail_pressure + rng.normal(0, 0.1, n_users), 0, 1)
    df["continued_after_first_fail"] = rng.binomial(1, np.clip(engagement * 0.8 + skill * 0.2, 0, 1))

    join_prob = np.clip(social * 0.65 + engagement * 0.35, 0, 1)
    df["joined_alliance"] = rng.binomial(1, join_prob)
    df["hours_to_join_alliance"] = np.where(df["joined_alliance"] == 1, np.clip(36 - join_prob * 30 + rng.normal(0, 5, n_users), 0, 72), 72)
    df["alliance_help_count"] = np.clip(np.round(df["joined_alliance"] * social * 12), 0, None)
    df["alliance_task_count"] = np.clip(np.round(df["joined_alliance"] * engagement * 8), 0, None)
    df["alliance_chat_count"] = np.clip(np.round(df["joined_alliance"] * social * 10), 0, None)

    pay_prob = np.clip(payer * 1.7 + engagement * 0.18, 0, 0.85)
    df["first_purchase"] = rng.binomial(1, pay_prob)
    df["pay_amount_0_3"] = df["first_purchase"] * np.round(rng.gamma(2.0, 8.0, n_users), 2)
    df["purchase_count_0_3"] = np.where(df["first_purchase"] == 1, rng.poisson(1.2, n_users) + 1, 0)
    df["offer_view_count"] = rng.poisson(1.5 + engagement * 2.5, n_users)
    df["key_offer_view_no_buy"] = ((df["offer_view_count"] >= 2) & (df["first_purchase"] == 0)).astype(int)
    df["hours_to_first_pay"] = np.where(df["first_purchase"] == 1, np.clip(36 - engagement * 20 + rng.normal(0, 8, n_users), 0, 72), 72)

    logit = (
        0.0
        - 2.0 * engagement
        - 0.9 * skill
        - 0.55 * social
        - 0.45 * df["first_purchase"]
        + 1.1 * fail_pressure
        + 0.8 * df["key_offer_view_no_buy"]
        + 0.8 * (df["joined_alliance"] == 0)
        + 0.5 * (df["hours_since_last_active"] > 24)
    )
    df[LABEL_COL] = rng.binomial(1, sigmoid(logit))
    return df[[ID_COL, *BUSINESS_FEATURES_EN, LABEL_COL]]


def generate_events(users: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 7)
    events = []
    for _, row in users.iterrows():
        n = int(np.clip(row["session_count_0_3"] * 3 + row["march_count"] + row["building_upgrade_count"] / 2, 5, 120))
        base_times = np.sort(rng.uniform(0, 72, n))
        previous = 0.0
        for t in base_times:
            weights = np.ones(len(EVENT_TYPES), dtype=float)
            if row["joined_alliance"] < 0.5:
                weights[[EVENT_TYPES.index("alliance_help"), EVENT_TYPES.index("alliance_task"), EVENT_TYPES.index("alliance_chat")]] = 0.05
            if row["first_purchase"] < 0.5:
                weights[EVENT_TYPES.index("purchase")] = 0.05
            if row["consecutive_failures_max"] >= 3:
                weights[EVENT_TYPES.index("battle_fail")] = 5.0
            if row["login_days_0_3"] <= 1:
                weights[EVENT_TYPES.index("logout")] = 3.0
            event_type = rng.choice(EVENT_TYPES, p=weights / weights.sum())
            delta = max(float(t - previous), 0.0)
            previous = float(t)
            events.append(
                {
                    ID_COL: row[ID_COL],
                    EVENT_TIME_COL: round(float(t), 3),
                    EVENT_TYPE_COL: event_type,
                    "delta_hours": round(delta, 3),
                    "level_value": float(rng.choice([row["castle_level"], row["hero_level_max"], row["main_chapter"]])),
                    "power_delta": float(max(rng.normal(row["power_growth"] / max(n, 1), 120), -200)),
                    "resource_delta": float(rng.normal(-50 if row["resource_gap_ratio"] > 0.6 else 30, 100)),
                    "pay_amount": float(row["pay_amount_0_3"] if event_type == "purchase" else 0.0),
                    "stage_no": float(row["main_chapter"]),
                    "battle_loss_ratio": float(row["battle_loss_ratio"] if event_type in ("battle_fail", "battle_win") else 0.0),
                    "failure_count": float(row["consecutive_failures_max"] if event_type == "battle_fail" else 0.0),
                }
            )
    events_df = pd.DataFrame(events, columns=[ID_COL, EVENT_TIME_COL, EVENT_TYPE_COL, *EVENT_NUMERIC_FEATURES_EN])
    return events_df.rename(columns=EVENT_NUMERIC_NAME_ZH)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    ensure_dirs(config)
    users = generate_users(config["data"]["n_users"], config["seed"])
    events = generate_events(users, config["seed"])
    users = users.rename(columns=FEATURE_NAME_ZH)
    Path(config["paths"]["users"]).parent.mkdir(parents=True, exist_ok=True)
    users.to_csv(config["paths"]["users"], index=False)
    events.to_csv(config["paths"]["events"], index=False)
    print(f"wrote {len(users)} users and {len(events)} events")


if __name__ == "__main__":
    main()
