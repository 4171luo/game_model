from __future__ import annotations

import pandas as pd

from ..common.schema import FEATURE_NAME_ZH


def value(row: pd.Series, english_name: str, default=0):
    return row.get(FEATURE_NAME_ZH.get(english_name, english_name), row.get(english_name, default))


def reason_tags(row: pd.Series) -> list[str]:
    tags: list[str] = []
    if value(row, "consecutive_failures_max") >= 3 or value(row, "stuck_hours") >= 8:
        tags.append("卡关型")
    if value(row, "resource_gap_ratio") >= 0.65:
        tags.append("资源短缺型")
    if value(row, "power_growth") < 450 or value(row, "building_upgrade_count") <= 1:
        tags.append("成长停滞型")
    if value(row, "joined_alliance") < 0.5:
        tags.append("未入联盟型")
    if value(row, "login_days_0_3") <= 1 or value(row, "hours_since_last_active") >= 24:
        tags.append("低活跃型")
    if value(row, "offer_view_count") >= 2 and value(row, "first_purchase") < 0.5:
        tags.append("付费犹豫型")
    return tags or ["综合风险型"]


def risk_level(prob: float, high: float = 0.7, medium: float = 0.4) -> str:
    if prob >= high:
        return "high"
    if prob >= medium:
        return "medium"
    return "low"
