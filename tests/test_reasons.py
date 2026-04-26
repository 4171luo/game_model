import pandas as pd

from src.reasons import reason_tags, risk_level


def test_reason_tags_not_empty():
    row = pd.Series(
        {
            "consecutive_failures_max": 4,
            "stuck_hours": 10,
            "resource_gap_ratio": 0.8,
            "joined_alliance": 0,
            "login_days_0_3": 1,
            "offer_view_count": 3,
            "first_purchase": 0,
        }
    )
    assert reason_tags(row)


def test_risk_level():
    assert risk_level(0.8) == "high"
    assert risk_level(0.5) == "medium"
    assert risk_level(0.1) == "low"
