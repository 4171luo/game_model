from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class DataSplits:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def split_users(df: pd.DataFrame, label_col: str, seed: int, valid_size: float, test_size: float) -> DataSplits:
    train_valid, test = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df[label_col],
    )
    adjusted_valid = valid_size / (1.0 - test_size)
    train, valid = train_test_split(
        train_valid,
        test_size=adjusted_valid,
        random_state=seed,
        stratify=train_valid[label_col],
    )
    return DataSplits(train=train.reset_index(drop=True), valid=valid.reset_index(drop=True), test=test.reset_index(drop=True))
