"""Dataset schema checks and deterministic CSV loading."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

FEATURE_COLUMNS = [
    "created_date",
    "post_id",
    "emoticon_1",
    "emoticon_2",
    "emoticon_3",
    "upvote",
    "downvote",
    "if_1",
    "if_2",
    "race",
    "religion",
    "gender",
    "disability",
    "comment",
]
TARGET_COLUMN = "label"
TRAIN_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]
TEST_COLUMNS = FEATURE_COLUMNS


def validate_columns(frame: pd.DataFrame, expected: Iterable[str], name: str) -> None:
    expected = list(expected)
    missing = [column for column in expected if column not in frame.columns]
    unexpected = [column for column in frame.columns if column not in expected]
    if missing or unexpected:
        raise ValueError(
            f"{name} schema mismatch. Missing={missing}; unexpected={unexpected}"
        )


def load_competition_data(
    train_path: str | Path,
    test_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Load train/test CSVs and validate their column contracts."""
    train = pd.read_csv(train_path)
    validate_columns(train, TRAIN_COLUMNS, "train")

    test = None
    if test_path is not None:
        test = pd.read_csv(test_path)
        validate_columns(test, TEST_COLUMNS, "test")

    # Normalize column order without mutating caller-owned objects.
    train = train[TRAIN_COLUMNS].copy()
    if test is not None:
        test = test[TEST_COLUMNS].copy()

    if train[TARGET_COLUMN].isna().any():
        raise ValueError("Training labels contain missing values.")
    labels = set(train[TARGET_COLUMN].unique())
    if labels != {0, 1, 2, 3}:
        raise ValueError(f"Expected labels {{0,1,2,3}}, found {sorted(labels)}")
    if test is not None and len(train) == 0:
        raise ValueError("Training data is empty.")

    return train, test
