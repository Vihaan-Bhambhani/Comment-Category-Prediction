"""Leakage-aware cross-fitted target encoding for post_id."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

N_CLASSES = 4
FEATURE_NAMES = [
    "post_log_count",
    "post_class_0_rate",
    "post_class_1_rate",
    "post_class_2_rate",
    "post_class_3_rate",
    "post_label_entropy",
]


@dataclass
class PostTargetEncoder:
    smoothing: float = 30.0
    n_classes: int = N_CLASSES

    def fit(self, post_ids, y):
        post_ids = pd.Series(post_ids).reset_index(drop=True)
        y = np.asarray(y, dtype=np.int64)
        if len(post_ids) != len(y):
            raise ValueError("post_ids and y must have the same length.")
        if not set(np.unique(y)).issubset(set(range(self.n_classes))):
            raise ValueError("Labels must be integer class IDs in [0, n_classes).")

        counts = np.bincount(y, minlength=self.n_classes).astype(np.float64)
        self.priors_ = counts / max(counts.sum(), 1.0)

        frame = pd.DataFrame({"post_id": post_ids, "label": y})
        grouped = frame.groupby("post_id", dropna=False)["label"]
        records = {}
        for post_id, labels in grouped:
            values = labels.to_numpy(dtype=np.int64)
            count = len(values)
            class_counts = np.bincount(values, minlength=self.n_classes).astype(np.float64)
            smoothed_rates = (
                class_counts + self.smoothing * self.priors_
            ) / (count + self.smoothing)
            entropy = -np.sum(smoothed_rates * np.log(smoothed_rates + 1e-12))
            records[post_id] = np.concatenate(
                [[np.log1p(count)], smoothed_rates, [entropy]]
            ).astype(np.float32)

        self.mapping_ = records
        return self

    def transform(self, post_ids) -> np.ndarray:
        if not hasattr(self, "mapping_"):
            raise RuntimeError("Call fit before transform.")
        result = np.zeros((len(post_ids), len(FEATURE_NAMES)), dtype=np.float32)
        fallback_rates = self.priors_.astype(np.float32)
        fallback_entropy = float(-np.sum(fallback_rates * np.log(fallback_rates + 1e-12)))
        fallback = np.concatenate([
            [0.0],
            fallback_rates,
            [fallback_entropy],
        ]).astype(np.float32)

        for i, post_id in enumerate(post_ids):
            result[i] = self.mapping_.get(post_id, fallback)
        return result


def cross_fit_target_encode(
    post_ids,
    y,
    n_splits: int = 5,
    random_state: int = 42,
    smoothing: float = 30.0,
) -> np.ndarray:
    """Generate OOF target-encoded features for model-training rows.

    Every row is encoded using labels from other rows only. Rows from the
    same discussion thread can contribute to one another, which matches the
    competition's repeated-post_id setting while preventing self-label leakage.
    """
    post_ids = np.asarray(post_ids)
    y = np.asarray(y, dtype=np.int64)
    if len(post_ids) != len(y):
        raise ValueError("post_ids and y must have the same length.")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    class_counts = np.bincount(y, minlength=N_CLASSES)
    if class_counts.min() < n_splits:
        raise ValueError(
            f"Each class needs at least {n_splits} examples; found {class_counts.tolist()}."
        )

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    encoded = np.zeros((len(y), len(FEATURE_NAMES)), dtype=np.float32)
    for fit_idx, holdout_idx in splitter.split(np.zeros(len(y)), y):
        encoder = PostTargetEncoder(smoothing=smoothing).fit(
            post_ids[fit_idx], y[fit_idx]
        )
        encoded[holdout_idx] = encoder.transform(post_ids[holdout_idx])

    if not np.isfinite(encoded).all():
        raise RuntimeError("Target encoding produced non-finite values.")
    return encoded
