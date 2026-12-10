"""Fold-fitted tabular feature engineering for the comment-classification task."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

CATEGORY_COLUMNS = ("race", "religion", "gender")
CLIP_COLUMNS = ("if_1", "upvote", "downvote")

NUMERIC_FEATURES = [
    "emoticon_1", "emoticon_2", "emoticon_3",
    "upvote", "downvote", "if_1", "if_2", "disability",
    "hour", "day_of_week", "month", "year", "is_weekend",
    "comment_len", "comment_words", "avg_word_len",
    "special_chars", "special_ratio", "upper_ratio",
    "exclamation_cnt", "question_cnt", "sentence_cnt", "avg_sent_len",
    "digit_ratio", "caps_word_cnt", "unique_words", "unique_ratio",
    "net_vote", "total_emoticons", "vote_product", "vote_ratio",
    "has_sensitive", "emoticon_any", "if_product", "if_sum", "if_diff",
    "sensitive_cnt", "emot1_ratio", "emot2_ratio", "emot3_ratio",
    "paragraph_cnt", "url_cnt", "long_word_cnt", "long_word_ratio",
    "punct_density", "repeated_chars", "sensitive_x_len", "vote_x_len",
    "log_comment_len", "log_words", "log_upvote", "log_downvote",
]


@dataclass(frozen=True)
class ClipBounds:
    """Training-fold quantile cutoffs used for skewed interaction features."""

    upper: dict[str, float]


def fit_clip_bounds(frame: pd.DataFrame, quantile: float = 0.99) -> ClipBounds:
    if not 0.5 < quantile <= 1.0:
        raise ValueError("quantile must be in (0.5, 1.0].")
    upper = {
        col: float(pd.to_numeric(frame[col], errors="coerce").quantile(quantile))
        for col in CLIP_COLUMNS
    }
    return ClipBounds(upper=upper)


def _clean_categories(frame: pd.DataFrame) -> pd.DataFrame:
    clean = frame.loc[:, CATEGORY_COLUMNS].copy()
    for col in CATEGORY_COLUMNS:
        values = clean[col].fillna("none").astype(str).str.strip().str.lower()
        clean[col] = values.mask(values.eq(""), "none")
    return clean


def engineer_numeric_features(
    frame: pd.DataFrame,
    clip_bounds: ClipBounds,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return numeric features and nominal categories.

    `race`, `religion`, and `gender` are returned separately so the estimator
    can one-hot encode them with an encoder fitted only on each training fold.
    """
    df = frame.copy()
    categories = _clean_categories(df)

    # Apply quantiles calculated from the current training partition only.
    for col, upper in clip_bounds.upper.items():
        values = pd.to_numeric(df[col], errors="coerce")
        df[col] = values.clip(upper=upper)

    comment = df["comment"].fillna("").astype(str)
    comment_len = comment.str.len().astype(np.float32)
    word_count = comment.str.split().str.len().fillna(0).astype(np.float32)
    safe_word_count = word_count.replace(0, np.nan)

    created = pd.to_datetime(df["created_date"], errors="coerce")
    hour = created.dt.hour
    day_of_week = created.dt.dayofweek
    month = created.dt.month
    year = created.dt.year

    out = pd.DataFrame(index=df.index)
    for col in ("emoticon_1", "emoticon_2", "emoticon_3",
                "upvote", "downvote", "if_1", "if_2"):
        out[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    out["disability"] = df["disability"].fillna(False).astype(np.int8)
    out["hour"] = hour.fillna(0)
    out["day_of_week"] = day_of_week.fillna(0)
    out["month"] = month.fillna(0)
    out["year"] = year.fillna(0)
    out["is_weekend"] = (day_of_week >= 5).fillna(False).astype(np.int8)

    out["comment_len"] = comment_len
    out["comment_words"] = word_count
    non_whitespace_chars = comment.str.replace(r"\s+", "", regex=True).str.len().astype(np.float32)
    out["avg_word_len"] = (non_whitespace_chars / safe_word_count).replace([np.inf, -np.inf], np.nan).fillna(0)
    out["special_chars"] = comment.str.count(r"[^a-zA-Z0-9\s]")
    out["special_ratio"] = out["special_chars"] / (comment_len + 1)
    out["upper_ratio"] = comment.str.count(r"[A-Z]") / (comment_len + 1)
    out["exclamation_cnt"] = comment.str.count("!")
    out["question_cnt"] = comment.str.count(r"\?")
    out["sentence_cnt"] = (comment.str.count(r"[.!?]+") + 1).astype(np.float32)
    out["avg_sent_len"] = (word_count / out["sentence_cnt"].replace(0, np.nan)).fillna(0)
    out["digit_ratio"] = comment.str.count(r"\d") / (comment_len + 1)
    out["caps_word_cnt"] = comment.str.count(r"\b[A-Z]{2,}\b")
    out["unique_words"] = comment.map(lambda text: len(set(text.lower().split()))).astype(np.float32)
    out["unique_ratio"] = (out["unique_words"] / safe_word_count).replace([np.inf, -np.inf], np.nan).fillna(0)
    out["paragraph_cnt"] = comment.str.count(r"\n\n") + 1
    out["url_cnt"] = comment.str.count(r"https?://\S+|www\.\S+")
    out["long_word_cnt"] = comment.map(
        lambda text: sum(1 for word in text.split() if len(word) > 8)
    ).astype(np.float32)
    out["long_word_ratio"] = (out["long_word_cnt"] / safe_word_count).replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)
    out["punct_density"] = (
        (out["exclamation_cnt"] + out["question_cnt"])
        / out["sentence_cnt"].replace(0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).fillna(0)
    out["repeated_chars"] = comment.str.count(r"(.)\1{2,}")

    # Interaction features.
    out["net_vote"] = out["upvote"] - out["downvote"]
    out["total_emoticons"] = out["emoticon_1"] + out["emoticon_2"] + out["emoticon_3"]
    out["vote_product"] = out["upvote"] * out["downvote"]
    out["vote_ratio"] = out["upvote"] / (out["downvote"] + 1)

    # Corrected: presence is based on the category value, not arbitrary
    # LabelEncoder integer ordering. "none" means no detected topic.
    has_race = categories["race"].ne("none")
    has_religion = categories["religion"].ne("none")
    has_gender = categories["gender"].ne("none")
    has_disability = out["disability"].gt(0)

    out["has_sensitive"] = (
        has_race | has_religion | has_gender | has_disability
    ).astype(np.int8)
    out["emoticon_any"] = (out["total_emoticons"] > 0).astype(np.int8)
    out["if_product"] = out["if_1"] * out["if_2"]
    out["if_sum"] = out["if_1"] + out["if_2"]
    out["if_diff"] = out["if_1"] - out["if_2"]
    out["sensitive_cnt"] = (
        has_race.astype(np.int8)
        + has_religion.astype(np.int8)
        + has_gender.astype(np.int8)
        + has_disability.astype(np.int8)
    )
    out["emot1_ratio"] = out["emoticon_1"] / (out["total_emoticons"] + 1)
    out["emot2_ratio"] = out["emoticon_2"] / (out["total_emoticons"] + 1)
    out["emot3_ratio"] = out["emoticon_3"] / (out["total_emoticons"] + 1)
    out["sensitive_x_len"] = out["sensitive_cnt"] * out["comment_len"]
    out["vote_x_len"] = out["net_vote"] * out["comment_len"]
    out["log_comment_len"] = np.log1p(out["comment_len"].clip(lower=0))
    out["log_words"] = np.log1p(out["comment_words"].clip(lower=0))
    out["log_upvote"] = np.log1p(out["upvote"].clip(lower=0))
    out["log_downvote"] = np.log1p(out["downvote"].clip(lower=0))

    out = out.replace([np.inf, -np.inf], np.nan).fillna(0).astype(np.float32)
    # Guard against accidental feature drift.
    missing = sorted(set(NUMERIC_FEATURES) - set(out.columns))
    extra = sorted(set(out.columns) - set(NUMERIC_FEATURES))
    if missing or extra:
        raise RuntimeError(f"Numeric feature contract mismatch. Missing={missing}; extra={extra}")
    return out[NUMERIC_FEATURES], categories


def get_comments(frame: pd.DataFrame) -> pd.Series:
    return frame["comment"].fillna("").astype(str)
