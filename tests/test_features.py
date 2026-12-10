import numpy as np
import pandas as pd

from src.features import engineer_numeric_features, fit_clip_bounds, NUMERIC_FEATURES


def _frame(race, religion, gender, disability=False):
    return pd.DataFrame({
        "created_date": ["2026-01-01 12:00:00"],
        "post_id": [1],
        "emoticon_1": [0],
        "emoticon_2": [0],
        "emoticon_3": [1],
        "upvote": [3],
        "downvote": [1],
        "if_1": [12],
        "if_2": [20],
        "race": [race],
        "religion": [religion],
        "gender": [gender],
        "disability": [disability],
        "comment": ["Hello! This is a test comment."],
    })


def test_sensitive_flags_are_derived_from_category_values():
    frame = pd.concat([
        _frame("none", "none", "none", False),
        _frame("asian", "none", "none", False),
        _frame("none", "christian", "none", False),
        _frame("none", "none", "female", False),
        _frame("none", "none", "none", True),
    ], ignore_index=True)
    bounds = fit_clip_bounds(frame)
    numeric, categorical = engineer_numeric_features(frame, bounds)

    assert numeric["has_sensitive"].tolist() == [0, 1, 1, 1, 1]
    assert numeric["sensitive_cnt"].tolist() == [0, 1, 1, 1, 1]
    assert categorical.loc[0, "race"] == "none"
    # Mean token length excludes whitespace but retains punctuation attached to tokens.
    assert np.isclose(numeric.loc[0, "avg_word_len"], np.mean([6, 4, 2, 1, 4, 8]))
    assert len(NUMERIC_FEATURES) == 52


def test_text_features_are_finite_and_empty_text_is_safe():
    frame = _frame(None, None, None, False)
    frame.loc[0, "comment"] = ""
    bounds = fit_clip_bounds(frame)
    numeric, _ = engineer_numeric_features(frame, bounds)
    assert np.isfinite(numeric.to_numpy()).all()
    assert numeric.loc[0, "comment_len"] == 0
    assert numeric.loc[0, "avg_word_len"] == 0
