import numpy as np
import pandas as pd

from src.train_baseline import make_matrix


def make_frame(n_rows=80, with_label=True):
    labels = np.arange(n_rows) % 4
    comments = [
        f"class{label} discussion example token{label} common words"
        for label in labels
    ]
    frame = pd.DataFrame({
        "created_date": pd.date_range("2023-01-01", periods=n_rows, freq="h").astype(str),
        "post_id": np.arange(n_rows) % 8 + 100,
        "emoticon_1": np.arange(n_rows) % 2,
        "emoticon_2": np.arange(n_rows) % 3,
        "emoticon_3": np.arange(n_rows) % 4,
        "upvote": np.arange(n_rows) % 6,
        "downvote": np.arange(n_rows) % 3,
        "if_1": np.arange(n_rows) % 10,
        "if_2": np.arange(n_rows) % 9 + 3,
        "race": np.where(np.arange(n_rows) % 3 == 0, "none", "asian"),
        "religion": np.where(np.arange(n_rows) % 4 == 0, "none", "other"),
        "gender": np.where(np.arange(n_rows) % 5 == 0, "none", "female"),
        "disability": (np.arange(n_rows) % 7 == 0),
        "comment": comments,
    })
    if with_label:
        frame["label"] = labels.astype(int)
    return frame


def test_fold_local_matrix_construction_and_validation_transform():
    train = make_frame(80, with_label=True)
    validation = make_frame(20, with_label=False)
    X_train, X_validation, vectorizer, encoder, clip = make_matrix(
        train,
        validation,
        inner_folds=2,
        seed=17,
        max_features=100,
        min_df=1,
    )
    assert X_train.shape[0] == 80
    assert X_validation.shape[0] == 20
    assert X_train.shape[1] == X_validation.shape[1]
    assert np.isfinite(X_train.data).all()
    assert np.isfinite(X_validation.data).all()
    assert vectorizer.vocabulary_
    assert len(encoder.categories_) == 3
    assert set(clip.upper) == {"if_1", "upvote", "downvote"}
