"""Leakage-aware TF-IDF + LightGBM baseline.

This is a corrected, reproducible baseline—not a re-run of the historical
seven-model stack. All fitted preprocessing is contained within each outer
training fold. Post-ID features for outer-training rows are inner-cross-fitted.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import f1_score

from src.features import (
    CATEGORY_COLUMNS,
    engineer_numeric_features,
    fit_clip_bounds,
    get_comments,
)
from src.metrics import classification_metrics
from src.schema import load_competition_data
from src.target_encoding import PostTargetEncoder, cross_fit_target_encode

LOGGER = logging.getLogger("comment_category")


def make_matrix(train_frame, other_frame, inner_folds, seed, max_features, min_df):
    """Fit fold-local preprocessors on train_frame and transform both frames."""
    clip = fit_clip_bounds(train_frame, quantile=0.99)
    X_num_train, X_cat_train = engineer_numeric_features(train_frame, clip)
    X_num_other, X_cat_other = engineer_numeric_features(other_frame, clip)

    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=True,
        dtype=np.float32,
    )
    X_cat_train_sp = encoder.fit_transform(X_cat_train)
    X_cat_other_sp = encoder.transform(X_cat_other)

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=0.98,
        sublinear_tf=True,
        strip_accents="unicode",
        dtype=np.float32,
    )
    comments_train = get_comments(train_frame)
    comments_other = get_comments(other_frame)
    X_text_train = vectorizer.fit_transform(comments_train)
    X_text_other = vectorizer.transform(comments_other)

    y_train = train_frame["label"].to_numpy(dtype=np.int64)
    ids_train = train_frame["post_id"].to_numpy()
    ids_other = other_frame["post_id"].to_numpy()

    X_pid_train = cross_fit_target_encode(
        ids_train, y_train, n_splits=inner_folds, random_state=seed
    )
    pid_encoder = PostTargetEncoder().fit(ids_train, y_train)
    X_pid_other = pid_encoder.transform(ids_other)

    X_train = hstack(
        [
            csr_matrix(X_num_train.to_numpy(dtype=np.float32)),
            X_cat_train_sp.tocsr(),
            csr_matrix(X_pid_train),
            X_text_train.tocsr(),
        ],
        format="csr",
        dtype=np.float32,
    )
    X_other = hstack(
        [
            csr_matrix(X_num_other.to_numpy(dtype=np.float32)),
            X_cat_other_sp.tocsr(),
            csr_matrix(X_pid_other),
            X_text_other.tocsr(),
        ],
        format="csr",
        dtype=np.float32,
    )
    return X_train, X_other, vectorizer, encoder, clip


def run_cross_validation(
    frame: pd.DataFrame,
    n_splits: int = 5,
    inner_folds: int = 5,
    random_state: int = 42,
    max_features: int = 20_000,
    min_df: int = 3,
    n_estimators: int = 1200,
    early_stopping_rounds: int = 100,
    n_jobs: int = -1,
) -> tuple[dict, np.ndarray, list[int]]:
    y = frame["label"].to_numpy(dtype=np.int64)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof = np.zeros((len(frame), 4), dtype=np.float32)
    best_iterations = []
    fold_results = []

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(np.zeros(len(y)), y), 1):
        fold_train = frame.iloc[train_idx].reset_index(drop=True)
        fold_valid = frame.iloc[valid_idx].reset_index(drop=True)
        y_train = fold_train["label"].to_numpy(dtype=np.int64)
        y_valid = fold_valid["label"].to_numpy(dtype=np.int64)

        LOGGER.info("Fold %d/%d: fitting fold-local preprocessing", fold, n_splits)
        X_train, X_valid, *_ = make_matrix(
            fold_train,
            fold_valid,
            inner_folds=inner_folds,
            seed=random_state + fold,
            max_features=max_features,
            min_df=min_df,
        )

        model = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=4,
            n_estimators=n_estimators,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=30,
            colsample_bytree=0.75,
            subsample=0.8,
            subsample_freq=1,
            reg_alpha=0.1,
            reg_lambda=1.0,
            class_weight="balanced",
            random_state=random_state + fold,
            n_jobs=n_jobs,
            verbosity=-1,
        )
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_valid, y_valid)],
            eval_metric="multi_logloss",
            callbacks=[
                lgb.early_stopping(early_stopping_rounds, verbose=False),
                lgb.log_evaluation(0),
            ],
        )
        probabilities = model.predict_proba(X_valid)
        oof[valid_idx] = probabilities
        best_iteration = int(model.best_iteration_ or n_estimators)
        best_iterations.append(best_iteration)
        fold_score = float(f1_score(y_valid, probabilities.argmax(axis=1), average="macro"))
        fold_results.append(
            {
                "fold": fold,
                "macro_f1": fold_score,
                "best_iteration": best_iteration,
                "train_rows": len(train_idx),
                "validation_rows": len(valid_idx),
                "matrix_shape": list(X_train.shape),
                "text_features": int(X_train.shape[1]),
            }
        )
        LOGGER.info(
            "Fold %d macro-F1=%.5f | best_iteration=%d | matrix=%s",
            fold, fold_score, best_iteration, X_train.shape
        )

    summary = classification_metrics(y, oof)
    summary["folds"] = fold_results
    summary["mean_fold_macro_f1"] = float(np.mean([item["macro_f1"] for item in fold_results]))
    summary["std_fold_macro_f1"] = float(np.std([item["macro_f1"] for item in fold_results]))
    summary["n_splits"] = n_splits
    summary["inner_target_encoding_folds"] = inner_folds
    return summary, oof, best_iterations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, help="Path to competition train.csv")
    parser.add_argument("--test", default=None, help="Optional path to competition test.csv")
    parser.add_argument("--output-dir", default="outputs", help="Directory for metrics and predictions")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-features", type=int, default=20_000)
    parser.add_argument("--min-df", type=int, default=3)
    parser.add_argument("--n-estimators", type=int, default=1200)
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    parser.add_argument("--quick-rows", type=int, default=0,
                        help="Optional stratified row cap for smoke testing only.")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    train, test = load_competition_data(args.train, args.test)

    if args.quick_rows:
        if args.quick_rows < args.folds * 4:
            raise ValueError("--quick-rows is too small for the requested folds.")
        train, _ = train_test_split(
            train,
            train_size=args.quick_rows,
            random_state=args.seed,
            stratify=train["label"],
        )
        train = train.reset_index(drop=True)
        LOGGER.warning(
            "QUICK MODE: using %d stratified training rows. Do not report this score as a competition result.",
            len(train),
        )

    results, oof, best_iterations = run_cross_validation(
        train,
        n_splits=args.folds,
        inner_folds=args.inner_folds,
        random_state=args.seed,
        max_features=args.max_features,
        min_df=args.min_df,
        n_estimators=args.n_estimators,
        early_stopping_rounds=args.early_stopping_rounds,
        n_jobs=args.n_jobs,
    )
    results["best_iterations"] = best_iterations
    results["median_best_iteration"] = int(np.median(best_iterations))
    results["training_rows"] = int(len(train))
    results["feature_engineering"] = {
        "numeric_feature_count": 52,
        "categorical_columns_one_hot_encoded": list(CATEGORY_COLUMNS),
        "text": "word TF-IDF, 1-2 grams, fold-local vocabulary and IDF",
        "post_id": "inner-fold cross-fitted target encoding with smoothing",
        "sensitive_flags": "derived from original category values, not arbitrary integer codes",
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "baseline_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    np.savez_compressed(
        output_dir / "oof_predictions.npz",
        probabilities=oof,
        labels=train["label"].to_numpy(dtype=np.int64),
    )

    LOGGER.info("OOF macro-F1=%.5f | accuracy=%.5f",
                results["macro_f1"], results["accuracy"])
    LOGGER.info("Metrics written to %s", output_dir / "baseline_metrics.json")

    if test is not None and not args.quick_rows:
        # Fit final fold-local components on all labelled data. Target features
        # used to fit the model remain cross-fitted; test rows use all train labels.
        X_train, X_test, vectorizer, encoder, clip = make_matrix(
            train,
            test,
            inner_folds=args.inner_folds,
            seed=args.seed + 10_000,
            max_features=args.max_features,
            min_df=args.min_df,
        )
        final_iterations = max(50, int(np.median(best_iterations)))
        final_model = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=4,
            n_estimators=final_iterations,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=30,
            colsample_bytree=0.75,
            subsample=0.8,
            subsample_freq=1,
            reg_alpha=0.1,
            reg_lambda=1.0,
            class_weight="balanced",
            random_state=args.seed,
            n_jobs=args.n_jobs,
            verbosity=-1,
        )
        final_model.fit(X_train, train["label"].to_numpy(dtype=np.int64))
        test_probabilities = final_model.predict_proba(X_test)
        predictions = test_probabilities.argmax(axis=1)
        submission = pd.DataFrame(
            {"ID": np.arange(1, len(test) + 1), "label": predictions.astype(int)}
        )
        submission.to_csv(output_dir / "submission.csv", index=False)
        LOGGER.info("Submission written to %s", output_dir / "submission.csv")


if __name__ == "__main__":
    main()
