# Comment Category Prediction

**Imbalanced text classification · tabular feature engineering · sparse NLP · LightGBM · stacking**

An individual Kaggle competition project that predicts one of four internal handling categories for user-generated comments. The solution combines comment text, engagement signals, timestamp metadata, platform-provided indicators and discussion-thread (`post_id`) structure.

> **Competition result:** the author reports a best public position of **30th** (approximately top 1.1%) and private position of **22nd** (approximately top 0.8%) among **2,744 participants**. The highest public and private scores visible in the supplied submission history came from different notebook versions: **0.84088 (Version 11, public)** and **0.83504 (Version 13, private)**. These are historical competition results, not results from the corrected baseline in this repository.

---

## Results at a glance

| Result | Value | Attribution |
|---|---:|---|
| Reported best public position | **30 / 2,744** | User-reported competition rank |
| Reported best private position | **22 / 2,744** | User-reported competition rank |
| Highest visible public score | **0.84088** | Kaggle notebook Version 11 |
| Highest visible private score | **0.83504** | Kaggle notebook Version 13 |
| Historical notebook OOF macro-F1 after thresholding | **0.83716** | Fully executed notebook snapshot (4) |
| Strongest historical Level 1 OOF macro-F1 | **0.80956** | LightGBM + sparse word TF-IDF |

The public and private highs above are intentionally attributed to separate submissions; they should not be represented as one submission achieving both scores. The historical notebook's OOF result is retained as a development result, with validation caveats documented below.

### Historical submission scores visible in the screenshots

| Notebook version | Public score | Private score |
|---|---:|---:|
| Version 11 | **0.84088** | 0.83450 |
| Version 13 | 0.84014 | **0.83504** |
| Version 15 | 0.84049 | 0.83293 |
| Version 16 | 0.84029 | 0.83285 |
| Version 17 | 0.83952 | 0.83271 |
| Version 12 | 0.84022 | 0.83326 |
| Version 8 | 0.83048 | 0.82133 |

![Visible Kaggle public and private scores by notebook version](figures/leaderboard_scores.png)

## Problem and dataset

The task is four-class classification. Each row contains a comment and associated metadata; the target `label` is the final category assigned by the platform. The competition description does not disclose semantic names for the four labels, so this repository refers to them as **Class 0–3** rather than inventing meanings.

| Split | Rows | Columns |
|---|---:|---:|
| Training | 198,000 | 15, including `label` |
| Test | 102,000 | 14, without `label` |

The training target distribution is substantially imbalanced:

| Class | Rows | Share |
|---|---:|---:|
| 0 | 114,173 | 57.66% |
| 1 | 15,918 | 8.04% |
| 2 | 62,440 | 31.54% |
| 3 | 5,469 | 2.76% |

Macro-F1 is therefore more informative than accuracy alone because each class contributes equally to the metric.

![Training target distribution](figures/class_distribution.png)

### Important dataset structure: discussion threads

The supplied data contains only **52 distinct `post_id` values** in training and **45** in test. Every test row's `post_id` is represented in the training set. The five largest training threads account for approximately **84.2%** of training rows; the six largest account for approximately **90.9%**.

This is a central competition-specific observation. Thread-level target statistics were explored because multiple comments from the same discussion thread share contextual information. It also creates an important validation distinction: random row-level validation estimates performance when a thread may already be represented in training; it does not estimate performance on entirely unseen threads.

![Largest discussion threads](figures/largest_post_ids.png)

### Data quality observations

- `race`, `religion` and `gender` are missing in 145,423 rows each (about 73.45%).
- Those three missingness masks are identical in the provided training data.
- One training comment is missing.
- There are 157 exact duplicate non-null comment strings in training.
- The date range in the supplied training data is 2022-04-29 through 2024-06-11 (UTC).

The category fields are retained as nominal categories. The corrected feature code derives sensitive-topic indicators from the category values, rather than treating arbitrary encoded integer values as ordered quantities.

See [`docs/data_dictionary.md`](docs/data_dictionary.md) for the competition-provided field descriptions.

## Historical modelling approach

The original competition notebook explored a multi-stage ensemble:

1. **55 engineered tabular features** covering engagement, timestamps, comment statistics, emoticons, interactions and post-level information.
2. **Text representations:** word TF-IDF (up to 100,000 features, 1–3 grams), character TF-IDF (up to 50,000 features, 2–6 grams), a combined sparse matrix and a smaller 20,000-feature word TF-IDF representation for LightGBM.
3. **TruncatedSVD:** 200 components on the combined text representation.
4. **Seven Level 1 model variants:** SGDClassifier, Logistic Regression, an absolute NB-log-ratio-weighted one-vs-rest Logistic Regression variant (NB-SVM-inspired), and four LightGBM variants.
5. **Level 2:** a three-seed LightGBM meta-learner with 334 constructed meta-features and adaptive sample weighting.
6. **Post-processing:** class-wise probability multipliers selected through threshold optimization.

The historical Level 1 results were:

| Model | Recorded OOF macro-F1 |
|---|---:|
| SGDClassifier — combined word/character TF-IDF | 0.70415 |
| Logistic Regression — word TF-IDF | 0.69096 |
| NB-log-ratio-weighted Logistic Regression (OvR) | 0.71320 |
| LightGBM — tabular | 0.66060 |
| LightGBM — tabular + SVD | 0.75720 |
| **LightGBM — tabular + sparse word TF-IDF** | **0.80956** |
| LightGBM — minority-focused tabular + SVD | 0.75846 |

The historical three-seed Level 2 result was 0.82988 OOF macro-F1. Threshold calibration produced a recorded 0.83716 OOF macro-F1. These are preserved as **historical notebook outputs**, not certified unbiased generalization estimates.

![Historical Level 1 model comparison](figures/historical_model_comparison.png)

## Validation audit: what changed in the corrected baseline

The fully executed competition notebook is preserved unchanged at [`archive/original_competition_solution.ipynb`](archive/original_competition_solution.ipynb). It is a historical record of the competition pipeline and its outputs, not the recommended clean implementation to copy without qualification.

The audit identified four material validation concerns:

1. **Self-inclusion in post-ID target encoding.** The original training-row features were calculated from post-level label aggregates that included the same row's label. The corrected helper uses inner-fold cross-fitting so each training row is encoded using other rows only.
2. **Global target information in fold features.** The original target-encoding fallback priors were computed from the full target vector. The corrected encoder estimates priors only from the relevant fit partition.
3. **Pre-CV text transforms.** The original TF-IDF vocabularies/IDF values and SVD were fitted on all training comments before the cross-validation folds. The corrected baseline fits its TF-IDF vectorizer and categorical encoder independently inside each outer training fold.
4. **Level 2 stacking contamination.** The original Level 2 folds were created over base-model OOF features that were generated in a separate CV scheme. Some Level 1 models producing meta-training features could have trained on rows held out by the Level 2 split. A nested stacking design is required for a clean estimate of the complete stacked system.

Two additional implementation details were corrected in the baseline:
- The original `has_sensitive` and `sensitive_cnt` flags used `LabelEncoder` values `> 0`; this incorrectly treated some real categories as absent and the `"none"` category as present. The corrected implementation checks the actual category values.
- The original `avg_word_len` and `avg_sent_len` calculations divided by `count + 1`, biasing their values downward. The corrected implementation uses guarded denominators.

The historical notebook also defines a preprocessing `Pipeline` but never fits or uses it; the cleaned repository does not repeat the original notebook's claim that the executed model pipeline used it. Its NB-SVM-inspired model takes the absolute value of the log-count ratios, so the historical comparison is labelled as absolute NB-log-ratio-weighted Logistic Regression rather than canonical NB-SVM.

The historical result is not erased by these findings. The leaderboard scores are actual reported competition scores from the supplied screenshots. The validation concerns mean the original OOF figures should be presented with their methodology caveats.

## Corrected reproducible baseline

This repository includes a **leakage-aware LightGBM + sparse TF-IDF baseline**. It is a separate experiment and must be scored independently.

The baseline:
- fits 99th-percentile clipping cutoffs on each outer training fold only;
- fits one-hot category encoding on each outer training fold only;
- fits word TF-IDF on each outer training fold only;
- creates inner-fold cross-fitted post-ID target features for the outer training rows;
- uses outer-training labels only to encode outer validation rows;
- reports macro-F1, accuracy, fold results and best iteration counts.

It deliberately does **not** claim to reproduce the historical seven-model stack or its Kaggle leaderboard scores. The corrected baseline is the reproducibility foundation; nested multi-model stacking can be added after its independently measured results are available.

### Setup

Use Python 3.10 or later. Create an environment:

```bash
python -m venv .venv
```

Activate it, then install dependencies:

```bash
pip install -r requirements.txt
```

Obtain `train.csv` and, optionally, `test.csv` from the original Kaggle competition and place them in `data/`. The dataset files are intentionally excluded from this repository.

### Run a quick smoke experiment

This uses a stratified subset and reduced vocabulary/model size. Its score is only a code-path smoke test and must not be reported as a competition result.

```bash
python -m src.train_baseline \
  --train data/train.csv \
  --folds 2 \
  --inner-folds 3 \
  --quick-rows 6000 \
  --max-features 4000 \
  --min-df 2 \
  --n-estimators 120 \
  --early-stopping-rounds 20
```

### Run the full corrected baseline

```bash
python -m src.train_baseline \
  --train data/train.csv \
  --test data/test.csv \
  --folds 5 \
  --inner-folds 5 \
  --max-features 20000 \
  --n-estimators 1200
```

The full run is CPU-intensive. It saves metrics and OOF probabilities under `outputs/`; when `--test` is supplied it also writes a sample-format `submission.csv`.

### Tests

```bash
pytest -q
```

The tests check the corrected sensitive-topic logic, empty-text safety, finite feature values, cross-fitted target-encoding shape, and protection against a unique post ID encoding its own label. The 6,000-row smoke run completed with 0.67508 OOF macro-F1; this is recorded solely as an execution check, not a model-performance claim ([details](reports/quick_smoke_test.md)).

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── pyproject.toml
├── archive/
│   └── original_competition_solution.ipynb
├── data/
│   └── README.md
├── docs/
│   ├── data_dictionary.md
│   ├── feature_engineering.md
│   ├── project_audit.md
│   ├── publishing.md
│   └── validation_audit.md
├── figures/
│   ├── class_distribution.png
│   ├── historical_model_comparison.png
│   ├── largest_post_ids.png
│   └── leaderboard_scores.png
├── notebooks/
│   └── README.md
├── outputs/
│   └── .gitkeep
├── reports/
│   ├── data_profile.json
│   ├── historical_oof_results.csv
│   ├── leaderboard_scores.csv
│   └── quick_smoke_test.md
├── src/
│   ├── __init__.py
│   ├── features.py
│   ├── metrics.py
│   ├── schema.py
│   ├── target_encoding.py
│   └── train_baseline.py
└── tests/
    ├── test_features.py
    ├── test_target_encoding.py
    └── test_train_baseline.py
```

## Reproducibility and scope

- The original fully executed Kaggle notebook is archived unchanged.
- The original competition CSV files are not included.
- Historical leaderboard scores and historical OOF metrics are separately labelled.
- The corrected baseline is a new experiment; its score must not be conflated with the old notebook or leaderboard submissions.
- No external training data is required. The original project used the competition-provided dataset.

## Competition reference

The project was completed as an individual Machine Learning Practice project. The original project guidelines required EDA, at least three model approaches, CPU-only notebook execution and no external training data. The fully executed notebook metadata records no accelerator and one competition data source.

---
**Author:** Vihaan Bhambhani
