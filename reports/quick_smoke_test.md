# Corrected baseline smoke-test record

## Environment and configuration

- Date: 2026-12-10
- Input: supplied competition `train.csv`
- Mode: **quick smoke test**, not a competition experiment
- Stratified subset: 6,000 rows
- Outer folds: 2
- Inner folds for post-ID target encoding: 3
- TF-IDF vocabulary cap: 4,000 word features
- Minimum document frequency: 2
- Maximum estimators: 120
- Early-stopping patience: 20
- LightGBM jobs: 2

## Result

| Metric | Value |
|---|---:|
| Quick OOF macro-F1 | 0.67508 |
| Quick OOF accuracy | 0.87483 |
| Fold 1 macro-F1 | 0.67217 |
| Fold 2 macro-F1 | 0.67738 |
| Best iterations | 85, 93 |
| Matrix width | 4,076–4,077 |

## Interpretation

This verifies that the corrected baseline can:
1. load the competition CSV schema;
2. fit fold-specific clipping, one-hot encoding and TF-IDF;
3. construct inner-cross-fitted `post_id` features;
4. fit LightGBM on the combined sparse matrix;
5. create outer-fold predictions and calculate metrics;
6. write a metrics JSON and compressed OOF predictions.

This score is **not comparable** with the full 198,000-row competition notebook or the Kaggle leaderboard. It uses a small stratified subset, two outer folds, a reduced text vocabulary and a short training budget. It is a code-path smoke test only.


## Synthetic train-to-submission integration check

A separate schema-compatible synthetic fixture (1,200 labelled rows and 160 test rows) was used to exercise the optional `--test` path:
- 2 outer folds and 2 inner encoding folds;
- a 100-feature TF-IDF cap and 30 estimators;
- OOF macro-F1 and accuracy were both 1.000 on the deliberately separable synthetic fixture;
- the script wrote a 160-row `submission.csv` with the expected `ID,label` columns.

This synthetic score is only a software integration check. It is not evidence of competition performance.
