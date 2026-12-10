# Validation and methodology audit

## Purpose

This document distinguishes the historical competition pipeline from the corrected baseline. It records validation limitations found in the fully executed notebook `archive/original_competition_solution.ipynb`.

## 1. Self-inclusion in post-ID target encoding

In the original Level 1 code, training rows were encoded with:

```python
pid_tr = compute_pid_features(tr_idx, y, post_ids_train[tr_idx])
```

The feature builder aggregates labels from `tr_idx` by `post_id`, then maps those statistics back to the same rows. A row's own label therefore contributes to its own target-encoded values.

The validation rows use the same `tr_idx` aggregate, so their labels are not directly included. The problem is the train/validation representation mismatch: training encodings contain the row's own outcome, while validation encodings do not.

**Corrected approach:** `cross_fit_target_encode()` partitions the outer training data into inner folds. Each inner holdout is encoded using labels from the other inner folds only. The outer validation set is encoded from the complete outer training partition. Test encodings are fitted from all labelled training rows.

## 2. Global target priors

The original code computed `global_mean` and `global_class_priors` from the complete target vector before outer CV. Those quantities were then used in the target encoder for each fold.

**Corrected approach:** the encoder computes global priors from only the labels supplied to its `fit()` method. Outer validation labels cannot affect fallback features for that fold.

## 3. Text vocabulary and SVD fit before CV

The original notebook fitted word TF-IDF, character TF-IDF, smaller word TF-IDF and TruncatedSVD using all training comments before constructing the outer five folds. Validation-fold text therefore contributed to:
- vocabulary selection;
- inverse-document-frequency values;
- SVD components.

This is unsupervised validation exposure rather than direct label leakage, but it weakens the independence of OOF estimates.

**Corrected approach:** the corrected baseline fits the TF-IDF vectorizer separately within each outer training fold and transforms that fold's validation data with the fitted vectorizer. The baseline does not use SVD.

## 4. Level 2 stacking split mismatch

The original Level 1 base-model OOF predictions were generated using one five-fold scheme. A separate set of five-fold schemes (three random seeds) was then applied to the Level 2 meta-feature matrix.

For a Level 2 validation fold, some Level 1 predictions used as meta-training features may have been produced by base models trained on rows belonging to that Level 2 validation fold. Thus the Level 2 validation labels can influence some meta-training features indirectly through Level 1 model fitting.

The original Level 2 OOF score is therefore not a fully independent estimate of the complete stack.

**Corrected approach:** the current reproducible baseline evaluates a single LightGBM model with one outer CV layer and inner cross-fitting only for the post-ID target features. A future corrected stack should use nested stacking: generate Level 1 meta-training features entirely within each outer meta-training partition, then evaluate on the untouched outer validation partition.

## 5. Threshold calibration

The original notebook optimized class-wise probability multipliers on subsets of the OOF prediction matrix, then also reported the selected median multipliers evaluated on the full OOF matrix used during the search. The resulting 0.83716 score is a historical tuned OOF score, not an independent final holdout estimate.

The fold-specific validation scores from threshold optimization are useful context, but the selection and reporting procedure still warrants caution.

## 6. Feature-engineering correction

The original implementation label-encoded `race`, `religion` and `gender` and then used the numerical condition `encoded_value > 0` to determine whether a sensitive topic was present. LabelEncoder values are category identifiers, not semantic presence flags. Depending on alphabetical order, a real category could be encoded as zero while `"none"` could have a positive code.

The corrected feature code determines presence from the original category string after normalizing missing and blank values to `"none"`.

The original average word and sentence length features used `count + 1` denominators. The corrected version uses a zero-safe denominator based on the actual count.

## Interpretation

These findings do not invalidate the recorded Kaggle submissions. They do constrain what can be claimed from the historical OOF metrics. The original competition scores should be presented as observed leaderboard outcomes; the original OOF values should be labelled as recorded development metrics with the limitations above. Corrected baseline scores must be generated independently and reported separately.


## 7. NB-SVM naming and implementation

The historical notebook labels its one-vs-rest weighted Logistic Regression model as NB-SVM. However, the fold-level weight vector is constructed with `np.abs(nb_ratios_fold[c])`. Canonical NB-SVM uses the signed Naive Bayes log-count ratio; taking its absolute value removes the direction of the class association.

For historical reporting, this repository calls the model **absolute NB-log-ratio-weighted Logistic Regression (OvR)** or an **NB-SVM-inspired variant**, not a canonical NB-SVM implementation.

## 8. Unused preprocessing pipeline

The historical notebook creates a `Pipeline` containing `SimpleImputer` and `StandardScaler`, but the object is not fitted or used by the model training code. The notebook's introductory markdown says preprocessing uses sklearn Pipelines; that statement overstates the executed implementation. The corrected baseline uses explicit fold-local fitted preprocessing objects and does not claim that the historical pipeline was active.
