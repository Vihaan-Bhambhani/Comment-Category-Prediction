# Project audit and experiment provenance

## Canonical historical notebook

The canonical historical snapshot is the fully executed uploaded notebook:

`24f1002825-notebook-t12026 (4)(20261210-070419).ipynb`

It is copied byte-for-byte to `archive/original_competition_solution.ipynb`. Its recorded Kaggle metadata includes:
- Python 3.12.12;
- accelerator: `none`;
- GPU enabled: `false`;
- one declared data source, of type `competition`;
- runtime: 22,159.77 seconds (approximately 6 hours 9 minutes);
- notebook exception: `null`.

The notebook metadata has internet enabled. The reviewed notebook source does not contain external data-download or API calls; the declared data source is the competition dataset.

## Uploaded notebook versions

| Uploaded artifact | Code / execution finding | Treatment |
|---|---|---|
| Notebook `(4)` uploaded 10 Dec | Fully executed; no recorded cell error; includes EDA, seven base models, Level 2, thresholding and submission | Canonical historical snapshot |
| Notebook `(5)` | Fully executed; shares the same main modelling design; outputs differ slightly | Historical experiment, not archived as canonical |
| Notebook `(6)` | Final cell records `NameError: TOTAL_START is not defined` | Incomplete run; not canonical |
| Notebook `(7)` | Contains an unrelated Iris experiment before the project workflow | Not canonical |
| Earlier `(4)` upload from September | Same code hash as `(6)` and has the same final-cell `NameError` | Earlier incomplete snapshot |
| `ag1203_v2.ipynb` | Two unexecuted cells; no execution counts or outputs; proposes additional experiments | Unverified proposal; no score claim |

## Historical full-notebook results

The canonical notebook records:
- 55 tabular features;
- word TF-IDF: up to 100,000 features, 1–3 grams;
- character TF-IDF: up to 50,000 features, 2–6 character grams;
- smaller word TF-IDF for LightGBM: up to 20,000 features, 1–2 grams;
- 200 TruncatedSVD components (12.4% cumulative variance explained);
- 8 post-ID target features;
- seven Level 1 model variants;
- 334 Level 2 meta-features;
- three Level 2 seeds: 42, 99 and 2024;
- historical Level 2 multi-seed OOF macro-F1: 0.82988;
- historical thresholded OOF macro-F1: 0.83716;
- final submission shape: 102,000 rows and two columns (`ID`, `label`).

These figures are copied from notebook outputs and are not recalculated by the corrected baseline.

## Milestone scripts and academic appendix

The uploaded `milestone_solutions.py` and `milestone_solutions_v2.py` contain solutions to the course's milestone questions, not the final competition model. They are useful academic records but are intentionally excluded from the focused portfolio repository. The fully executed notebook archive retains its original milestone appendix unchanged.

## Competition results

The visible submission screenshots show that:
- Version 11 has the highest visible public score, 0.84088;
- Version 13 has the highest visible private score, 0.83504.

Those highs belong to different submissions. The author reports the best competition positions as public #30 and private #22 among 2,744 participants. The positions are user-provided context; the screenshots themselves show scores but not the ranks.


## Snapshot integrity

The archived historical notebook is a byte-for-byte copy of the uploaded fully executed file. Its SHA-256 is:

`bee63e6e43d670f94ce47e123f6941412e7deea3915f630716e2ad95c6baee8a`

The quick smoke-test configuration and its results are recorded in [`../reports/quick_smoke_test.md`](../reports/quick_smoke_test.md).
