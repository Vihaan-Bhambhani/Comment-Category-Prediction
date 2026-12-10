# Repository publishing and data policy

The public portfolio repository is:

**[Vihaan-Bhambhani/Comment-Category-Prediction](https://github.com/Vihaan-Bhambhani/Comment-Category-Prediction)**

The repository is already published on the `main` branch. This document records the expected local workflow for future updates.

## Clone

```bash
git clone https://github.com/Vihaan-Bhambhani/Comment-Category-Prediction.git
cd Comment-Category-Prediction
```

## Update

After making and testing changes locally:

```bash
git status
git add README.md docs src tests
git commit -m "Describe the change"
git push
```

Review `git status` before committing. Do not add the original competition `train.csv` or `test.csv`, private Kaggle credentials, local outputs, or generated model artefacts.

## Competition data

The competition CSVs are intentionally excluded from Git. Obtain them through the original Kaggle competition using the account and access provided for the project, then place them in `data/` locally. The `.gitignore` excludes CSV files in the project root and `data/` while allowing the small curated CSV result summaries under `reports/`.

## Historical and corrected results

- `archive/original_competition_solution.ipynb` is the preserved historical notebook snapshot.
- `reports/leaderboard_scores.csv` records the visible historical submission scores.
- `src/` contains the separate corrected baseline.
- New scores from corrected experiments must be recorded separately and must not be attributed to historical Kaggle submissions.

The repository's GitHub Actions workflow runs the synthetic test suite on pushes and pull requests. Full competition training is a deliberate local experiment and is not run in CI.
