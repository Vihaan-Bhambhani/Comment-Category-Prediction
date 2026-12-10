# Notebooks

`../archive/original_competition_solution.ipynb` is the fully executed historical competition notebook, preserved unchanged with its outputs and Kaggle metadata.

The corrected portfolio pipeline is modular and lives under `../src/`. Run it from the repository root:

```bash
python -m src.train_baseline --train data/train.csv
```

The original notebook contains a milestone-solutions appendix at its end. That appendix is preserved for provenance; the focused source modules are the recommended place to inspect the corrected feature engineering and validation logic.
