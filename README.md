# ClinVar Conflicting Variants — CS6140 Final Project

**Author:** Rohan Skaria (Group 6)
**Course:** CS6140

## How to Run

### 1. Install Python dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost jupyter nbconvert
```

Tested with Python 3.13.5, scikit-learn 1.8.0, XGBoost 3.2.0, pandas 3.0.0, NumPy 2.4.1.

### 2. Download the dataset

1. Go to https://www.kaggle.com/datasets/kevinarvai/clinvar-conflicting
2. Sign in to Kaggle and click "Download"
3. Unzip and place `clinvar_conflicting.csv` in a `FinalProject/` directory

## Run the notebook

```bash
jupyter nbconvert --to notebook --execute --inplace CourseProject_RohanSkaria.ipynb
```

Or open it interactively:

```bash
jupyter notebook CourseProject_RohanSkaria.ipynb
```

Running end-to-end produces:
- `ablation_study.png`
- `confusion_matrices.png`
- `feature_importance.png`
- `learning_curve.png`
- `roc_curves.png`

## Reproducibility

Random seed `170` is applied to NumPy and all model constructors. The same seed with the same dataset reproduces the results in the report.
