# German Credit Risk Modeling

This project compares two classification approaches on the German Credit dataset: an XGBoost model and a neural network with entity embeddings for categorical features. Both models are evaluated on the same held-out test set of 200 records.

The notebook covers data checks, mixed-type preprocessing, class imbalance, cross-validated model selection, neural network early stopping, test-set evaluation, and SHAP feature analysis.

## Evaluation design

- The dataset is split into 80% training data and 20% test data with stratification.
- XGBoost preprocessing is fitted inside three-fold cross-validation on the training set.
- The neural network uses a validation split from the training data to select its training duration, then trains a fresh model on the full training set.
- Class weights handle the 70:30 target imbalance. The test set is not used for preprocessing, model selection, early stopping, or threshold choice.
- Random seeds are fixed for Python, NumPy, scikit-learn, XGBoost, and TensorFlow.

## Results

The clean notebook run produced these held-out test metrics at a fixed 0.5 classification threshold:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| XGBoost | 0.7000 | 0.5000 | 0.6500 | 0.5652 | 0.7687 |
| Entity-embedding network | 0.6850 | 0.4835 | 0.7333 | 0.5828 | 0.7952 |

The embedding network recorded the higher ROC-AUC and default recall. XGBoost recorded the higher accuracy and precision. This comparison shows how the two models make different trade-offs on the same test observations.

The XGBoost SHAP analysis ranked `checking_balance`, `months_loan_duration`, and `credit_history` as the three leading feature groups by mean absolute SHAP value. These values describe the fitted model's predictions rather than causal effects.

## Repository contents

```text
.
├── data/
│   └── german_credit.csv
├── .gitignore
├── README.md
├── german_credit_risk_modeling.ipynb
└── requirements.txt
```

## Run the notebook

The project was tested with Python 3.12.10.

```bash
python -m venv .venv
```

Activate the environment:

```bash
# macOS or Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the dependencies and start Jupyter:

```bash
python -m pip install -r requirements.txt
jupyter notebook german_credit_risk_modeling.ipynb
```

Restart the kernel and run all cells from top to bottom to reproduce the saved results.

## Data source

The repository contains 1,000 records with 16 predictors and a binary default target. It is a readable version of the Statlog German Credit Data with descriptive field names and category labels. The data contains no names, account numbers, addresses, email addresses, or telephone numbers.

Hofmann, H. (1994). [Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data). UCI Machine Learning Repository. DOI: [10.24432/C5NC77](https://doi.org/10.24432/C5NC77). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

This repository is a comparative modeling project. It is not intended for lending decisions.
