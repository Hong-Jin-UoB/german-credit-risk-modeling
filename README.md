# German Credit Risk Modeling

A reproducible credit risk study comparing XGBoost with a compact neural network that learns entity embeddings for categorical fields. Both models are evaluated on the same 200-record test set, allowing their default-detection trade-offs to be compared directly.

The project focuses on a practical modelling question: which approach is more useful when missed defaults matter more than overall accuracy? The embedding network identified more default cases and achieved the higher ROC-AUC, while XGBoost produced higher accuracy and precision with direct SHAP explanations.

## Data and risk framing

The dataset contains 1,000 credit records, 16 predictors and a binary default target. There are 700 non-default records and 300 default records, so accuracy alone can favour the majority class.

Both models use balanced class weights to give default cases more influence during training without generating synthetic records. Performance is reported with accuracy, precision, default recall, F1 and ROC-AUC at a fixed 0.5 classification threshold.

## Evaluation design

The workflow keeps model development separate from final evaluation:

- 640 records are used for neural network fitting;
- 160 records form a validation set for early stopping and epoch selection;
- 200 stratified records are held back for the final comparison.

XGBoost preprocessing and parameter selection take place inside three-fold cross-validation on the 800-record training partition. The search evaluates 16 parameter combinations and reaches a best cross-validated ROC-AUC of 0.7776.

The neural network selects its training duration on the validation set, with epoch 15 recording the best validation ROC-AUC. A fresh 4,288-parameter model is then fitted to the full training partition for that duration. The test set is not used for preprocessing, parameter selection, early stopping or threshold choice.

Random seeds are fixed across Python, NumPy, scikit-learn, XGBoost and TensorFlow so the split, training path and saved results can be reproduced.

## Held-out model comparison

| Model | Accuracy | Precision | Default recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| XGBoost | 0.7000 | 0.5000 | 0.6500 | 0.5652 | 0.7687 |
| Entity-embedding network | 0.6850 | 0.4835 | 0.7333 | 0.5828 | 0.7952 |

### Entity-embedding network

The embedding network achieved the higher ROC-AUC and F1 score. It identified 44 of the 60 default cases in the test set, compared with 39 for XGBoost. This raises default recall by 8.33 percentage points and detects five additional high-risk records at the fixed threshold.

The model learns a small dense representation for each categorical field instead of expanding every category into an independent one-hot column. Its result shows that a compact embedding architecture can improve risk ranking and default capture on mixed-type credit data.

### XGBoost

XGBoost achieved 70.0% accuracy and 50.0% precision, the higher values on both measures. It provides a competitive tabular benchmark while retaining a direct path to feature-level explanation through TreeSHAP.

The two results support different priorities. The embedding network offers the more defensive choice when missed defaults carry the greater cost. XGBoost offers the more selective prediction rule at the same threshold and makes individual feature effects easier to inspect.

## SHAP feature analysis

The SHAP analysis groups one-hot encoded categories back into their original fields before calculating mean absolute impact. The three leading XGBoost feature groups are:

| Feature group | Mean absolute SHAP value |
|---|---:|
| `checking_balance` | 0.8473 |
| `months_loan_duration` | 0.3903 |
| `credit_history` | 0.3725 |

This connects the model comparison with an auditable account of which fields drive predicted default probability. SHAP values explain the fitted model's output; they are not causal estimates.

## Repository contents

```text
german-credit-risk-modeling/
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

Restart the kernel and run the cells from top to bottom to reproduce the saved results.

## Data source

The repository contains a readable version of the Statlog German Credit Data with descriptive field names and category labels. It contains no names, account numbers, addresses, email addresses or telephone numbers.

Hofmann, H. (1994). [Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data). UCI Machine Learning Repository. DOI: [10.24432/C5NC77](https://doi.org/10.24432/C5NC77). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

This repository is a comparative modelling project and is not intended for lending decisions.
