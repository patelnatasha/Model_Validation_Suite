# Robust Model Validation Suite with Regularization Experiments

A beginner-friendly Python project that trains and compares three neural network
models on the Breast Cancer Wisconsin dataset:

- Baseline neural network
- Neural network with Dropout
- Neural network with L2 weight regularization

Early stopping is also used during training to reduce unnecessary epochs.

## Project structure

```text
Model_Validation_Suite/
├── model_validation.py
├── requirements.txt
├── README.md
└── results/
    └── (generated after running the project)
```

## Requirements

- Python 3.9 or newer
- Internet connection for installing packages
- A computer with enough memory to run TensorFlow

## Setup on Windows

Open PowerShell or Command Prompt in this project folder.

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```powershell
python model_validation.py
```

The program downloads no external dataset. It loads the Breast Cancer Wisconsin
dataset included with scikit-learn.

## Data split and preprocessing

The data is split into:
- 64% training
- 16% validation
- 20% testing

`StandardScaler` is fitted only on the training data. The same scaler is then
used to transform validation and test data, which helps prevent data leakage.

## Experiments

| Model | Regularization |
|---|---|
| Baseline | No dropout or L2 penalty |
| Dropout | Dropout rate of 0.30 |
| L2 | L2 penalty of 0.001 |

All models use the same general network structure, optimizer, training limit,
and early-stopping callback so their results can be compared more fairly.

## Generated files

After a successful run, the `results/` folder contains:

- `learning_curves.png` - training and validation loss curves
- `model_comparison.png` - test accuracy, precision, recall, and F1 comparison
- `confusion_matrix.png` - confusion matrix for the dropout model
- `model_comparison.csv` - metric table
- `experiment_report.txt` - short automatically generated report

These files are created by running the program; they are not pre-filled sample
results.

## How to interpret the results

Overfitting may be present when training loss continues to decrease while
validation loss stops decreasing or begins to increase. Dropout and L2
regularization can help reduce this gap. Early stopping restores the model
weights from the epoch with the best validation loss.

Do not assume one technique will always win. Compare the learning curves and
test metrics from your own run.

## Important note

This is an educational classification example, not a medical diagnostic tool.
