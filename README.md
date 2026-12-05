# Titanic Survival Prediction Using Logistic Regression

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-orange.svg)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458.svg)](https://pandas.pydata.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Data%20Viz-3F4F75.svg)](https://plotly.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

### The Problem It Solves
Historical emergency records contain incomplete demographic information, missing fields, and disparate categorical factors that obscure which attributes determined survival. Understanding the odds of survival in disaster evacuation scenarios requires statistical modeling rather than intuition. This project builds a binary classification pipeline to predict passenger survival probabilities accurately.

### How It Solves It
Implements a Logistic Regression model after cleaning the data (dropping the 2 rows with no `Embarked`, median-imputing `Age`), One-Hot Encoding the categorical features (`Sex`, `Embarked`) and keeping the features chosen by correlation with survival, reaching an **ROC-AUC of 0.8203** and **79.78% overall test accuracy**.

---

### Quick Summary: What It Has Done & What It Does
*(Fast overview for users who want the essential takeaways without reading the full report)*

- **What It Has Done**:
  - Dropped the 2 passengers with no `Embarked` value (889 rows remain), imputed missing ages with the median, and removed `Cabin` (687 missing values) plus the free-text `Name` and `Ticket` columns.
  - One-Hot Encoded `Sex` and `Embarked`, then kept 5 model features: `Parch`, `Fare`, `Sex_female`, `Embarked_C` and `Embarked_Q` (`Pclass`, `Age` and `SibSp` were dropped at the feature-selection step).
  - Trained a sigmoid-based Logistic Regression classifier on an 80/20 split (711 training / 178 test passengers, `random_state=42`).
  - Evaluated decision boundaries, achieving **72.60% Precision**, **76.81% Recall**, and **0.8203 ROC-AUC**.
- **What It Does**:
  - Evaluates any passenger profile and outputs the exact probability of survival.
  - Highlights demographic priorities during evacuations (most clearly the survival advantage of women; `Sex_female` has the strongest correlation with survival, r = 0.54).

---

## Model Performance & Confusion Matrix

| Metric | Score / Value | Interpretation |
| :--- | :--- | :--- |
| **Accuracy** | **79.78%** | Overall correct survival classifications |
| **ROC-AUC Score** | **0.8203** | Good separability between survivors and casualties |
| **Recall (Sensitivity)** | **76.81%** | Successfully identified 53 out of 69 true survivors |
| **Precision** | **72.60%** | Reliability of positive survival predictions |

```mermaid
flowchart LR
    Data["Raw Manifest Data<br/>(891 records)"] --> Clean["Median Imputation &<br/>Categorical Encoding"]
    Clean --> Train["Logistic Regression<br/>Training"]
    Train --> Eval["Accuracy: 79.78%<br/>ROC-AUC: 0.8203"]
```

---

## Known Limitations

The results above are reported exactly as the notebook produced them. Some steps of the analysis can make them an unreliable estimate of performance on new data; these are the changes to make when the notebook is next re-run:

- **Feature selection on all rows.** Features are chosen by their correlation with `Survived` computed on all 889 rows, including the test passengers. Select features using the training split only (or with cross-validation).
- **`Pclass` is dropped.** Passenger class has the second-strongest correlation with survival in the notebook (r = -0.34) but is removed together with `Age` and `SibSp`. Adding it back is the most obvious way to try to improve the model.
- **Imputation fitted on all rows.** The `Age` median is computed before the split. It has no effect on the current model because `Age` is dropped, but if `Age` is used, compute the median on the training split only.

---

## Quick Start

This repository holds the write-up of the analysis: the executed notebook is exported to [`logistic_regression_titanic_survival_prediction.pdf`](logistic_regression_titanic_survival_prediction.pdf), with every code cell and its output. The notebook file and the dataset are not included.

```bash
# Clone the repository
git clone https://github.com/Umair-Nawaz0/logistic-regression-titanic-survival-prediction.git
cd logistic-regression-titanic-survival-prediction

# Create a virtual environment and install the dependencies (pandas, NumPy, scikit-learn and Plotly)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To reproduce the results, copy the code cells from the PDF into a notebook and point the `pd.read_csv(...)` call (a local `Downloads` path in the original) at your copy of `train.csv`. It is the `train.csv` file (891 passengers) from the [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic/data).

---

## Author

**Umair Nawaz**  
- GitHub: [@Umair-Nawaz0](https://github.com/Umair-Nawaz0)
