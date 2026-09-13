# Titanic Survival Prediction Using Logistic Regression

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange.svg)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458.svg)](https://pandas.pydata.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Data%20Viz-3F4F75.svg)](https://plotly.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A binary classification machine learning project applying **Logistic Regression** to predict passenger survival on the Titanic, incorporating rigorous data imputation, categorical feature encoding, and comprehensive metric evaluation.

---

## Table of Contents

- [Overview](#overview)
- [Key Highlights](#key-highlights)
- [Workflow Architecture](#workflow-architecture)
- [Dataset & Preprocessing](#dataset--preprocessing)
- [Model Implementation](#model-implementation)
- [Evaluation & Confusion Matrix](#evaluation--confusion-matrix)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Author](#author)

---

## Overview

The sinking of the Titanic is one of the most infamous shipwrecks in history. While elements of luck were involved in surviving, evidence suggests some groups of passengers were significantly more likely to survive than others (e.g., women, children, and upper-class travelers). This project develops a predictive binary classification model to determine whether a passenger survived based on socioeconomic and demographic indicators.

---

## Key Highlights

- **Data Imputation & Cleaning**: Imputed missing `Age` values using median imputation; handled missing `Embarked` entries; pruned high-cardinality/uninformative columns (`PassengerId`, `Name`, `Ticket`, `Cabin`).
- **One-Hot Categorical Encoding**: Encoded categorical attributes `Sex` and `Embarked` into binary numerical features.
- **Model Training**: Trained a **Logistic Regression** classifier using standard cross-validation splitting.
- **Strong Classification Performance**:
  - **Accuracy**: **79.78%**
  - **Precision**: **72.60%**
  - **Recall**: **76.81%**
  - **ROC-AUC Score**: **0.8203**
- **Confusion Matrix Analysis**: Visualized True Positives, True Negatives, False Positives, and False Negatives using interactive Plotly heatmaps.

---

## Workflow Architecture

```mermaid
flowchart TD
    A["Raw Titanic Dataset<br/>(891 records)"] --> B["Missing Value Analysis<br/>(Age & Embarked Imputation)"]
    B --> C["Feature Pruning<br/>(Drop Ticket, Cabin, Name)"]
    C --> D["One-Hot Encoding<br/>(Sex & Embarked)"]
    D --> E["80/20 Train-Test Split"]
    E --> F["Logistic Regression Model<br/>Training & Fitting"]
    F --> G["Model Inference &<br/>Threshold Classification"]
    G --> H["Performance Evaluation<br/>(ROC-AUC, Precision, Recall, F1)"]
```

---

## Dataset & Preprocessing

### Preprocessing Strategy

1. **Missing Data Imputation**:
   - `Age`: Median imputation preserves the central tendency without being distorted by age extremes.
   - `Embarked`: Cleaned records with missing port information.
   - `Cabin`: Dropped due to extreme sparsity (>75% null values).
2. **Feature Pruning**:
   - Dropped identifier columns (`PassengerId`, `Ticket`, `Name`) to prevent overfitting.
3. **One-Hot Encoding**:
   - Transformed `Sex` (Male/Female) and `Embarked` (C, Q, S) using `OneHotEncoder`.

### Feature Set

| Feature | Type | Description |
| :--- | :--- | :--- |
| `Pclass` | Ordinal | Passenger ticket class (1 = 1st, 2 = 2nd, 3 = 3rd) |
| `Sex` | Binary | Biological sex of the passenger |
| `Age` | Numerical | Passenger age in years |
| `SibSp` | Numerical | Number of siblings / spouses aboard the Titanic |
| `Parch` | Numerical | Number of parents / children aboard the Titanic |
| `Fare` | Numerical | Passenger fare paid |
| `Embarked` | Categorical | Port of embarkation (C = Cherbourg, Q = Queenstown, S = Southampton) |
| **`Survived`** | **Target** | **Survival status (0 = Did not survive, 1 = Survived)** |

---

## Model Implementation

- **Algorithm**: Logistic Regression (`sklearn.linear_model.LogisticRegression`)
- **Loss Function**: Binary Cross-Entropy (Log Loss)
- **Train/Test Split**: 80% Training, 20% Testing (`random_state=42`)
- **Decision Function**: Sigmoid transformation mapping linear combinations into probabilities $\in [0, 1]$:

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

---

## Evaluation & Confusion Matrix

### Quantitative Results

| Metric | Score | Analysis |
| :--- | :--- | :--- |
| **Accuracy** | **79.78%** | Reliable overall classification accuracy across classes |
| **Precision** | **72.60%** | When predicting survival, the model is correct ~72.6% of the time |
| **Recall** | **76.81%** | The model successfully identified 76.8% of all true survivors |
| **ROC-AUC Score** | **0.8203** | Strong class separability across probability thresholds |

### Confusion Matrix Breakdown (Test Set: $N = 178$)

| | Predicted Non-Survivor (0) | Predicted Survivor (1) |
| :--- | :---: | :---: |
| **Actual Non-Survivor (0)** | **89** (True Negative) | **20** (False Positive) |
| **Actual Survivor (1)** | **16** (False Negative) | **53** (True Positive) |

---

## Repository Structure

```plaintext
logistic-regression-titanic-survival-prediction/
├── logistic_regression_titanic_survival_prediction.pdf   # Complete analysis report & exported notebook
└── README.md                                             # Project documentation
```

---

## Getting Started

### Prerequisites

- Python 3.8+
- Scikit-Learn
- Pandas
- NumPy
- Plotly

### Environment Setup

```bash
pip install pandas numpy scikit-learn plotly
```

### Viewing Project Documentation

Inspect the complete experimental pipeline, code executions, and interactive confusion matrix in [`logistic_regression_titanic_survival_prediction.pdf`](./logistic_regression_titanic_survival_prediction.pdf).

---

## Author

**Umair Nawaz**  
- GitHub: [@Umair-Nawaz0](https://github.com/Umair-Nawaz0)
