# Titanic Survival Prediction Using Logistic Regression

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-orange.svg)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458.svg)](https://pandas.pydata.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Data%20Viz-3F4F75.svg)](https://plotly.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A binary-classification exercise: predict whether a Titanic passenger
survived from passenger class, sex, age, family size, fare and port of
embarkation, using logistic regression in a leakage-free scikit-learn
pipeline.

> **Methodology fix:** an earlier version of this notebook selected features
> by their correlation with `Survived` computed on all rows (test set
> included) and dropped `Pclass` in the process. The code has been fixed and
> re-run; the original exact transcription from the PDF export is preserved
> in the git history (commit *"Add notebook and script transcribed exactly
> from PDF"*), and the PDF itself is still in this repo.

## Dataset

- **Source:** [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic/data),
  `train.csv` — 891 passengers, 12 columns, target `Survived`.
- The competition data is licensed "Subject to Competition Rules", so the raw
  file is **not redistributed** here. To run the project, sign in to Kaggle,
  download `train.csv` from the competition data page, and place it at
  `data/train.csv` (see [`data/README.md`](data/README.md)).
- Features used: `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`,
  `Embarked`. `Cabin` (687/891 missing), `Name`, `Ticket` and `PassengerId`
  are not used.

## How to run

```bash
git clone https://github.com/Umair-Nawaz0/logistic-regression-titanic-survival-prediction.git
cd logistic-regression-titanic-survival-prediction
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# download train.csv from Kaggle into data/ (see above), then either:
jupyter notebook logistic-regression-titanic-survival-prediction.ipynb
# or run the identical script version:
python logistic-regression-titanic-survival-prediction.py
```

## Methodology

1. **Split first.** 80/20 train/test split (`random_state=42`, the same split
   as the original notebook). Nothing is fitted before the split. Because
   rows with missing `Embarked` are no longer dropped, the split is
   712 train / 179 test (originally 711 / 178 on 889 rows).
2. **Pipeline preprocessing, fitted on training data only:**
   - numeric (`Pclass`, `Age`, `SibSp`, `Parch`, `Fare`): median imputation
     → standardisation;
   - categorical (`Sex`, `Embarked`): most-frequent imputation → one-hot
     encoding (first category dropped as reference).
3. **Model:** `LogisticRegression(max_iter=1000)` on the pipeline output.
   `Pclass` is kept as a feature — it is one of the strongest correlates of
   survival (r ≈ −0.34) and dropping it was the original notebook's main
   mistake.
4. **Evaluation:** 5-fold stratified cross-validation on the training set,
   then the held-out test set scored once (accuracy, precision, recall, F1,
   ROC-AUC, confusion matrix, ROC curve).
5. **Interpretation:** fitted coefficients are reported as odds ratios.
   Numeric coefficients are per 1 standard-deviation increase; one-hot
   coefficients are relative to `Sex_female` / `Embarked_C`.

### What was wrong before

- Features were chosen by correlation with `Survived` on **all 889 rows**,
  test passengers included (feature-selection leakage), and that step dropped
  `Pclass`, `Age` and `SibSp`, leaving only `Parch`, `Fare`, `Sex_female`,
  `Embarked_C`, `Embarked_Q`.
- `Age` was median-imputed and `Sex`/`Embarked` one-hot encoded **before**
  the split, so preprocessing statistics came from the full dataset.

## Results (honest, before vs after)

| | Before (leaky selection, no `Pclass`) | After (this version) |
| :--- | :---: | :---: |
| Test accuracy | 0.7978 | **0.8101** |
| Test ROC-AUC | 0.8203 | **0.8826** |
| Test precision | 0.7260 | 0.7857 |
| Test recall | 0.7681 | 0.7432 |
| Test F1 | — | 0.7639 |
| Confusion matrix | — | `[[90, 15], [19, 55]]` |

Cross-validation on the training set (5-fold stratified, after):
accuracy **0.7963 ± 0.0272**, ROC-AUC **0.8426 ± 0.0231**, F1 **0.7179 ± 0.0332**.
The single test split happens to score higher than the CV average, so the CV
numbers are the more trustworthy estimate of performance on unseen
passengers from the same manifest.

Coefficient highlights (odds ratios): being male vs female ≈ **0.07**
(`Sex_male` coefficient −2.59) — by far the strongest association; each
standard-deviation increase in `Pclass` (i.e. travelling in a lower class)
multiplies the odds of survival by ≈ **0.46**; older age (≈ 0.67 per SD) and
more siblings/spouses aboard (≈ 0.71 per SD) are also associated with lower
survival odds. These are associations in one historical sample, not causal
effects.

## Limitations

- Small, single historical dataset (891 passengers); results do not
  generalise beyond this manifest, and no external validation is possible.
- `Cabin`/`Deck`, title extraction from `Name`, and family-size feature
  engineering — all known to help on this dataset — are deliberately not
  used, to keep the model a simple, interpretable baseline.
- `Pclass` is treated as a numeric (ordinal) variable and `Fare` is used
  raw (right-skewed); a log transform or treating class as categorical
  could change coefficients slightly.
- A single 80/20 test split is noisy (± a few points); the CV estimates
  above should be quoted alongside the test score.
- This is a learning exercise on a well-known benchmark, not a safety or
  evacuation-planning tool.

## Repository contents

- `logistic-regression-titanic-survival-prediction.ipynb` — executed notebook
- `logistic-regression-titanic-survival-prediction.py` — same code as a script
- `logistic_regression_titanic_survival_prediction.pdf` — PDF export of the
  original notebook (pre-fix)
- `data/README.md` — dataset download instructions
- `requirements.txt`, `LICENSE` (MIT)

## Author

**Sardar Umair Nawaz Khan**
- GitHub: [@Umair-Nawaz0](https://github.com/Umair-Nawaz0)
