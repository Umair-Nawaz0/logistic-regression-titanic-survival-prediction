# Titanic survival prediction with logistic regression.
#
# Methodology fix (see README): the original notebook chose features by their
# correlation with `Survived` computed on ALL rows (test set included) and, in
# doing so, dropped `Pclass` -- the second-strongest correlate of survival --
# along with `Age` and `SibSp`. It also median-imputed `Age` and one-hot
# encoded before the train/test split. This version keeps the same overall
# structure and the same 80/20 split (`random_state=42`) so results stay
# comparable, but:
#   * keeps `Pclass` (and `Age`, `SibSp`) as features,
#   * splits FIRST, then fits imputation / scaling / encoding inside an
#     sklearn Pipeline on the training data only,
#   * reports stratified cross-validation on the training set, and
#   * interprets the fitted coefficients (odds ratios).
# The original exact transcription from the PDF is preserved in git history.

# %% [markdown]
# # Titanic Survival Prediction — Logistic Regression
#
# Predicts whether a passenger survived, using a leakage-free pipeline:
# the data is split first, and all imputation, scaling and encoding are
# fitted on the training split only. `Pclass` is kept as a feature.

# %%
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# %%
# Kaggle Titanic competition data (not redistributed in this repo; see
# data/README.md for how to download train.csv into data/).
df = pd.read_csv("data/train.csv")
df.shape

# %%
df.isnull().sum()

# %% [markdown]
# `Cabin` is mostly missing (687/891) and `Name`/`Ticket` are free text /
# identifiers, so they are dropped, as in the original. Unlike the original,
# rows are **not** dropped for missing `Embarked`, and `Age` is **not**
# imputed here: missing values are handled inside the pipeline, fitted on
# the training split only.

# %%
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
X = df[features]
y = df["Survived"]
X.head()

# %%
# Split FIRST (same 80/20 split and seed as the original notebook, so the
# before/after metrics are comparable). Nothing is fitted before this point.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train: {len(X_train)} passengers, Test: {len(X_test)} passengers")

# %% [markdown]
# ## Pipeline
#
# Numeric features (`Pclass`, `Age`, `SibSp`, `Parch`, `Fare`): median
# imputation, then standardisation. Categorical features (`Sex`, `Embarked`):
# most-frequent imputation, then one-hot encoding with the first category
# dropped (so coefficients are relative to `Sex_female` / `Embarked_C`).
# Every step is fitted on training data only — including inside each
# cross-validation fold.

# %%
numeric_features = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
categorical_features = ["Sex", "Embarked"]

preprocess = ColumnTransformer(
    [
        (
            "num",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            ),
            numeric_features,
        ),
        (
            "cat",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
                ]
            ),
            categorical_features,
        ),
    ]
)

model = Pipeline(
    [
        ("preprocess", preprocess),
        ("classifier", LogisticRegression(max_iter=1000)),
    ]
)

# %% [markdown]
# ## Cross-validation (training set only)
#
# 5-fold stratified CV gives a less split-dependent estimate than a single
# test score. The held-out test set is scored once, afterwards.

# %%
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_results = cross_validate(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring=["accuracy", "roc_auc", "f1"],
)
for metric in ["accuracy", "roc_auc", "f1"]:
    scores = cv_results[f"test_{metric}"]
    print(f"CV {metric}: {scores.mean():.4f} +/- {scores.std():.4f}")

# %%
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print(f"Test accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Test precision: {precision_score(y_test, y_pred):.4f}")
print(f"Test recall:    {recall_score(y_test, y_pred):.4f}")
print(f"Test F1:        {f1_score(y_test, y_pred):.4f}")
print(f"Test ROC-AUC:   {roc_auc_score(y_test, y_prob):.4f}")

# %%
cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix (rows = actual, cols = predicted):")
print(cm)

fig = px.imshow(
    cm,
    text_auto=True,
    color_continuous_scale="Blues",
    labels=dict(x="Predicted", y="Actual", color="Count"),
    x=["No", "Yes"],
    y=["No", "Yes"],
    title="Confusion Matrix",
)
fig.show()

# %%
fpr, tpr, _ = roc_curve(y_test, y_prob)
fig = go.Figure()
fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="ROC Curve"))
fig.add_trace(
    go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash"))
)
fig.update_layout(
    title="ROC Curve",
    xaxis_title="False Positive Rate",
    yaxis_title="True Positive Rate",
)
fig.show()

print("AUC Score:", roc_auc_score(y_test, y_prob))

# %% [markdown]
# ## Coefficient interpretation
#
# Numeric features were standardised, so their coefficients are the change in
# log-odds of survival per 1 standard-deviation increase. One-hot
# coefficients are relative to the dropped reference categories
# (`Sex_female`, `Embarked_C`). `exp(coefficient)` is the odds ratio.
# These are associations in this historical sample, not causal effects.

# %%
feature_names = model.named_steps["preprocess"].get_feature_names_out()
coefficients = model.named_steps["classifier"].coef_[0]
coef_table = pd.DataFrame(
    {
        "feature": feature_names,
        "coefficient": coefficients,
        "odds_ratio": np.exp(coefficients),
    }
).sort_values("coefficient", ascending=False)
coef_table
