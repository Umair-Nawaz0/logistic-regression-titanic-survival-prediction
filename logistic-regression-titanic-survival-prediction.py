# Transcribed from logistic_regression_titanic_survival_prediction.pdf (cells [217]-[249], plus the final empty cell).
# Only adaptation: read_csv path changed from "/home/umair-nawaz/Downloads/train.csv" to "data/train.csv".
# Cell [233] is truncated at the PDF page margin at "inplac"; it was completed as
# "inplace=True)", consistent with the [234] output. No other code was added or changed.

# %% [217]
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import f1_score
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import confusion_matrix

# %% [218]
df = pd.read_csv("data/train.csv")

# %% [219]
df.isnull().sum()

# %% [220]
new_df=df.dropna(subset=["Embarked"])

# %% [221]
new_df.fillna({"Age": new_df["Age"].median()}, inplace=True)

# %% [222]
new_df.isnull().sum()

# %% [223]
new_df.drop(columns=["Cabin","Name","Ticket"],inplace=True)

# %% [224]
new_df.isnull().sum()

# %% [225]
new_df

# %% [226]
new_df.reset_index(drop=True,inplace=True)

# %% [227]
ohe = OneHotEncoder(sparse_output=False)
encoded = ohe.fit_transform(new_df[["Sex","Embarked"]])
encoded_df = pd.DataFrame(encoded , columns=ohe.get_feature_names_out())
new_df = pd.concat([new_df,encoded_df],axis=1)
new_df

# %% [228]
new_df.drop(columns=["Sex","Embarked"],inplace=True)

# %% [229]
new_df

# %% [230]
new_df

# %% [231]
corr=new_df.corr()["Survived"]

# %% [232]
corr

# %% [233]
X = new_df
y = X["Survived"]
X.drop(columns=["Survived","PassengerId","Pclass","Age","SibSp","Sex_male","Embarked_S"],inplace=True)

# %% [234]
X

# %% [235]
X_train,X_test,Y_train,Y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# %% [236]
model = LogisticRegression()
model.fit(X_train,Y_train)

# %% [237]
Y_pred = model.predict(X_test)

# %% [238]
Y_test

# %% [239]
Y_pred

# %% [240]
Accuracy = accuracy_score(Y_test,Y_pred)
Accuracy

# %% [241]
Precision = precision_score(Y_test,Y_pred)
Precision

# %% [242]
Recall = recall_score(Y_test,Y_pred)
Recall

# %% [243]
ConfusionMatrix = confusion_matrix(Y_test,Y_pred)
ConfusionMatrix

# %% [245]
import plotly.express as px
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(Y_test, Y_pred)

fig = px.imshow(
    cm,
    text_auto=True,
    color_continuous_scale="Blues",
    labels=dict(x="Predicted", y="Actual", color="Count"),
    x=["No", "Yes"],
    y=["No", "Yes"],
    title="Confusion Matrix"
)

fig.show()

# %% [249]
from sklearn.metrics import roc_curve, roc_auc_score
import plotly.graph_objects as go

Y_prob = model.predict_proba(X_test)[:,1]

fpr, tpr, _ = roc_curve(Y_test, Y_prob)

fig = go.Figure()

fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name='ROC Curve'))
fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', name='Random', line=dict(dash='dash')))


fig.update_layout(
    title="ROC Curve",
    xaxis_title="False Positive Rate",
    yaxis_title="True Positive Rate"
)

fig.show()

print("AUC Score:", roc_auc_score(Y_test, Y_prob))

# %% [ ]
