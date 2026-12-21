# Titanic

This page follows [`src/notebooks/Titanic_Example.ipynb`](https://github.com/AVoss84/bayes-anomaly/blob/main/src/notebooks/Titanic_Example.ipynb). The point of the example is the explanation on a mix of categorical and continuous columns, not a claim that the passengers labelled as outliers are a special class. The notebook also plots `global_feat_imp` as a bar chart. That figure is not stored here.

## Load and clean

```python
import numpy as np
from sklearn.datasets import fetch_openml
from bhad.model import BHAD

X, y = fetch_openml("titanic", version=1, as_frame=True, return_X_y=True)
X_cleaned = X.drop(["body", "cabin", "name", "ticket", "boat"], axis=1).dropna()
y_cleaned = y[X_cleaned.index]
```

## Train and test split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_cleaned, y_cleaned, test_size=0.33, random_state=42
)
```

`y_train` and `y_test` are the OpenML survival labels. BHAD does not use them.

## Fit

Numeric and categorical columns are passed in explicitly. `nbins=None` selects the number of bins for the numeric columns.

```python
num_cols = list(X_train.select_dtypes(include=["float", "int"]).columns)
cat_cols = list(X_train.select_dtypes(include=["object", "category", "string"]).columns)

model = BHAD(
    contamination=0.01,
    num_features=num_cols,
    cat_features=cat_cols,
    nbins=None,
    verbose=False,
)
y_pred_train = model.fit_predict(X_train)
scores_train = model.decision_function(X_train)
```

## Explain the training observations

```python
from bhad import explainer

local_expl = explainer.Explainer(
    bhad_obj=model, discretize_obj=model._discretizer
).fit()
df_train = local_expl.get_explanation(nof_feat_expl=5)
global_feat_imp = local_expl.global_feat_imp
```

`global_feat_imp` ranks features from the training scores. The notebook prints every 100th local explanation:

```python
for obs, ex in enumerate(df_train.explanation.values):
    if obs % 100 == 0:
        print(f"\nObs. {obs}:\n", ex)
```

## Explain the test observations

```python
y_pred_test = model.predict(X_test)
df_test = local_expl.get_explanation(nof_feat_expl=4)
```

`predict` records, for each test observation, the training count of the bin it falls into, so this second `get_explanation` and the `global_feat_imp` it updates are based on `X_test`.
