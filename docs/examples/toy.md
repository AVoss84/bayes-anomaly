# Toy data

This page follows [`src/notebooks/Toy_Example.ipynb`](https://github.com/AVoss84/bayes-anomaly/blob/main/src/notebooks/Toy_Example.ipynb). The build does not run the code. The notebook also draws a three-dimensional scatter of the mixture and histograms of the scores. Those figures are not stored here.

The outlier class is the smaller component of a two-component multivariate Student-\(t\) mixture.

## Draw the sample

```python
import numpy as np
from bhad.model import BHAD
from bhad.utils import mvt2mixture

seed = 42
outlier_prob_true = 0.01
k = 30
N = 5 * 10**4

bvt = mvt2mixture(
    thetas={
        "mean1": np.full(k, -1),
        "mean2": np.full(k, 0.5),
        "Sigma1": np.eye(k) * 0.4,
        "Sigma2": np.eye(k) * 0.1,
        "nu1": 3.0 * k,
        "nu2": 3.0 * k,
    },
    seed=seed,
    gaussian=False,
)
y_true, dataset = bvt.draw(n_samples=N, k=k, p=outlier_prob_true)
```

`dataset` is a data frame with columns `var0` … `var29`. `y_true` is 1 for the outlier component.

## Train and test split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    dataset, y_true, test_size=0.33, random_state=42
)
```

## Isolation Forest comparison

The notebook tunes an isolation forest on the same split before fitting BHAD. The grid is large on this sample size.

```python
from sklearn import model_selection
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, f1_score, make_scorer

param_grid = {
    "contamination": [outlier_prob_true],
    "max_features": [10, 20, 30],
    "bootstrap": [True, False],
    "n_estimators": [50, 100, 200],
}
f1sc = make_scorer(f1_score, average="macro")
grid_search = model_selection.GridSearchCV(
    IsolationForest(),
    param_grid,
    scoring=f1sc,
    refit=True,
    cv=3,
    return_train_score=True,
    verbose=1,
)
grid_search.fit(X_train, y_train)
best_iso_forest = grid_search.best_estimator_

y_pred_test = best_iso_forest.predict(X_test)
y_pred_test[y_pred_test == 1] = 0
y_pred_test[y_pred_test == -1] = 1
print(classification_report(y_test, y_pred_test, target_names=["Inlier", "Outlier"]))
```

## Fit BHAD

`contamination` is set to the mixture weight used to draw the data. `nbins=None` selects the bin count.

```python
model = BHAD(
    contamination=outlier_prob_true,
    nbins=None,
    verbose=True,
)
y_pred_train = model.fit_predict(X_train)
scores_train = model.decision_function(X_train)
scores_test = model.decision_function(X_test)
y_pred_test = model.predict(X_test)
```

`decision_function` is centered at the threshold. Values at or below zero are outliers (`predict` returns `-1`).

## Explanations

The notebook fits a second model with an explicit column list and a fixed bin count, then explains that fit. `append=False` returns only the explanation column. The default `append=True`, used for the test observations below, returns the original columns plus that explanation. `thresholds` of `0.1` keeps only rarer levels than the default `0.2`.

```python
from bhad import explainer

num_cols = list(X_train.select_dtypes(include=["float", "int"]).columns)
cat_cols = list(X_train.select_dtypes(include=["object", "category", "string"]).columns)

model = BHAD(
    contamination=0.01,
    num_features=num_cols,
    cat_features=cat_cols,
    nbins=50,
    verbose=True,
)
model.fit_predict(X_train)

local_expl = explainer.Explainer(
    bhad_obj=model, discretize_obj=model._discretizer
).fit()
df_train = local_expl.get_explanation(append=False)
global_feat_imp = local_expl.global_feat_imp

model.predict(X_test)
df_test = local_expl.get_explanation(thresholds=[0.1] * X_test.shape[1])
```

`global_feat_imp` is taken from the training explanation above. After `predict` on the test set, a later `get_explanation` recomputes it from the test observations.
