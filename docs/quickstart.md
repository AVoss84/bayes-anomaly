# Quick start

1. Discretize continuous features and, if you want, let the model choose the number of bins. Categorical features are already discrete: each level is its own bin.
2. Fit the model on that discrete table.
3. Read the score, the inlier/outlier label, and a local or global explanation.

Setting `nbins` to `None` selects the number of bins by its maximum a posteriori estimate. That is the only binning parameter the model selects.

```python
from bhad.explainer import Explainer
from bhad.model import BHAD

num_cols = [...]  # names of numeric features
cat_cols = [...]  # names of categorical features

model = BHAD(
    contamination=0.01,
    num_features=num_cols,
    cat_features=cat_cols,
    nbins=None,
    verbose=False,
)

y_pred = model.fit_predict(X=dataset)
anomaly_scores = model.decision_function(dataset)

local_expl = Explainer(bhad_obj=model, discretize_obj=model._discretizer).fit()
local_expl.get_explanation(nof_feat_expl=5, append=False)
print(local_expl.global_feat_imp)
```

`fit_predict` returns `-1` for outliers and `1` for inliers. `get_explanation` stores `global_feat_imp` on the fitted explainer. The attribute `model._discretizer` is the fitted histogram transformer. It is part of the call the examples use. It is not listed in the public API pages.

The score has a posterior distribution, because the bin probabilities are uncertain. `score_posterior` returns its mean, standard deviation and highest density interval, and `outlier_probability` the posterior probability that an observation is an outlier. The [Uncertainty](uncertainty.md) page has the details.

```python
posterior = model.score_posterior(dataset, random_state=0)  # score, mean, sd, hdi_lower, hdi_upper
p_outlier = model.outlier_probability(dataset, random_state=0)

draws = model.score_posterior_draws(dataset, random_state=0)  # summary, score_draws, threshold_draws
draws.plot(observations=dataset.index[:2])              # needs bhad[plot]
```

Two notebooks in the repository run the same steps on simulated data and on the Titanic data. The write-ups are the [toy example](examples/toy.md) and the [Titanic example](examples/titanic.md). A third, [`Uncertainty_Example.ipynb`](https://github.com/AVoss84/bayes-anomaly/blob/main/src/notebooks/Uncertainty_Example.ipynb), shows `score_posterior`, `outlier_probability` and `score_posterior_draws` on the Titanic data.
