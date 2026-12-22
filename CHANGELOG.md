# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.7.3](https://github.com/AVoss84/bayes-anomaly/compare/0.7.2...0.7.3) (2026-12-22)


### Documentation

* clarify posterior mean score in the Uncertainty page ([#36](https://github.com/AVoss84/bayes-anomaly/issues/36)) ([b7a8c5a](https://github.com/AVoss84/bayes-anomaly/commit/b7a8c5ae70b18511e81067be603327b98d8e10ce))

## [0.7.2](https://github.com/AVoss84/bayes-anomaly/compare/0.7.1...0.7.2) (2026-12-21)


### Documentation

* condense the Uncertainty page ([#34](https://github.com/AVoss84/bayes-anomaly/issues/34)) ([79ec04b](https://github.com/AVoss84/bayes-anomaly/commit/79ec04bfe246111bcacaeab6961038651cba4e9a))

## [0.7.1](https://github.com/AVoss84/bayes-anomaly/compare/0.7.0...0.7.1) (2026-12-21)


### Bug Fixes

* correct the uv install instructions and update the README features ([#32](https://github.com/AVoss84/bayes-anomaly/issues/32)) ([bfa4ea3](https://github.com/AVoss84/bayes-anomaly/commit/bfa4ea3394d1478de55f3b672d607cf2f1eb5c02))

## [0.7.0](https://github.com/AVoss84/bayes-anomaly/compare/0.6.1...0.7.0) (2026-12-21)


### Features

* posterior uncertainty for anomaly scores ([#26](https://github.com/AVoss84/bayes-anomaly/issues/26)) ([9c38b63](https://github.com/AVoss84/bayes-anomaly/commit/9c38b63549c7677f7b39ea1699fb3d1ea54d8fa3))


### Documentation

* rename the docs site to Bayes-Anomaly ([#27](https://github.com/AVoss84/bayes-anomaly/issues/27)) ([ee3a4c4](https://github.com/AVoss84/bayes-anomaly/commit/ee3a4c480644cd72aa6c1d8e3cd5183a50f534c4))

## [0.6.1](https://github.com/AVoss84/bayes-anomaly/compare/0.6.0...0.6.1) (2026-12-21)


### Documentation

* say observation instead of row ([#24](https://github.com/AVoss84/bayes-anomaly/issues/24)) ([cbe3394](https://github.com/AVoss84/bayes-anomaly/commit/cbe3394d7d79b76bf89969b6e8169b89b30c857e))

## [0.6.0](https://github.com/AVoss84/bayes-anomaly/compare/0.5.0...0.6.0) (2026-12-21)


### ⚠ BREAKING CHANGES

* score training rows leave-one-out ([#22](https://github.com/AVoss84/bayes-anomaly/issues/22))

### Bug Fixes

* score training rows leave-one-out ([#22](https://github.com/AVoss84/bayes-anomaly/issues/22)) ([cab1e1f](https://github.com/AVoss84/bayes-anomaly/commit/cab1e1f010042ed21d70e0ed9b5cf46363680f9b))

## [0.5.0](https://github.com/AVoss84/bayes-anomaly/compare/0.4.1...0.5.0) (2026-12-21)


### ⚠ BREAKING CHANGES

* score new data against the training counts only ([#21](https://github.com/AVoss84/bayes-anomaly/issues/21))

### Bug Fixes

* score new data against the training counts only ([#21](https://github.com/AVoss84/bayes-anomaly/issues/21)) ([1501bca](https://github.com/AVoss84/bayes-anomaly/commit/1501bca5e57b8693ed9de89decfdc01417ed657a))


### Documentation

* add a performance table to the 0.3.0 changelog entry ([#19](https://github.com/AVoss84/bayes-anomaly/issues/19)) ([f07dcdc](https://github.com/AVoss84/bayes-anomaly/commit/f07dcdcbecc88de64df1b814c326eed679c4fe8e))

## [0.4.1](https://github.com/AVoss84/bayes-anomaly/compare/0.4.0...0.4.1) (2026-12-21)


### Documentation

* move contribution, docs and release notes to CONTRIBUTING.md ([#17](https://github.com/AVoss84/bayes-anomaly/issues/17)) ([df58975](https://github.com/AVoss84/bayes-anomaly/commit/df5897533f398ef56dd9301e98f94d735cd797a7))

## [0.4.0](https://github.com/AVoss84/bayes-anomaly/compare/0.3.0...0.4.0) (2026-12-21)


### ⚠ BREAKING CHANGES

* matplotlib is now an optional extra (bhad[plot]), and tqdm and statsmodels are no longer dependencies

### Features

* install on Python 3.13 and newer (scipy is no longer capped below 1.13) ([569980b](https://github.com/AVoss84/bayes-anomaly/commit/569980b3d1dd1112ae461b52b3633dffa257cb8e))
* matplotlib is now an optional extra (bhad[plot]), and tqdm and statsmodels are no longer dependencies ([569980b](https://github.com/AVoss84/bayes-anomaly/commit/569980b3d1dd1112ae461b52b3633dffa257cb8e))
* support pandas 3 and numpy 2, with dependency ranges tested at their lowest and newest versions ([569980b](https://github.com/AVoss84/bayes-anomaly/commit/569980b3d1dd1112ae461b52b3633dffa257cb8e))


### Bug Fixes

* Discretize selects string columns without the pandas 3 deprecation warning ([569980b](https://github.com/AVoss84/bayes-anomaly/commit/569980b3d1dd1112ae461b52b3633dffa257cb8e))
* Explainer.get_explanation keeps None for observations without an explanation on pandas 3 ([569980b](https://github.com/AVoss84/bayes-anomaly/commit/569980b3d1dd1112ae461b52b3633dffa257cb8e))
* mvt2mixture.show3D showed an empty figure, and both mixture plots drew extra points at the origin ([569980b](https://github.com/AVoss84/bayes-anomaly/commit/569980b3d1dd1112ae461b52b3633dffa257cb8e))

### Details

Works with pandas 3, which a fresh `pip install bhad` now installs. Scores and predictions are unchanged.

#### Bug fix
- `mvt2mixture.show3D` showed an empty figure on matplotlib 3.6 and later; the 3D axes are now added to the figure.
- `mvt2mixture.show2D` and `show3D` drew every observation once per component, with the other component's observations at the origin. Each component now shows only its own draws.
- `Explainer.get_explanation` returned `NaN` instead of `None` for observations without an explanation on pandas 3, and the column had pandas' new `str` dtype. The `explanation` column is now `object` with `None` on pandas 2 and 3.
- `Discretize` selected string columns with `select_dtypes(include=["object", "category"])`, which raises a deprecation warning on pandas 3 and would stop matching string columns in a future pandas. Columns of dtype `string` (on pandas 2 only via an explicit `dtype="string"`) are now treated as categorical as well.

#### Changed
- Dependency ranges: `numpy>=1.26,<3` (now declared; it was only installed through the other packages), `pandas>=2.1.1,<4`, `scikit-learn>=1.3.1,<2`, `scipy>=1.11.2,<2`, and `matplotlib>=3.8,<4` in the `plot` extra. The lower bounds are the first releases with Python 3.12 wheels. The old cap `scipy<1.13` is gone: it kept numpy at 1.x and made `pip install bhad` compile scipy from source (and fail without a Fortran compiler) on Python 3.13 and newer.
- CI tests the lowest allowed versions (Python 3.12), the newest pandas 2, and the newest versions of everything (Python 3.14), on every pull request and every Monday. Scores, bins and explanations are identical between the lowest and the newest versions.
- `matplotlib` is now optional: install `bhad[plot]` to use `mvt2mixture.show2D` / `show3D`, which raise an `ImportError` naming the extra otherwise. `bhad` no longer imports matplotlib.
- `statsmodels` is no longer a dependency. The explainer uses the new `bhad.utils.ECDF` (sorted sample plus `np.searchsorted`) instead of `statsmodels.distributions.ECDF`; it gives the same values, so explanations are unchanged.
- `tqdm` is no longer a dependency. `Explainer.get_explanation` no longer shows a progress bar; it finishes in well under a second for 100,000 rows.
- The examples in the docs and notebooks select categorical columns with `include=["object", "category", "string"]`.

## [0.3.0] - 2026-12-20

Faster fitting, scoring and explanations with the same results and API; see below. The documentation moved from Sphinx to MkDocs.

### Changed
- Much faster bin-count selection (`nbins=None`). The marginal likelihood of all candidate bin counts is computed from one sorted copy of each feature instead of one histogram per candidate, and the prior over the number of bins is evaluated as one array operation. Scores, thresholds and bin labels are unchanged.
- New helpers in `bhad.utils`: `log_marglike_nbins_grid`, `log_marginal_prior_nbins` and `bin_values`.
- `Explainer.get_explanation` builds all explanation texts column-wise instead of looping over observations with a pandas `.loc` assignment per row. Output is unchanged.
- Much lower memory use and faster fitting and scoring with many categorical levels or many rows. `BHAD` no longer builds the dense (n x number of one-hot columns) matrices `df_one`, `f_mat` and `f_mat_bayes`; it keeps the index of the active one-hot column per observation and feature (`active_columns`, `active_columns_`) and the count of that level (`level_counts`, `level_counts_`). Scores, thresholds and predictions are unchanged (up to floating-point rounding in the last digits).
- `df_one`, `df_one_`, `f_mat`, `f_mat_`, `f_mat_bayes` and `f_mat_bayes_` are still available but are now read-only properties that build the dense matrix on access.
- `onehot_encoder` builds its column indices directly instead of going through `pandas.get_dummies`, and encodes new data in time independent of the number of levels. New: `onehot_encoder.transform_indices` and `column_indices_`. `**kwargs` are no longer passed to `get_dummies`, and `transform` no longer returns the training matrix for other data with the same shape and index.
- `Explainer.get_explanation` reads `BHAD.level_counts` instead of searching the dense `f_mat` for non-zero entries.

### Performance

| Case | Before | After |
|---|---:|---:|
| Fit, `nbins=None`, 100,000 rows × 10 numeric | 24.0 s | 2.1 s |
| Fit, `nbins=None`, 1,000,000 rows × 10 numeric + 2 categorical | 108 s, 9.6 GB | 7.9 s, 2.7 GB |
| Fit, 100,000 rows × 5 numeric + 3 categorical × 1,000 levels | 4.0 s, 8.6 GB | 0.4 s, 0.3 GB |
| Fit, 100,000 rows × 3 categorical × 10,000 levels | about 400 s | 0.5 s, 0.3 GB |
| `get_explanation`, 200,000 rows × 6 numeric + 2 categorical | 14.7 s | 0.8 s |
| `get_explanation`, 200,000 rows × 3 numeric + 3 categorical × 1,000 levels | 60.6 s | 1.8 s |

Time is wall-clock, memory is peak resident memory of a separate process; one machine with 24 GB RAM, single runs (best of 2 for `get_explanation`). The "about 400 s" figure is from an earlier, rougher run that was not repeated. Full tables: [#2](https://github.com/AVoss84/bayes-anomaly/pull/2), [#4](https://github.com/AVoss84/bayes-anomaly/pull/4), [#5](https://github.com/AVoss84/bayes-anomaly/pull/5).

### Bug fix
- `Discretize.fit` (and `BHAD` with `make_labels=True`) failed with an `AttributeError` on current pandas.
- `Discretize.transform` now applies the same integer labels as `fit` when `make_labels=True`. Before, new data was labelled with intervals and never matched the fitted levels.
- `Explainer.get_explanation` returned extra rows when the data had an index other than `0..n-1`. Explanations are now aligned by position.
- `BHAD.score_samples`, `decision_function` and `predict` returned the stored training scores for any frame with the same shape and index as the training frame, e.g. a test set as long as the training set with a default index. A frame now counts as training data only if its columns, index and values are equal to the training frame.
- `BHAD.fit`, `BHAD.score_samples` and `Discretize.fit` / `transform` reset the index of the caller's DataFrame in place when it did not start at 0. The input frame is no longer modified; as before, the results (scores, binned data, explanations) get the index `0..n-1` in that case.
- `Discretize.transform` returned the training bins for any frame with the training shape and index. It now does so only for data equal to the training data and bins everything else.
- `BHAD.score_samples`, `decision_function` and `predict` failed with a `KeyError` on new data when `exclude_col` was set; excluded columns are now left out when scoring, as in `fit`.
- `BHAD.decision_function` and `predict` on the training data failed with a `TypeError` (or returned one value per column) when `append_score=True`; they now use the `outlier_score` column.

## [0.2.9]
### Integrated Discretization into BHAD
- **New simplified API**: BHAD now includes built-in discretization, eliminating the need for sklearn Pipeline wrapper
- Added new parameters to BHAD constructor: `nbins`, `discretize`, `lower`, `k`, `round_intervals`, `eps`, `make_labels`, `prior_gamma`, `prior_max_M`
- When `discretize=True` (default), continuous features are automatically discretized during `fit()` and `transform()` calls
- Internal `_discretizer` attribute holds the fitted `Discretize` instance for use with the Explainer
- Updated `score_samples()`, `decision_function()`, and `predict()` to handle automatic discretization of new data
- **Backward compatible**: Set `discretize=False` to use the old Pipeline-based workflow
- Added new example notebook `Titanic_Example_NewAPI.ipynb` demonstrating the simplified API

#### Migration Guide
**Old API (still supported with `discretize=False`):**
```python
from sklearn.pipeline import Pipeline
pipe = Pipeline(steps=[
    ('discrete', Discretize(nbins=None)),
    ('model', BHAD(contamination=0.01, discretize=False))
])
y_pred = pipe.fit_predict(X_train)
```

**New API (recommended):**
```python
model = BHAD(contamination=0.01, nbins=None)
y_pred = model.fit_predict(X_train)
```

## [0.2.7]
### Performance optimizations
- Replace slow `np.apply_along_axis()` with vectorized `sum(axis=1)` in BHAD model scoring
- Replace expensive `DataFrame.equals()` checks with fast shape/index comparison in `_is_same_data()` helper
- Vectorize `Discretize.transform()` method: replaced slow row-by-row `itertuples()` loop with vectorized `pd.cut()` for dramatic speedup on large datasets
- Optimize `onehot_encoder.transform()`: use sparse matrix construction directly instead of dense array allocation
- Store fitted one-hot matrix as `csr_matrix` for consistency between fit and transform
- Add `_is_same_data()` helper methods to `BHAD`, `Discretize`, and `onehot_encoder` classes for efficient data caching checks
- Update README to use uv for setup
- Add more documentation

## [0.2.0]
### Update to Python 3.12
- Change installation process from setup.py to suing pyproject.toml
- Update Python version and related package dependencies

## [0.1.0]
### Change one_hot_encoder for speed improvements
- Use vectorization in transform method of one_hot_encoder of utils.py. Yields favorable run time improvement

## [0.0.9]
### explainer module: Change maximum number of bins logic
- If user does not specify a maximum number of bins in the explainer, use a square root of sampe size as a default rule

## [0.0.7]
### Change threshold logic in explainer
- once most relevant features are determined for local explanations, compute univariate ECDFs for each continuous feature (based on org. scales). 
Then compute the empirical (1-p)% confidence interval of the observations. 
If an observation is not an element of that interval consider it as relevant (w.r.t. anomaly score expl.)     
- Readme.md change 

## [0.0.5]
### Bug fix in explainer
- correct get_explanation() method of Explainer class (line 153)
- df_orig had different column order than nz_freq. This lead to the expaliner assigning the wrong values to the variable names in expalnation column (output of Explainer)
- correct mask in get_feature_names_out() method of onehot_encoder class in utils.py. String search did not work correctly and lead to wrong indexing in pmf's of explainer.py -> make string 
- change logical negation from '~' to 'not' in _make_explanation_string() of explainer.py. 'if ~any(comp):' leads to unexpected outcome.
- Capitalize discretize class
- add global model explanations

## [0.0.4]
### Changed
- add local model explainer module
- reset_index dataframe in discretize() fct in case input data was shuffeled, e.g. from train_test_split. Maight case troubles in explainer 

## [0.0.3]
### Changed
- complement type hints
- add python package structure
- add verbose
- make scoring more efficient
