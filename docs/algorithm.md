# Algorithm

BHAD scores a row by how rare its feature values are under a histogram model. The score is a sum of one term per feature, so the features that make a row anomalous can be read off the same sum. Fitting and scoring grow linearly with the number of rows and the number of features.

The derivation below follows [Vosseler (2022)](https://www.mdpi.com/2227-9091/10/7/132), sections 2.1–2.4 and the BHAD paragraph of section 3.3. [Vosseler (2023)](https://www.researchgate.net/publication/364265660_BHAD_Explainable_anomaly_detection_using_Bayesian_histograms) discusses the same linear score as a local and global explanation. A talk with the same material is the [PyCon DE & PyData Berlin 2023 presentation](https://www.youtube.com/watch?v=_8zfgPTD-d8&list=PLGVZCDnMOq0peDguAzds7kVmBr8avp46K&index=8).

## Histogram model

A continuous feature is treated as a piecewise-constant density on disjoint bins, the histogram model of Knuth (2019) used in section 2.1 of Vosseler (2022). A categorical feature uses one bin for each observed level.

## Priors

Given a bin count \(K\), the bin probabilities have a Dirichlet prior. The Jeffreys setting used in the paper is \(\alpha_k = 1/2\) for every bin. That value is the `alpha` argument of `BHAD`, and it is the default.

The bin count itself is unknown. Its prior is a truncated geometric distribution. For a hyperparameter \(\gamma\) between 0 and 1, that prior puts more weight on histograms with fewer bins, and a smaller \(\gamma\) makes the preference stronger. \(\gamma\) has a uniform prior on \((0, 1)\), so the prior on \(K\) is hierarchical. The package exposes \(\gamma\) as `prior_gamma`. The default is \(0.9\).

## Choosing the number of bins

\(K\) and \(\gamma\) are chosen by their maximum a posteriori estimates (section 2.3). Leave `nbins` as `None` to run that selection. Pass an integer to fix \(K\).

## Predictive probability of a bin

The bin probabilities are integrated out. The posterior predictive probability of bin \(s\), equation (13) in the paper, is

\[
\frac{\alpha_s + n_s}{\sum_k (\alpha_k + n_k)},
\]

where \(n_s\) is the count in bin \(s\). `score_samples` puts that ratio inside a logarithm.

## Score

Features are treated as independent. Equation (14) writes the anomaly score as the arithmetic mean of the per-feature log predictive probabilities. That mean is the logarithm of the geometric mean of the probabilities. The paper cites Nelson (2017) for using a geometric mean to average probabilities.

`score_samples` returns the sum of those log probabilities rather than the mean. For a fixed number of bins the division does not change which rows look most anomalous. A more negative sum means a rarer combination of bins.

`contamination` is the fraction of the training scores used as the decision threshold: the threshold is the empirical quantile of the training scores at that fraction. `decision_function` subtracts the threshold from the sum. A value at or below zero is an outlier. `predict` returns `-1` for those rows and `1` for the others.

## Explanations

The score is an unweighted sum of per-feature log probabilities. The features that pull a row toward the outlier side are the ones whose bins are rare in the training counts.

`Explainer.get_explanation` lists those features for each row. The default length of the list is five (`nof_feat_expl`). A relative-frequency threshold, `0.2` per feature unless you pass `thresholds`, decides which levels count as rare. For a numeric feature the reference shown next to the value is the empirical distribution function of that feature. For a categorical feature the reference is the mode of its probability mass function.

`global_feat_imp` ranks features by how often they appear among the rare ones, scaled to the unit interval. It is computed from the rows passed to the latest `predict` or `decision_function` call, because those calls fill the frequency table the explainer reads.

Section 3.3 of Vosseler (2022) also fits a supervised surrogate to the scores of a whole outlier ensemble and explains that surrogate. This package does not implement that surrogate. The explanations above are the direct BHAD terms.
