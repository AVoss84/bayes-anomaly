# Algorithm

BHAD scores an observation by how rare its feature values are under a histogram model. Each feature is an independent histogram. The score of an observation is a sum of one log probability per feature, so the features that make the observation anomalous can be read off that sum. Fitting and scoring grow linearly with the number of observations and the number of bins.

The derivation follows [Vosseler (2022)][vosseler-2022], [sections 2.1][sec-2-1]–[2.4][sec-2-4]. Equation numbers below are that paper’s. [Vosseler (2023)][vosseler-2023] discusses the same linear score as a local and global explanation. A talk with the same material is the [PyCon DE & PyData Berlin 2023 presentation](https://www.youtube.com/watch?v=_8zfgPTD-d8&list=PLGVZCDnMOq0peDguAzds7kVmBr8avp46K&index=8).

## Likelihood

A numeric feature is a piecewise-constant density on knots \(\xi_0 < \xi_1 < \cdots < \xi_K\), as in [Knuth (2019)][knuth-2019] and [section 2.1][sec-2-1]. Bin \(k\) is the half-open interval \(B_k = [\xi_{k-1}, \xi_k)\) with width \(\nu_k = \xi_k - \xi_{k-1}\). The paper takes the widths equal, \(\nu_k = \nu\), so the range covered by the \(K\) bins is \(V = K\nu\).

The density of one observation is

\[
f(y_i \mid \pi, \xi, K)
  = \sum_{k=1}^{K} \mathbf{1}(y_i \in B_k)\, \frac{\pi_k}{\nu_k},
\]

where \(\pi_k = \Pr(y_i \in B_k)\) and \(\sum_k \pi_k = 1\). The indicator \(z_i^{(k)} = \mathbf{1}(y_i \in B_k)\) is the one-hot assignment of \(y_i\). Stacking these indicators gives a matrix \(Z\) whose rows sum to 1. The counts

\[
n_k = \sum_{i=1}^{N} z_i^{(k)}
\]

are the sufficient statistics of a multinomial likelihood for \(\pi\).

A categorical feature skips the knots. Each observed level is its own bin.

## Priors

Given \(K\), the bin probabilities have a Dirichlet prior. The Jeffreys setting used in the paper is \(\alpha_k = 1/2\) for every bin, [equation (3)][eq-3]:

\[
p(\pi \mid K) \propto \prod_{k=1}^{K} \pi_k^{-1/2}.
\]

That value is the `alpha` argument of `BHAD`. After the counts are observed, conjugacy gives

\[
\pi \mid K, Z \sim \mathrm{Dirichlet}(\alpha_1 + n_1, \ldots, \alpha_K + n_K).
\]

The bin count has the truncated geometric prior of [Scargle et al. (2013)][scargle-2013], [equation (4)][eq-4]. For \(0 < \gamma < 1\) and an upper limit \(K_{\max}\),

\[
p(K \mid \gamma, K_{\max})
  = c_0 \, \gamma^{K},
  \qquad K = 1, \ldots, K_{\max}.
\]

A smaller \(\gamma\) puts more mass on histograms with fewer bins. The paper normalizes with \(c_0 = (1-\gamma)/(1-\gamma^{K_{\max}+1})\) and puts a uniform prior on \(\gamma \in (0,1)\), so the prior on \(K\) is hierarchical, [equation (5)][eq-5].

## Choosing the number of bins

The marginal likelihood of a bin count, after \(\pi\) is integrated out under the Jeffreys prior, is [equation (10)][eq-10]:

\[
f(Z \mid K)
  = \left(\frac{K}{V}\right)^{N}
    \frac{\Gamma(K/2)}{\Gamma(1/2)^{K}}
    \frac{\prod_{k=1}^{K} \Gamma(n_k + 1/2)}{\Gamma(N + K/2)}.
\]

On a fixed range \(V\) the factor \(V^{-N}\) does not change the mode. The log score the package evaluates for candidate \(K\) is

\[
\ell(K)
  = N \log K
    + \log\Gamma(K/2)
    - K \log\Gamma(1/2)
    - \log\Gamma(N + K/2)
    + \sum_{k=1}^{K} \log\Gamma(n_k + 1/2).
\]

[Section 2.3][sec-2-3] then takes a joint MAP. The marginal posterior of \(\gamma\) sums the joint prior against this likelihood, [equation (7)][eq-7], and \(\hat\gamma\) is its mode. The conditional posterior of \(K\) at that \(\hat\gamma\), [equation (11)][eq-11], supplies \(\hat K\).

`nbins=None` asks the package to choose \(K\). It does not plug in a single \(\gamma\). It averages the geometric prior over a 30-point grid on \((10^{-4}, 1-10^{-4})\) with Simpson’s rule, adds \(\ell(K)\), and takes the mode of that marginal posterior. The search runs from \(K = 1\) up to `prior_max_M`. When that argument is left unset, the cap is \(\min(250, \lceil\sqrt{N}\rceil)\). Passing an integer `nbins` skips the search and fixes \(K\).

`prior_gamma` is stored on the model and is not read by this search.

## Knots

The paper treats the knots as given. The package places them after \(K\) is chosen.

- `lower` left unset: \(K+1\) edges spaced from \(\min(y) - k\cdot\mathrm{sd}(y)\) to \(\max(y) + k\cdot\mathrm{sd}(y)\). The first bin is extended to \(-\infty\) and an extra bin runs from the last edge to \(+\infty\). `k` defaults to 1.
- `lower=0`: negative values are clipped to 0, the first edge is 0, and the last finite edge is \(\max(y) + k\cdot\mathrm{sd}(y)\), again with a final bin to \(+\infty\).

A column whose variance is below `eps` (default \(0.001\)) is not given a MAP bin count. Its bin count is the number of distinct values, and a small jitter is added so the cuts stay unique.

## Predictive probability

For a new assignment \(z^{(s)} = 1\), integrating \(\pi\) out of the Dirichlet posterior leaves [equation (13)][eq-13]:

\[
f(z^{(s)} = 1 \mid \hat K, Z)
  = \frac{\alpha_s + n_s}{\sum_{k=1}^{\hat K}(\alpha_k + n_k)}.
\]

`score_samples` uses the logarithm of this ratio. The denominator in the package sums over every bin of every feature, because all one-hot columns share one Dirichlet. That denominator is the same for every observation, so the ordering of the scores matches the per-feature ratio in [equation (13)][eq-13].

### Training observations: leave one out

A training observation is part of the counts \(n_k\) it would be scored with. It adds one to the count of each bin it occupies, which matters most for the rarest bins: a bin that holds only this observation gets \(\alpha + 1\) instead of \(\alpha\) in the numerator, three times as much for \(\alpha = 1/2\). A new observation with the same values gets no such count.

The training scores therefore use the posterior of all other training observations. For training observation \(i\) and its bin \(s\) in feature \(j\),

\[
f(z_i^{(s)} = 1 \mid \hat K, Z_{-i})
  = \frac{\alpha_s + n_s - 1}{\sum_{k}(\alpha_k + n_k) - D},
\]

where \(D\) is the number of features: leaving the observation out removes one count from each feature. This equals the score the observation would get as new data from a model fitted without it. Training and new observations are then scored on the same footing, and the threshold, a quantile of the training scores, flags about a `contamination` share of new observations from the same distribution. With the observation's own count included, the threshold flagged two to three times that share on small or categorical-heavy data.

## Score

Features are treated as independent. Let \(s_{ij}\) be the bin that feature \(j\) assigns to observation \(i\), and let \(M = \sum_{j=1}^{D} K_j\) be the total number of bins. [Equation (14)][eq-14] is the arithmetic mean of the log predictive probabilities, which is the log of their geometric mean ([Nelson 2017][nelson-2017]):

\[
S(z_i)
  = \frac{1}{M}
    \sum_{j=1}^{D}
    \log f\!\left(z_{i,j}^{(s_{ij})} = 1 \mid \hat K_j, Z_j\right).
\]

`score_samples` returns the sum inside that expression and does not divide by \(M\). For a fitted model the divisor is the same for every observation, so the most anomalous observations are the same ones. A more negative value means a rarer combination of bins.

`contamination` is the left-tail fraction of the training scores. The threshold is the empirical quantile of those scores at that fraction. `decision_function` subtracts the threshold from the sum. A value at or below zero is an outlier. `predict` returns `-1` for those observations and `1` for the others.

The score is a single number. [Uncertainty](uncertainty.md) describes its posterior distribution and the posterior probability that an observation is an outlier.

## Procedure

This is the calculation in [section 2.4][sec-2-4], in the form the package runs.

1. Drop columns named in `exclude_col`.
2. For each numeric column, choose \(K\) as above and cut the column at the knots. A categorical column keeps one bin per observed level.
3. One-hot encode the binned frame. Observation \(i\) has a single 1 in the bin occupied by each feature. An unseen categorical level is mapped to the `OTHERS` bin. The package never builds this matrix: it keeps one integer per observation and feature, the index of the bin that holds the 1 (`active_columns_`), so memory grows with the number of features and not with the number of bins or levels.
4. Set \(n_k\) to the column sums and \(\alpha_k = \alpha\) (default \(1/2\)).
5. The contribution of bin \(k\) is \(\log((\alpha_k + n_k) / \sum_k (\alpha_k + n_k))\).
6. The score of observation \(i\) is the sum of the contributions of the bins that observation occupies. For a training observation the contributions leave its own counts out, \(\log((\alpha_k + n_k - 1) / (\sum_k (\alpha_k + n_k) - D))\) (see [Training observations: leave one out](#training-observations-leave-one-out)).
7. The threshold is the `contamination` quantile of the training scores. Observations at or below it are outliers.

Scoring the training frame itself (same columns, index and values; an equal copy counts) returns the stored training scores. Any other frame is cut at the training knots, encoded with the one-hot encoder fitted on the training bins, and scored with the training contributions from step 5. Its own bin counts are not added to \(n_k\), so the score of an observation does not depend on the other observations scored with it, and new scores are on the same scale as the threshold.

## Explanations

The score is an unweighted sum of per-feature log probabilities. The features that pull an observation toward the outlier side are the ones whose bins are rare in the training counts.

`Explainer.get_explanation` lists those features for each observation. The default length of the list is five (`nof_feat_expl`). A relative-frequency threshold, `0.2` per feature unless you pass `thresholds`, decides which levels count as rare. For a numeric feature the reference shown next to the value is the empirical distribution function of that feature. For a categorical feature the reference is the mode of its probability mass function.

`global_feat_imp` ranks features by how often they appear among the rare ones, scaled to the unit interval. It is computed from the observations passed to the latest `predict` or `decision_function` call, because those calls record, for each of those observations, the training count of the bin it falls into, which is the table the explainer reads.

[Section 3.3 of Vosseler (2022)][sec-3-3] also fits a supervised surrogate to the scores of a whole outlier ensemble and explains that surrogate. This package does not implement that surrogate. The explanations above are the direct BHAD terms.

[vosseler-2022]: https://www.mdpi.com/2227-9091/10/7/132/htm
[vosseler-2023]: https://www.researchgate.net/publication/364265660_BHAD_Explainable_anomaly_detection_using_Bayesian_histograms
[sec-2-1]: https://www.mdpi.com/2227-9091/10/7/132/htm#sec2dot1-risks-10-00132
[sec-2-3]: https://www.mdpi.com/2227-9091/10/7/132/htm#sec2dot3-risks-10-00132
[sec-2-4]: https://www.mdpi.com/2227-9091/10/7/132/htm#sec2dot4-risks-10-00132
[sec-3-3]: https://www.mdpi.com/2227-9091/10/7/132/htm#sec3dot3-risks-10-00132
[eq-3]: https://www.mdpi.com/2227-9091/10/7/132/htm#FD3-risks-10-00132
[eq-4]: https://www.mdpi.com/2227-9091/10/7/132/htm#FD4-risks-10-00132
[eq-5]: https://www.mdpi.com/2227-9091/10/7/132/htm#FD5-risks-10-00132
[eq-7]: https://www.mdpi.com/2227-9091/10/7/132/htm#FD7-risks-10-00132
[eq-10]: https://www.mdpi.com/2227-9091/10/7/132/htm#FD10-risks-10-00132
[eq-11]: https://www.mdpi.com/2227-9091/10/7/132/htm#FD11-risks-10-00132
[eq-13]: https://www.mdpi.com/2227-9091/10/7/132/htm#FD13-risks-10-00132
[eq-14]: https://www.mdpi.com/2227-9091/10/7/132/htm#FD14-risks-10-00132
[knuth-2019]: https://doi.org/10.1016/j.dsp.2019.102581
[scargle-2013]: https://doi.org/10.1088/0004-637X/764/2/167
[nelson-2017]: https://doi.org/10.3390/e19060286
