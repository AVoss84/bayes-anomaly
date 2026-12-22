# Uncertainty

`score_samples` returns one number per observation, the **predictive score**. It is unchanged, and `predict` and the threshold still use it. But the bin probabilities behind it are uncertain: each feature has a Dirichlet posterior over them. The score of an observation is a function of these parameters, \(S(x_i; \pi) = \log p(x_i \mid \pi)\) (the parameters are often written \(\theta\); here \(\theta = \pi\)). Because \(\pi\) has a posterior, so does this function: each observation has a posterior distribution of its score. `score_posterior` summarizes that distribution: its mean, the **posterior mean score** \(\bar S_i = E[S(x_i; \pi) \mid Z]\) (column `mean`), its standard deviation (`sd`) and its highest density interval. The predictive score is a different summary: it is not the mean of this distribution (see [below](#why-they-differ)). `outlier_probability` gives the posterior probability that an observation is an outlier, including the uncertainty of the threshold.

```python
from bhad.model import BHAD

model = BHAD(contamination=0.01, num_features=num_cols, cat_features=cat_cols, nbins=None)
model.fit(X_train)

posterior = model.score_posterior(X_new, n_draws=500, hdi_prob=0.95, random_state=0)
# columns: score (= predictive score = score_samples); mean (= posterior mean score),
# sd, hdi_lower, hdi_upper (summaries of the posterior of the score as a function of pi)
p_outlier = model.outlier_probability(X_new, n_draws=500, random_state=0)
```

Notation follows the [Algorithm](algorithm.md) page: features \(j = 1, \ldots, D\); \(s_{ij}\) the bin of observation \(i\) in feature \(j\); \(n_{jk}\) the training count of bin \(k\) of feature \(j\); \(a_{jk} = \alpha + n_{jk}\) its posterior parameter; and \(A_j = \sum_k a_{jk}\). Posterior draws are indexed \(r = 1, \ldots, R\), with \(R\) the `n_draws` argument.

## Predictive score and posterior mean score

### Model

The bin probabilities \(\pi_j = (\pi_{j1}, \ldots, \pi_{jK_j})\) of feature \(j\) are unknown. Their posterior given the training data \(Z\) is

\[
\pi_j \mid Z \sim \mathrm{Dirichlet}(a_{j1}, \ldots, a_{jK_j}),
\]

independently over features. Given \(\pi\), the data density of observation \(i\) is the product of the probabilities of the bins it falls into, one per feature:

\[
p(x_i \mid \pi) = \prod_{j=1}^{D} \pi_{j, s_{ij}} .
\]

Here \(s_{ij} \in \{1, \ldots, K_j\}\) is the index of the bin that observation \(i\) falls into for feature \(j\), so \(\pi_{j, s_{ij}}\) is the probability of that bin. For example, if feature \(j\) is age and passenger \(i\), aged 34, falls into age bin 5, then \(s_{ij} = 5\) and the factor for age is \(\pi_{j, 5}\). Each observation contributes exactly one factor per feature.

Every expectation \(E[\,\cdot \mid Z]\) below is over this posterior of \(\pi\), that is, over the plausible values of the bin probabilities given the training data. It is never an average over bins: the bins \(s_{ij}\) of the observation stay fixed.

### Definitions

The log density \(\log p(x_i \mid \pi)\) is a function of the parameters \(\pi\). With \(\pi\) uncertain, it has a posterior distribution, and the posterior mean score is the mean of that distribution. Both scores summarize the data density over the posterior of \(\pi\). They differ only in the order of the logarithm and the expectation:

\[
S_i = \log E\big[p(x_i \mid \pi) \mid Z\big]
\qquad\qquad
\bar S_i = E\big[\log p(x_i \mid \pi) \mid Z\big].
\]

- The **predictive score** \(S_i\) averages the density, then takes the log. \(E[p(x_i \mid \pi) \mid Z] = \int p(x_i \mid \pi)\, p(\pi \mid Z)\, d\pi = p(x_i \mid Z)\) is the posterior predictive probability of the observation ([equation (13)][eq-13]).
- The **posterior mean score** \(\bar S_i\) takes the log of the density, then averages. It is the mean of the posterior of the score function \(\pi \mapsto \log p(x_i \mid \pi)\), that is, the average of the log likelihood over plausible values of \(\pi\).

### Closed forms

Predictive score:

\[
\begin{aligned}
S_i &= \log E\Big[\prod_{j} \pi_{j, s_{ij}} \,\Big|\, Z\Big] \\
    &= \log \prod_{j} E\big[\pi_{j, s_{ij}} \mid Z\big]
       && \text{the features' posteriors are independent} \\
    &= \sum_{j} \log \frac{a_{j, s_{ij}}}{A_j}
       && \text{mean of a Dirichlet component: } E[\pi_{jk} \mid Z] = a_{jk} / A_j .
\end{aligned}
\]

Posterior mean score:

\[
\begin{aligned}
\bar S_i &= E\Big[\sum_{j} \log \pi_{j, s_{ij}} \,\Big|\, Z\Big] \\
    &= \sum_{j} E\big[\log \pi_{j, s_{ij}} \mid Z\big]
       && \text{linearity of the expectation} \\
    &= \sum_{j} \big(\psi(a_{j, s_{ij}}) - \psi(A_j)\big)
       && \pi_{jk} \mid Z \sim \mathrm{Beta}(a_{jk}, A_j - a_{jk}) .
\end{aligned}
\]

\(\psi\) is the digamma function. The last step uses that a single component of a Dirichlet is Beta distributed, and that \(E[\log \pi] = \psi(a) - \psi(a + b)\) for \(\pi \sim \mathrm{Beta}(a, b)\).

| | Predictive score \(S_i\) | Posterior mean score \(\bar S_i\) |
|---|---|---|
| definition | \(\log E[p(x_i \mid \pi) \mid Z]\) | \(E[\log p(x_i \mid \pi) \mid Z]\) |
| closed form | \(\sum_j \big(\log a_{j, s_{ij}} - \log A_j\big)\) | \(\sum_j \big(\psi(a_{j, s_{ij}}) - \psi(A_j)\big)\) |
| returned by | `score_samples`; column `score` | column `mean` of `score_posterior` |
| used for | the threshold, `predict`, `decision_function` | describing uncertainty only |

### Why they differ

The logarithm is concave, so by Jensen's inequality the log of an average is at least the average of the logs:

\[
\bar S_i \;\le\; S_i ,
\]

with equality only if \(p(x_i \mid \pi)\) does not vary over the posterior. Example: if a bin probability were equally likely to be 0.01 or 0.03, the predictive score would use \(\log 0.02 = -3.91\) and the posterior mean score \(\tfrac12(\log 0.01 + \log 0.03) = -4.06\). The gap is small when the bin probabilities are well determined and grows in rare bins ([Standard deviation](#standard-deviation)).

### Scale

Both columns are reported on the scale of `score_samples`, so they can be compared with each other and with the threshold. `score_samples` divides by the total over all bins, \(A = \sum_j A_j\), instead of by each \(A_j\). Because an observation falls into exactly one bin per feature, this adds the same constant \(c = \sum_j \log (A_j / A)\) to every observation; both columns add \(c\). `score_samples` also does not divide by the number of bins as [equation (14)][eq-14] does ([Algorithm](algorithm.md#score)). Neither difference changes the ranking of the observations.

A training observation is scored without its own counts: \(a_{j, s_{ij}} - 1\) and \(A_j - 1\) replace \(a_{j, s_{ij}}\) and \(A_j\) in both closed forms ([Training observations](#training-observations)).

## Standard deviation

The log likelihood is a sum over features of \(\log \pi_{j, s_{ij}}\). These terms are independent because the features' posteriors are, so there are no covariance terms, and for \(\pi \sim \mathrm{Beta}(a, b)\), \(\mathrm{Var}[\log \pi] = \psi'(a) - \psi'(a + b)\) with the trigamma function \(\psi'\):

\[
\mathrm{Var}\big[\log p(x_i \mid \pi) \mid Z\big] = \sum_{j} \big(\psi'(a_{j, s_{ij}}) - \psi'(A_j)\big).
\]

The columns `mean` and `sd` are these closed forms plus \(c\) for `mean`; no draws are involved. \(\psi'(a)\) is about \(1/a\) for large \(a\) and above \(1/a^2\) for small \(a\), so the variance is large only for bins with few training observations. The contribution of one feature with 1,000 training observations, 10 bins and \(\alpha = 1/2\), so \(A_j = 1{,}005\):

| training count \(n\) | predictive score term \(\log (a / A_j)\) | posterior mean score term \(\psi(a) - \psi(A_j)\) | sd | 95% HDI |
|---:|---:|---:|---:|---|
| 300 | −1.21 | −1.21 | 0.05 | [−1.30, −1.11] |
| 30 | −3.50 | −3.51 | 0.18 | [−3.87, −3.17] |
| 1 | −6.51 | −6.88 | 0.97 | [−8.82, −5.19] |
| 0 | −7.61 | −8.88 | 2.22 | [−13.34, −5.54] |

Rare bins are where the candidate outliers are, so the uncertainty is largest exactly where the outlier decision is made.

## Score draws and intervals

A posterior draw \(\pi^{(r)}\) gives the **score draw** of observation \(i\), its log likelihood under that draw on the scale of `score_samples`:

\[
S_i^{(r)} = \log p\big(x_i \mid \pi^{(r)}\big) + c .
\]

The average of the score draws approaches the posterior mean score \(\bar S_i + c\) as \(R\) grows, not the predictive score.

The distribution of \(\log \pi_{jk}\) has a long left tail when \(a_{jk}\) is small, so mean ± 2 sd is a poor interval. `score_posterior` reports the highest density interval (HDI): the shortest interval that holds `hdi_prob` (default 0.95) of the \(R\) score draws. Each term \(\log \pi_{jk}\) has a log-concave density when \(A_j - a_{jk} \ge 1\), which holds unless a feature is constant in the training data. A sum of independent log-concave terms is log-concave and therefore unimodal, and for a unimodal distribution the shortest interval is the HDI. With \(R = 500\) the endpoints carry Monte Carlo error; raise `n_draws` for precise intervals on rare observations.

## Training observations

`fit` scores a training observation without its own counts ([leave one out](algorithm.md#training-observations-leave-one-out)), and so does the posterior: an observation in bin \(k\) of feature \(j\) uses the posterior \(\mathrm{Dirichlet}\) with \(a_{jk} - 1\) in place of \(a_{jk}\). Its predictive score then equals the stored training score.

One set of Gamma draws serves every leave-one-out posterior. A Dirichlet draw is a vector of independent Gamma variables divided by their sum. For each occupied bin, \(G_k \sim \mathrm{Gamma}(a_k)\) is built as \(G_k^{-} + E_k\) with independent \(G_k^{-} \sim \mathrm{Gamma}(a_k - 1)\) and \(E_k \sim \mathrm{Gamma}(1)\). Then \(G_k / \sum_l G_l\) is a draw of bin \(k\) from the full posterior, and \(G_k^{-} / (\sum_l G_l - E_k)\) an exact draw of bin \(k\) from the posterior without one observation in that bin. New observations use the full posterior of the same draw.

## Probability of being an outlier

The threshold is the `contamination` quantile of the training scores, so it depends on \(\pi\) as well. In each draw \(r\):

1. compute the score draw of every training observation (leave one out);
2. take their `contamination` quantile as the threshold draw \(\tau^{(r)}\);
3. compare the score draw \(S_i^{(r)}\) of the observation with \(\tau^{(r)}\).

The posterior probability of being an outlier is the share of draws in which the observation is at or below the threshold:

\[
P(\text{outlier}_i \mid Z) \approx \frac{1}{R} \sum_{r=1}^{R} \mathbf{1}\!\left[S_i^{(r)} \le \tau^{(r)}\right].
\]

A value of 1 means the observation is flagged under every plausible set of bin probabilities; 0.3 means in about a third of them, whatever `predict` says.

The threshold must be drawn as well, not taken from `fit`. The fitted threshold is a quantile of predictive scores, while score draws scatter around the lower posterior mean score ([Why they differ](#why-they-differ)). Comparing score draws with the fitted threshold would compare two different quantities and flag observations in rare bins too often. On the Titanic training data with `contamination=0.01`, the mean \(P(\text{outlier})\) is 3.5% with the fitted threshold and 1.1% with the threshold draws; only the threshold draws reproduce the share `fit` is built to flag.

## Results on the examples

Titanic (458 training, 226 test observations, 8 features) and the [toy data](examples/toy.md) (33,500 training, 16,500 test, 30 features), `contamination=0.01`, \(R = 500\):

| | Titanic | Toy |
|---|---:|---:|
| median / 99% quantile of `sd` (training) | 0.99 / 2.25 | 0.13 / 0.64 |
| median width of the 95% HDI (training) | 3.70 | 0.49 |
| training observations flagged by `predict` | 5 | 335 |
| of those with \(P(\text{outlier}) > 0.9\) | 0 | 328 |
| of those with \(P(\text{outlier}) \le 0.5\) | 4 | 2 |
| unflagged observations with \(P(\text{outlier}) > 0.5\) | 0 | 0 |

On the toy data the flagged observations are outliers in nearly every draw. On Titanic, with few observations and many rare levels, four of the five are flagged in fewer than half the draws: the data do not pin down which is the most unusual.

The three Titanic test observations with the lowest predictive scores:

| score | mean | sd | hdi_lower | hdi_upper | \(P(\text{outlier})\) |
|---:|---:|---:|---:|---:|---:|
| −35.67 | −37.32 | 2.43 | −43.07 | −33.93 | 0.35 |
| −35.63 | −35.94 | 0.82 | −37.55 | −34.42 | 0.00 |
| −35.63 | −35.94 | 0.82 | −37.55 | −34.42 | 0.00 |

The predictive scores are almost equal and `predict` flags none of them, but the first falls into rarer bins: its interval is three times as wide, and it is an outlier in 35% of the draws.

## Draws and plots

`score_posterior_draws` returns the score draws and threshold draws behind both summaries:

```python
result = model.score_posterior_draws(X_new, n_draws=500, random_state=0)
result.summary          # score, mean, sd, hdi_lower, hdi_upper, p_outlier
result.score_draws      # one row per observation, one column per draw
result.threshold_draws  # the threshold in each draw
result.plot(observations=[49, 111])
```

With the same `random_state`, `summary` equals `score_posterior` and `p_outlier` equals `outlier_probability`. The score draws take `len(X) * n_draws * 8` bytes (800 MB for 200,000 observations and 500 draws); for large data use the two summary methods. `plot` needs matplotlib (`pip install 'bhad[plot]'`). The notebook [`Uncertainty_Example.ipynb`](https://github.com/AVoss84/bayes-anomaly/blob/main/src/notebooks/Uncertainty_Example.ipynb) runs this page on the Titanic data.

![Score posteriors of two Titanic test observations and the threshold posterior](assets/score-posterior-titanic.png)

The grey histogram is the threshold posterior and the dashed line the fitted threshold. Each observation has the histogram of its score draws, its 95% HDI as a bar and its predictive score as a tick. Observation 111 is flagged in 2 of 500 draws, because its score draws and the threshold draws overlap only in their tails. Observation 49 has the same predictive score but a long left tail, so it is flagged in 35%.

The threshold draws (mean −38.15) sit below the fitted threshold (−36.08) for two reasons. First, each training observation's score draws scatter around its posterior mean score, which lies below its predictive score ([Why they differ](#why-they-differ)); this accounts for about 0.7 of the gap. Second, in each draw, observations with wide posteriors land among the lowest by chance, which stretches the tail and lowers its quantile. Both effects vanish as bins fill; on the toy data the two are −204.10 and −204.04.

## Scope and cost

The posterior is conditional on `fit`: the knots and number of bins are fixed at their MAP values, \(\alpha\) and `contamination` are fixed, and features are independent. Uncertainty from these choices is not included.

Each draw needs one Gamma variable per bin, and scoring is done in chunks, so memory stays bounded. With 10 numeric and 2 categorical features, \(R = 500\) and new data one fifth the training size:

| training observations | `score_posterior`, new / training | `outlier_probability`, new / training | peak memory |
|---:|---:|---:|---:|
| 100,000 | 1.2 s / 1.8 s | 1.2 s / 1.0 s | 0.2 GB |
| 1,000,000 | 9.7 s / 16 s | 13 s / 11 s | 0.5 GB |

`fit`, `score_samples`, `predict` and the explainer do not use any of this and run as before.

[eq-13]: https://www.mdpi.com/2227-9091/10/7/132/htm#FD13-risks-10-00132
[eq-14]: https://www.mdpi.com/2227-9091/10/7/132/htm#FD14-risks-10-00132
