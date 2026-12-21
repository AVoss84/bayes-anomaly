# Uncertainty

`score_samples` returns one number per observation, but the bin probabilities behind it are uncertain: each feature has a Dirichlet posterior over them. So each score has a posterior distribution too. `score_posterior` summarizes it (mean, standard deviation, highest density interval), and `outlier_probability` gives the posterior probability that an observation is an outlier, including the uncertainty of the threshold.

```python
from bhad.model import BHAD

model = BHAD(contamination=0.01, num_features=num_cols, cat_features=cat_cols, nbins=None)
model.fit(X_train)

posterior = model.score_posterior(X_new, n_draws=500, hdi_prob=0.95, random_state=0)
# columns: score (= score_samples), mean, sd, hdi_lower, hdi_upper
p_outlier = model.outlier_probability(X_new, n_draws=500, random_state=0)
```

Notation follows the [Algorithm](algorithm.md) page: features \(j = 1, \ldots, D\), \(s_{ij}\) the bin of observation \(i\) in feature \(j\), \(a_k = \alpha + n_k\) the posterior parameter of bin \(k\) with training count \(n_k\), and \(A_j\) the sum of the \(a_k\) of feature \(j\). Posterior draws are indexed \(r = 1, \ldots, R\), with \(R\) the `n_draws` argument.

## Score and posterior

Under fixed bin probabilities \(\pi\), observation \(i\) has the log likelihood

\[
L_i(\pi) = \sum_{j=1}^{D} \log \pi_{j, s_{ij}},
\qquad
\pi_j \mid Z \sim \mathrm{Dirichlet}(a_{j1}, \ldots, a_{jK_j})
\]

independently over features. \(L_i(\pi)\) inherits a posterior from \(\pi\). The score is a different summary of it: the log posterior predictive, which averages over \(\pi\) *before* taking the log ([equation (13)][eq-13]):

\[
\text{score}_i = \log E\big[e^{L_i(\pi)} \mid Z\big] = \sum_j \log \frac{a_{j, s_{ij}}}{A_j}.
\]

The log is concave, so by Jensen's inequality the posterior mean lies below the score:

\[
E\big[L_i(\pi) \mid Z\big] \;\le\; \text{score}_i .
\]

The gap grows with the spread of \(L_i(\pi)\), which is large only for rare bins (next section).

`score_samples` normalizes over all bins at once instead of per feature. That shifts every observation by the same constant \(c = \sum_j \log (A_j / A)\), so all reported numbers add \(c\) and are on the scale of `score_samples` and the threshold. The column `score` is the `score_samples` value itself.

## Mean and standard deviation

Each \(\pi_{jk}\) is \(\mathrm{Beta}(a_{jk}, A_j - a_{jk})\), and an observation uses one bin per feature, so the moments are exact sums, with digamma \(\psi\) and trigamma \(\psi'\):

\[
E[L_i(\pi)] = \sum_{j} \big(\psi(a_{j, s_{ij}}) - \psi(A_j)\big),
\qquad
\mathrm{Var}[L_i(\pi)] = \sum_{j} \big(\psi'(a_{j, s_{ij}}) - \psi'(A_j)\big).
\]

`mean` and `sd` use these formulas; no draws are involved. Because \(\psi'(a)\) is about \(1/a\) for large \(a\) and above \(1/a^2\) for small \(a\), the uncertainty sits in rare bins. One feature with 1,000 training observations, 10 bins and \(\alpha = 1/2\):

| training count \(n\) | \(\log E[\pi]\) (in `score`) | \(E[\log \pi]\) (in `mean`) | sd | 95% HDI |
|---:|---:|---:|---:|---|
| 300 | −1.21 | −1.21 | 0.05 | [−1.30, −1.11] |
| 30 | −3.50 | −3.51 | 0.18 | [−3.87, −3.17] |
| 1 | −6.51 | −6.88 | 0.97 | [−8.82, −5.19] |
| 0 | −7.61 | −8.88 | 2.22 | [−13.34, −5.54] |

Rare bins are where the candidate outliers are, so the uncertainty is largest exactly where the outlier decision is made.

## Intervals

The posterior of \(\log \pi_{jk}\) has a long left tail for small \(a_{jk}\), so mean ± 2 sd is a poor interval. `score_posterior` reports the highest density interval (HDI): the shortest interval holding `hdi_prob` (default 0.95) of \(R\) draws. The posterior is a sum of independent log-concave terms, hence unimodal, so the shortest interval is the HDI. With \(R = 500\) the endpoints carry Monte Carlo error; raise `n_draws` for precise intervals on rare observations.

## Training observations

`fit` scores a training observation without its own counts ([leave one out](algorithm.md#training-observations-leave-one-out)), and so does the posterior: an observation in bin \(k\) uses \(a_{jk} - 1\) and \(A_j - 1\), so `score` again equals the stored training score.

One set of Gamma draws serves every leave-one-out posterior. Each occupied bin's \(G_k \sim \mathrm{Gamma}(a_k)\) is built as \(G_k^{-} + E_k\) with \(G_k^{-} \sim \mathrm{Gamma}(a_k - 1)\) and \(E_k \sim \mathrm{Gamma}(1)\). Then \(G_k / \sum_l G_l\) is a draw from the full posterior and \(G_k^{-} / (\sum_l G_l - E_k)\) an exact draw from the posterior without one observation in bin \(k\). New observations use the full posterior of the same draw.

## Probability of being an outlier

The threshold is the `contamination` quantile of the training scores, so it depends on \(\pi\) too. In each draw \(r\), the training observations are scored (leave one out), their quantile gives \(\tau^{(r)}\), and the observation is compared with it:

\[
P(\text{outlier} \mid Z) \approx \frac{1}{R} \sum_{r=1}^{R} \mathbf{1}\!\left[L(\pi^{(r)}) + c \le \tau^{(r)}\right].
\]

A value of 1 means the observation is flagged under every plausible set of bin probabilities; 0.3 means in about a third of them, whatever `predict` says.

The threshold must be drawn as well. The draws sit below the score on average (Jensen), so comparing them with the fixed fitted threshold flags rare-bin observations too often. On the Titanic training data with `contamination=0.01`, the mean \(P(\text{outlier})\) is 3.5% with the fixed threshold and 1.1% with the drawn one; only the drawn threshold reproduces the share `fit` is built to flag.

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

The three Titanic test observations with the lowest scores:

| score | mean | sd | hdi_lower | hdi_upper | \(P(\text{outlier})\) |
|---:|---:|---:|---:|---:|---:|
| −35.67 | −37.32 | 2.43 | −43.07 | −33.93 | 0.35 |
| −35.63 | −35.94 | 0.82 | −37.55 | −34.42 | 0.00 |
| −35.63 | −35.94 | 0.82 | −37.55 | −34.42 | 0.00 |

The scores are almost equal and `predict` flags none of them, but the first falls into rarer bins: its interval is three times as wide, and it is an outlier in 35% of the draws.

## Draws and plots

`score_posterior_draws` returns the draws behind both summaries:

```python
result = model.score_posterior_draws(X_new, n_draws=500, random_state=0)
result.summary          # score, mean, sd, hdi_lower, hdi_upper, p_outlier
result.score_draws      # one row per observation, one column per draw
result.threshold_draws  # the threshold in each draw
result.plot(observations=[49, 111])
```

With the same `random_state`, `summary` equals `score_posterior` and `p_outlier` equals `outlier_probability`. The score draws take `len(X) * n_draws * 8` bytes (800 MB for 200,000 observations and 500 draws); for large data use the two summary methods. `plot` needs matplotlib (`pip install 'bhad[plot]'`). The notebook [`Uncertainty_Example.ipynb`](https://github.com/AVoss84/bayes-anomaly/blob/main/src/notebooks/Uncertainty_Example.ipynb) runs this page on the Titanic data.

![Score posteriors of two Titanic test observations and the threshold posterior](assets/score-posterior-titanic.png)

The grey histogram is the threshold posterior and the dashed line the fitted threshold. Each observation has its score posterior, its 95% HDI as a bar and its score as a tick. Observation 111 is flagged in 2 of 500 draws, because its draws and the threshold draws overlap only in their tails. Observation 49 has the same score but a long left tail, so it is flagged in 35%.

The threshold draws (mean −38.15) sit below the fitted threshold (−36.08) for two reasons. Jensen moves every training observation's draws below its score, which accounts for about 0.7 of the gap. The rest comes from the tail: in each draw, observations with wide posteriors land among the lowest by chance, which stretches the tail and lowers its quantile. Both effects vanish as bins fill; on the toy data the two are −204.10 and −204.04.

## Scope and cost

The posterior is conditional on `fit`: the knots and number of bins are fixed at their MAP values, \(\alpha\) and `contamination` are fixed, and features are independent. Uncertainty from these choices is not included.

Each draw needs one Gamma variable per bin, and scoring is done in chunks, so memory stays bounded. With 10 numeric and 2 categorical features, \(R = 500\) and new data one fifth the training size:

| training observations | `score_posterior`, new / training | `outlier_probability`, new / training | peak memory |
|---:|---:|---:|---:|
| 100,000 | 1.2 s / 1.8 s | 1.2 s / 1.0 s | 0.2 GB |
| 1,000,000 | 9.7 s / 16 s | 13 s / 11 s | 0.5 GB |

`fit`, `score_samples`, `predict` and the explainer do not use any of this and run as before.

[eq-13]: https://www.mdpi.com/2227-9091/10/7/132/htm#FD13-risks-10-00132
