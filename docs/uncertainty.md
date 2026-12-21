# Uncertainty

`score_samples` returns one number per observation. The model behind it is Bayesian, with a Dirichlet posterior over the bin probabilities of each feature, so the score of an observation under those probabilities has a posterior distribution too. `score_posterior` describes that distribution (mean, standard deviation, highest density interval), and `outlier_probability` gives the posterior probability that an observation is an outlier, including the uncertainty of the threshold.

Notation follows the [Algorithm](algorithm.md) page: features \(j = 1, \ldots, D\), \(s_{ij}\) the bin of observation \(i\) in feature \(j\), \(n_k\) the training count and \(\alpha_k = \alpha\) the prior parameter of bin \(k\), and \(M\) the total number of bins. Posterior draws are indexed \(r = 1, \ldots, R\), with \(R\) the `n_draws` argument.

## What the score is

Integrating \(\pi\) out of the Dirichlet posterior gives the predictive probability of bin \(s\), [equation (13)][eq-13]:

\[
f(z^{(s)} = 1 \mid Z) = \int \pi_s \, p(\pi \mid Z)\, d\pi = E[\pi_s \mid Z] = \frac{a_s}{A},
\qquad a_k = \alpha_k + n_k,
\]

with \(A\) the sum of the \(a_k\). The score is the sum over features of the logarithms of these predictive probabilities. It is the log posterior predictive of the observation: the parameters are integrated out before the log is taken, so the result is a single number and not a distribution.

Two different averages appear around this score and should not be confused:

- the expectation over \(\pi\) inside the log above, which is the posterior predictive of a Beta–Bernoulli (one bin against the rest) model;
- the \(1/M\) in [equation (14)][eq-14], an average over bins. It is the same constant for every observation and does not depend on \(\pi\), so it plays no role on this page: dividing every draw below by \(M\) would change no ranking, interval or probability.

## The posterior of the score

Under fixed bin probabilities, observation \(i\) has the log probability

\[
L_i(\pi) = \sum_{j=1}^{D} \log \pi_{j, s_{ij}},
\]

where \(\pi_j\) are the bin probabilities of feature \(j\). The posterior of each feature's bin probabilities is

\[
\pi_j \mid Z \sim \mathrm{Dirichlet}(a_{j1}, \ldots, a_{jK_j}),
\]

independently over features (each feature's bins include the `OTHERS` bin for unseen levels). \(L_i(\pi)\) is a function of \(\pi\), so it inherits a posterior distribution. That is what `score_posterior` describes.

### How the score relates to this posterior

The score and \(L_i(\pi)\) are different quantities. The score is the log posterior predictive \(\log p(x_i \mid Z)\), with \(\pi\) integrated out. \(L_i(\pi) = \log p(x_i \mid \pi)\) is the log likelihood under one value of \(\pi\). Because \(p(x_i \mid \pi) = e^{L_i(\pi)}\),

\[
\log p(x_i \mid Z)
  = \log \int p(x_i \mid \pi)\, p(\pi \mid Z)\, d\pi
  = \log E\big[e^{L_i(\pi)} \mid Z\big].
\]

The score is therefore one summary of the posterior of \(L_i(\pi)\): the log of the posterior mean of the likelihood. It holds exactly here, because the features are independent and \(E[\pi_{jk} \mid Z] = a_{jk} / A_j\). The posterior mean \(E[L_i(\pi) \mid Z]\), the mean of the log likelihood, is another summary. Jensen's inequality orders the two:

\[
E\big[L_i(\pi) \mid Z\big] \;\le\; \log E\big[e^{L_i(\pi)} \mid Z\big] = \log p(x_i \mid Z).
\]

The gap between them grows with the spread of \(L_i(\pi)\). On the Titanic test data, the logarithm of the mean of \(e^{L}\) over 20,000 draws recovers the score to two decimals: −35.68 against −35.67 for the lowest-scoring observation, whose draws have mean −37.34.

### Matching the scale of `score_samples`

`score_samples` normalizes over all \(M\) bins at once, with \(A = \sum_k a_k\), while the posterior above normalizes per feature, with \(A_j = \sum_{k \in j} a_k\). Because

\[
\log \frac{a_s}{A} = \log \frac{a_s}{A_j} + \log \frac{A_j}{A}
\]

and each observation occupies exactly one bin per feature, the two scales differ by the same constant for every observation:

\[
c = \sum_{j=1}^{D} \log \frac{A_j}{A}.
\]

`score_posterior` and `outlier_probability` add \(c\) to \(L_i(\pi)\), so every number they report is on the scale of `score_samples` and of the threshold. The column `score` of `score_posterior` is the `score_samples` value itself.

## Exact mean and variance

A single bin probability of a Dirichlet is Beta distributed, \(\pi_{jk} \sim \mathrm{Beta}(a_{jk}, A_j - a_{jk})\), and the moments of its logarithm are

\[
E[\log \pi_{jk}] = \psi(a_{jk}) - \psi(A_j),
\qquad
\mathrm{Var}[\log \pi_{jk}] = \psi'(a_{jk}) - \psi'(A_j),
\]

with the digamma function \(\psi\) and its derivative, the trigamma function \(\psi'\). The features are independent and an observation uses one bin per feature, so there are no covariance terms:

\[
E[L_i(\pi)] = \sum_{j} \big(\psi(a_{j, s_{ij}}) - \psi(A_j)\big),
\qquad
\mathrm{Var}[L_i(\pi)] = \sum_{j} \big(\psi'(a_{j, s_{ij}}) - \psi'(A_j)\big).
\]

The columns `mean` (plus \(c\)) and `sd` are these exact values. No draws are involved.

## Rare bins carry the uncertainty

The trigamma function behaves like \(1/a\) for large \(a\) and exceeds \(1/a^2\) for small \(a\), since \(\psi'(a) = 1/a^2 + \psi'(a + 1)\). The variance of \(\log \pi_{jk}\) is therefore large only when the bin has few training observations. One feature with 1,000 training observations, 10 bins and \(\alpha = 1/2\) (\(A_j = 1{,}005\)):

| training count \(n\) | \(\log E[\pi]\) (in `score`) | \(E[\log \pi]\) (in `mean`) | sd | 95% HDI |
|---:|---:|---:|---:|---|
| 300 | −1.21 | −1.21 | 0.05 | [−1.30, −1.11] |
| 30 | −3.50 | −3.51 | 0.18 | [−3.87, −3.17] |
| 1 | −6.51 | −6.88 | 0.97 | [−8.82, −5.19] |
| 0 | −7.61 | −8.88 | 2.22 | [−13.34, −5.54] |

By Jensen's inequality \(E[\log \pi] < \log E[\pi]\), so the posterior mean of an observation is always below its score. The gap is negligible for well-populated bins and grows for rare ones. Observations in rare bins are the candidate outliers, so the uncertainty is largest exactly where the outlier decision is made.

## Intervals

The posterior of \(\log \pi_{jk}\) has a long left tail when \(a_{jk}\) is small, so mean ± 2 sd is a poor interval. `score_posterior` reports the highest density interval: the shortest interval that holds `hdi_prob` (default 0.95) of \(R\) posterior draws of \(L_i(\pi) + c\).

The shortest interval is the highest density interval because the posterior of the score is unimodal. Each term \(\log \pi_{jk}\), with \(\pi_{jk} \sim \mathrm{Beta}(a, b)\), has a log-concave density whenever \(b = A_j - a_{jk} \ge 1\), which holds unless a feature is constant in the training data. The score is a sum of independent such terms, and sums of independent log-concave variables are log-concave, hence unimodal. For a unimodal density the set \(\{y : p(y) \ge c\}\) is a single interval, and it is the shortest one with the required mass. With \(R = 500\) the interval endpoints carry Monte Carlo error; raise `n_draws` for precise intervals on rare observations.

A Dirichlet draw is a vector of independent \(\mathrm{Gamma}(a_k, 1)\) variables divided by their sum. For \(a_k = 1/2\) and below, a Gamma draw can underflow to 0, so the package draws its logarithm as \(\log G' + \log(U)/a_k\) with \(G' \sim \mathrm{Gamma}(a_k + 1)\) and \(U \sim \mathrm{Uniform}(0, 1]\), which has the same distribution and stays finite.

## Training observations

`fit` scores a training observation without its own counts ([Training observations: leave one out](algorithm.md#training-observations-leave-one-out)). The posterior must do the same: for training observation \(i\) in bin \(k\) of feature \(j\), the posterior without it is \(\mathrm{Dirichlet}(a_j - e_k)\), one less in bin \(k\). Its mean and variance use \(a_{jk} - 1\) and \(A_j - 1\) in the formulas above, and the shift becomes

\[
c_{\text{loo}} = \sum_{j=1}^{D} \log \frac{A_j - 1}{A - D},
\]

so that `score` again equals the stored training score.

For the draws, every training observation has its own posterior. Drawing each of them separately would cost one Dirichlet draw per observation. Instead, one draw serves all of them, through the additivity of the Gamma distribution. For every bin with at least one training observation, build its Gamma variable from two independent parts,

\[
G_k = G_k^{-} + E_k,
\qquad G_k^{-} \sim \mathrm{Gamma}(a_k - 1),
\quad E_k \sim \mathrm{Gamma}(1).
\]

Then \(G_k \sim \mathrm{Gamma}(a_k)\), and from the same draw:

- \(\pi_k = G_k / \sum_l G_l\) is a draw from the full posterior \(\mathrm{Dirichlet}(a_j)\);
- \(\pi_k^{-} = G_k^{-} / (\sum_l G_l - E_k)\) is a draw of bin \(k\) from \(\mathrm{Dirichlet}(a_j - e_k)\), because the numerator is \(\mathrm{Gamma}(a_k - 1)\) and the rest of the denominator is an independent \(\mathrm{Gamma}(A_j - a_k)\).

Example: a feature with counts \((5, 1, 0)\) and \(\alpha = 1/2\) has \(a = (5.5, 1.5, 0.5)\). The training observation in the second bin is scored with \(G_2^{-} / (G_1 + G_2^{-} + G_3)\), whose distribution is \(\mathrm{Beta}(0.5, 6)\), the second bin of \(\mathrm{Dirichlet}(5.5, 0.5, 0.5)\). The observations in the first bin use \(G_1^{-} / (G_1^{-} + G_2 + G_3)\) from the same draw.

An observation only ever needs the probability of the one bin it occupies, so each training observation gets an exact draw from its own leave-one-out posterior, and all of them come from one set of Gamma variables. A new observation is scored with the full posterior \(\pi_k\) of the same draw, against the training counts only, as in `score_samples`.

## Probability of being an outlier

The threshold is the `contamination` quantile of the training scores, so it depends on \(\pi\) as well. In draw \(r\):

1. score every training observation with its leave-one-out probabilities, \(L_i(\pi^{(r)}) + c_{\text{loo}}\);
2. take their `contamination` quantile as the threshold \(\tau^{(r)}\);
3. compare the observation of interest, \(L(\pi^{(r)}) + c\) for a new observation, with \(\tau^{(r)}\).

The posterior probability of being an outlier is the share of draws in which the observation is at or below the threshold:

\[
P(\text{outlier} \mid Z) \approx \frac{1}{R} \sum_{r=1}^{R} \mathbf{1}\!\left[L(\pi^{(r)}) + c \le \tau^{(r)}\right].
\]

A value of 1 means the observation is flagged under every plausible set of bin probabilities. A value of 0.3 means the observation is among the lowest `contamination` share in about a third of the plausible sets of bin probabilities, whatever `predict` says.

The threshold has to be drawn as well. The fitted threshold is a quantile of the scores, the log posterior predictives; the draws are log likelihoods, which lie below the score on average (Jensen, above). Comparing the draws with the fitted threshold therefore flags observations in rare bins too often. A draw has to be compared with a threshold from the same kind of quantity: \(\tau^{(r)}\), computed from the same \(\pi^{(r)}\). On the Titanic training data with `contamination=0.01`, the mean of \(P(\text{outlier})\) over the training observations is:

| threshold | mean \(P(\text{outlier})\) |
|---|---:|
| fixed, from `fit` | 3.5% |
| drawn, \(\tau^{(r)}\) | 1.1% |

Only the drawn threshold reproduces the `contamination` share that `fit` is built to flag. On the larger toy data both give 1.0%, because there the scores and the threshold hardly move between draws.

## Reading the results

Titanic (458 training and 226 test observations, 8 features) and the toy data of the [toy example](examples/toy.md) (33,500 training and 16,500 test observations, 30 features), both with `contamination=0.01` and \(R = 500\):

| | Titanic | Toy |
|---|---:|---:|
| median / 99% quantile of `sd` (training) | 0.99 / 2.25 | 0.13 / 0.64 |
| median width of the 95% HDI (training) | 3.70 | 0.49 |
| training observations flagged by `predict` | 5 | 335 |
| of those with \(P(\text{outlier}) > 0.9\) | 0 | 328 |
| of those with \(P(\text{outlier}) \le 0.5\) | 4 | 2 |
| unflagged observations with \(P(\text{outlier}) > 0.5\) | 0 | 0 |

On the toy data the flagged observations are outliers under nearly every draw. On Titanic, with few observations and many rare categorical levels, four of the five flagged observations are flagged in less than half of the draws: the data do not pin down which of them is the most unusual. In both data sets the score lies inside the 95% HDI for every observation.

## What it does not cover

The posterior is conditional on choices made in `fit`:

- the knots and the number of bins \(\hat K_j\) are fixed at their MAP values;
- the prior parameter \(\alpha\) and `contamination` are fixed;
- the features are independent, as in the score itself.

Uncertainty from these choices is not in the intervals or probabilities.

## Cost

Both methods only read the fitted model. Each posterior draw needs \(M\) Gamma variables. Scoring needs one lookup per observation, feature and draw, done in chunks of observations so memory stays bounded. Timings on synthetic data with 10 numeric and 2 categorical features (1,000 and 5 levels), \(R = 500\), new data one fifth the size of the training data:

| training observations | `score_posterior`, new | `score_posterior`, training | `outlier_probability`, new | `outlier_probability`, training | peak memory |
|---:|---:|---:|---:|---:|---:|
| 100,000 | 1.2 s | 1.8 s | 1.2 s | 1.0 s | 0.2 GB |
| 1,000,000 | 9.7 s | 16 s | 13 s | 11 s | 0.5 GB |

`score_posterior_draws` takes about as long as the two methods together (1.5 s for 20,000 new observations at 100,000 training observations) and keeps all score draws in memory. `fit`, `score_samples`, `predict` and the explainer do not use any of this and run as before.

## Example

```python
from bhad.model import BHAD

model = BHAD(contamination=0.01, num_features=num_cols, cat_features=cat_cols, nbins=None)
model.fit(X_train)

posterior = model.score_posterior(X_new, n_draws=500, hdi_prob=0.95, random_state=0)
# columns: score (= score_samples), mean, sd, hdi_lower, hdi_upper
p_outlier = model.outlier_probability(X_new, n_draws=500, random_state=0)
```

The three Titanic test observations with the lowest scores:

| score | mean | sd | hdi_lower | hdi_upper | \(P(\text{outlier})\) |
|---:|---:|---:|---:|---:|---:|
| −35.67 | −37.32 | 2.43 | −43.07 | −33.93 | 0.35 |
| −35.63 | −35.94 | 0.82 | −37.55 | −34.42 | 0.00 |
| −35.63 | −35.94 | 0.82 | −37.55 | −34.42 | 0.00 |

Their scores are almost equal and none is flagged by `predict`, but the first falls into rarer bins: its interval is three times as wide and it is an outlier in 35% of the draws. The other two have well-populated bins and are below the threshold in only 2 of the 500 draws (\(P = 0.004\)).

## Draws and plots

The notebook [`src/notebooks/Uncertainty_Example.ipynb`](https://github.com/AVoss84/bayes-anomaly/blob/main/src/notebooks/Uncertainty_Example.ipynb) runs everything on this page on the Titanic data.

`score_posterior_draws` returns the draws behind both summaries, for plots or your own statistics:

```python
result = model.score_posterior_draws(X_new, n_draws=500, random_state=0)
result.summary          # score, mean, sd, hdi_lower, hdi_upper, p_outlier
result.score_draws      # one row per observation, one column per draw
result.threshold_draws  # the threshold in each draw
result.plot(observations=[49, 111])
```

All of it comes from one set of draws \(\pi^{(r)}\): `p_outlier` is `(result.score_draws.to_numpy() <= result.threshold_draws).mean(axis=1)`. With the same `random_state`, `summary` equals the output of `score_posterior` and `p_outlier` that of `outlier_probability`. The score draws take `len(X) * n_draws * 8` bytes, 800 MB for 200,000 observations and 500 draws, so for summaries of large data use the two other methods. `plot` needs matplotlib (`pip install 'bhad[plot]'`).

The plot for two of the Titanic test observations above:

![Score posteriors of two Titanic test observations and the threshold posterior](assets/score-posterior-titanic.png)

The grey histogram is the threshold posterior. Each observation has its score posterior, with its 95% HDI as a bar and its score as a tick below the axis.

The threshold draws lie below the fitted threshold (dashed): their mean is −38.15 with sd 0.76 and a 95% interval of [−39.97, −36.96], against −36.08. Two effects add up:

| quantity | value |
|---|---:|
| fitted threshold: 1% quantile of the scores | −36.08 |
| 1% quantile of the posterior means \(E[L_i(\pi)]\) | −36.82 |
| mean of the threshold draws \(\tau^{(r)}\) | −38.15 |

1. **Jensen**, about 0.7 of the 2.1 gap: every training observation's draws lie below its score on average (median gap 0.39), which moves the quantile from −36.08 to −36.82.
2. **Spread in the tail**, the remaining 1.3: in each draw the threshold is the quantile of 458 scores that each carry their own posterior noise. Observations with wide posteriors land in the left tail by chance, which stretches the tail and lowers its quantile. In 71% of the cases, the five lowest training observations of a draw are not among the five lowest by score; their median posterior sd is 2.24, against 0.99 over all training observations.

Both effects shrink as the bins fill: on the toy data with 33,500 training observations the threshold draws average −204.10 against a fitted −204.04.

The two histograms of observation 111 and the threshold overlap only in their tails: 4% of its score draws lie below −37.5, and 20% of the threshold draws lie above it. A draw flags the observation only when both happen at once, which here is 2 of 500 draws. Observation 49 has the same score but a long left tail that reaches far into the threshold posterior, so it is flagged in 35% of the draws.

[eq-13]: https://www.mdpi.com/2227-9091/10/7/132/htm#FD13-risks-10-00132
[eq-14]: https://www.mdpi.com/2227-9091/10/7/132/htm#FD14-risks-10-00132
