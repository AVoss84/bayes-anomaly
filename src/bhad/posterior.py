"""Posterior of the log bin probabilities behind a BHAD score.

Every feature has a Dirichlet posterior over its bins. The bins of all
features are stored side by side, in the one-hot layout of ``BHAD``;
``feature_start_columns`` holds the index of the first bin of each feature.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.special import digamma, logsumexp, polygamma

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = [
    "ScorePosteriorDraws",
    "log_probability_mean_and_variance",
    "draw_log_bin_probabilities",
    "feature_concentration_totals",
    "highest_density_interval",
    "draw_log_gamma",
    "sum_log_probabilities_per_observation",
]


def feature_concentration_totals(
    concentration: np.ndarray, feature_start_columns: np.ndarray
) -> np.ndarray:
    """Sum of the Dirichlet parameters of the feature each bin belongs to.

    Parameters
    ----------
    concentration : numpy.ndarray of shape (n_bins,)
        Posterior Dirichlet parameters \\(a_k = \\alpha + n_k\\) of all bins.
    feature_start_columns : numpy.ndarray of shape (n_features,)
        Index of the first bin of each feature, starting with 0.

    Returns
    -------
    numpy.ndarray of shape (n_bins,)
        \\(A_j = \\sum_{k \\in j} a_k\\) of the feature \\(j\\) of each bin.
    """
    sizes = np.diff(np.r_[feature_start_columns, concentration.size])
    return np.repeat(np.add.reduceat(concentration, feature_start_columns), sizes)


def log_probability_mean_and_variance(
    concentration: np.ndarray, totals: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Posterior mean and variance of log bin probabilities.

    Under \\(\\pi_j \\sim \\mathrm{Dir}(a_j)\\) a single bin probability is
    \\(\\pi_{k} \\sim \\mathrm{Beta}(a_k, A_j - a_k)\\), so
    \\(E[\\log\\pi_k] = \\psi(a_k) - \\psi(A_j)\\) and
    \\(\\mathrm{Var}[\\log\\pi_k] = \\psi'(a_k) - \\psi'(A_j)\\), with the digamma
    function \\(\\psi\\). For the posterior without one observation in bin
    \\(k\\), pass \\(a_k - 1\\) and \\(A_j - 1\\).

    Parameters
    ----------
    concentration : numpy.ndarray
        Dirichlet parameters \\(a_k\\) of the bins of interest, all > 0.
    totals : numpy.ndarray
        \\(A_j\\) of the feature of each of those bins, same shape.

    Returns
    -------
    mean : numpy.ndarray
        \\(E[\\log\\pi_k]\\), same shape as ``concentration``.
    variance : numpy.ndarray
        \\(\\mathrm{Var}[\\log\\pi_k]\\), same shape as ``concentration``.
    """
    mean = digamma(concentration) - digamma(totals)
    variance = polygamma(1, concentration) - polygamma(1, totals)
    return mean, variance


def draw_log_gamma(shape: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Logarithm of independent Gamma(shape, 1) variables.

    Drawn as \\(\\log G' + \\log(U)/a\\) with \\(G' \\sim \\mathrm{Gamma}(a + 1)\\)
    and \\(U \\sim \\mathrm{Uniform}(0, 1]\\). This has the distribution of
    \\(\\log \\mathrm{Gamma}(a)\\) and does not underflow for small \\(a\\).

    Parameters
    ----------
    shape : numpy.ndarray
        Shape parameters, all > 0.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    numpy.ndarray
        One log Gamma variable per entry of ``shape``.
    """
    return (
        np.log(rng.gamma(shape + 1.0)) + np.log(1.0 - rng.random(shape.shape)) / shape
    )


def draw_log_bin_probabilities(
    concentration: np.ndarray,
    counts: np.ndarray,
    feature_start_columns: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """One posterior draw of all log bin probabilities, with and without one observation.

    A Dirichlet draw is a vector of independent Gamma variables divided by
    their sum. For a bin with at least one training observation the Gamma
    variable is built as \\(G_k = G_k^- + E_k\\) with
    \\(G_k^- \\sim \\mathrm{Gamma}(a_k - 1)\\) and \\(E_k \\sim \\mathrm{Gamma}(1)\\).
    Then \\(G_k / \\sum_l G_l\\) is a draw from \\(\\mathrm{Dir}(a)\\), and
    \\(G_k^- / (\\sum_l G_l - E_k)\\) is, from the same draw, the probability
    of bin \\(k\\) under \\(\\mathrm{Dir}(a - e_k)\\), the posterior without one
    observation in bin \\(k\\).

    Parameters
    ----------
    concentration : numpy.ndarray of shape (n_bins,)
        Posterior Dirichlet parameters \\(a_k = \\alpha + n_k\\) of all bins.
    counts : numpy.ndarray of shape (n_bins,)
        Training counts \\(n_k\\) of all bins.
    feature_start_columns : numpy.ndarray of shape (n_features,)
        Index of the first bin of each feature, starting with 0.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    full : numpy.ndarray of shape (n_bins,)
        \\(\\log\\pi_k\\) under the full posterior.
    leave_one_out : numpy.ndarray of shape (n_bins,)
        \\(\\log\\pi_k\\) under the posterior without one observation in bin
        \\(k\\); ``-inf`` for bins without training observations.
    """
    seen = counts > 0
    shape_minus = np.where(seen, concentration - 1.0, concentration)
    log_g_minus = draw_log_gamma(shape_minus, rng)
    log_e = np.where(seen, np.log(rng.exponential(size=concentration.size)), -np.inf)
    log_g = np.logaddexp(log_g_minus, log_e)

    bounds = np.r_[feature_start_columns, concentration.size]
    log_total = np.repeat(
        [logsumexp(log_g[lo:hi]) for lo, hi in zip(bounds[:-1], bounds[1:])],
        np.diff(bounds),
    )
    full = log_g - log_total
    with np.errstate(divide="ignore"):
        leave_one_out = np.where(
            seen,
            log_g_minus - (log_total + np.log1p(-np.exp(log_e - log_total))),
            -np.inf,
        )
    return full, leave_one_out


def sum_log_probabilities_per_observation(
    log_probs: np.ndarray, active: np.ndarray
) -> np.ndarray:
    """Sum of the log probabilities of the bins each observation falls into.

    Parameters
    ----------
    log_probs : numpy.ndarray of shape (n_bins,) or (n_bins, n_draws)
        Log bin probabilities, optionally one column per posterior draw.
    active : numpy.ndarray of shape (n_samples, n_features)
        Bin index of each observation in each feature.

    Returns
    -------
    numpy.ndarray of shape (n_samples,) or (n_samples, n_draws)
        \\(\\sum_j \\log\\pi_{j, s_j}\\) per observation (and draw).
    """
    by_feature = np.ascontiguousarray(active.T)
    total = log_probs[by_feature[0]].copy()
    for columns in by_feature[1:]:
        total += log_probs[columns]
    return total


def highest_density_interval(
    samples: np.ndarray, prob: float = 0.95, axis: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Shortest interval that holds ``prob`` of the draws, per quantity.

    Parameters
    ----------
    samples : numpy.ndarray of shape (n_draws, n) or (n, n_draws)
        Posterior draws of ``n`` quantities.
    prob : float, optional
        Probability mass inside the interval, strictly between 0 and 1.
    axis : int, optional
        Axis that holds the draws: 0 or 1.

    Returns
    -------
    lower : numpy.ndarray of shape (n,)
        Lower end of the interval per quantity.
    upper : numpy.ndarray of shape (n,)
        Upper end of the interval per quantity.

    Raises
    ------
    ValueError
        If ``prob`` is not strictly between 0 and 1.
    """
    if not 0.0 < prob < 1.0:
        raise ValueError(f"prob must be strictly between 0 and 1, got {prob}.")
    ordered = np.sort(np.ascontiguousarray(samples.T if axis == 0 else samples), axis=1)
    n_draws = ordered.shape[1]
    n_inside = int(np.ceil(prob * n_draws))
    widths = ordered[:, n_inside - 1 :] - ordered[:, : n_draws - n_inside + 1]
    start = np.argmin(widths, axis=1)
    rows = np.arange(ordered.shape[0])
    return ordered[rows, start], ordered[rows, start + n_inside - 1]


@dataclass(frozen=True, eq=False)
class ScorePosteriorDraws:
    """Posterior draws of observation scores and of the threshold, with summaries.

    Returned by ``BHAD.score_posterior_draws``. All values are on the scale of
    ``score_samples``, and all come from the same posterior draws, so
    ``summary["p_outlier"]`` equals
    ``(score_draws.to_numpy() <= threshold_draws).mean(axis=1)``.

    Attributes
    ----------
    summary : pandas.DataFrame
        One row per observation with ``score``, ``mean``, ``sd``,
        ``hdi_lower``, ``hdi_upper`` and ``p_outlier``.
    score_draws : pandas.DataFrame
        One row per observation, one column per posterior draw.
    threshold_draws : numpy.ndarray of shape (n_draws,)
        The threshold \\(\\tau^{(r)}\\) in each draw.
    threshold : float
        The threshold fitted by ``BHAD``.
    """

    summary: pd.DataFrame
    score_draws: pd.DataFrame
    threshold_draws: np.ndarray
    threshold: float

    def plot(
        self,
        observations: Sequence[Hashable],
        ax: Axes | None = None,
        bins: int = 50,
    ) -> Axes:
        """Plot the score posteriors of some observations against the threshold posterior.

        Draws the threshold posterior as a grey histogram with the fitted
        threshold as a dashed line, and for each observation the histogram
        of its score draws, with its score as a tick and its highest density
        interval as a bar below the axis.

        Parameters
        ----------
        observations : sequence of hashable
            Index labels of the observations to show.
        ax : matplotlib.axes.Axes or None, optional
            Axes to draw on; a new figure if None.
        bins : int, optional
            Number of histogram bins, shared by all histograms.

        Returns
        -------
        matplotlib.axes.Axes
            The axes with the plot.

        Raises
        ------
        ImportError
            If matplotlib is not installed.
        KeyError
            If a label is not in the index of ``score_draws``.
        """
        from bhad.utils import import_pyplot

        plt = import_pyplot()
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 4.5))
        shown = np.concatenate(
            [
                self.threshold_draws,
                self.score_draws.loc[list(observations)].to_numpy().ravel(),
            ]
        )
        bins = np.histogram_bin_edges(shown, bins=bins)
        ax.hist(
            self.threshold_draws,
            bins=bins,
            density=True,
            color="0.75",
            label="threshold posterior",
        )
        ax.axvline(self.threshold, color="0.2", ls="--", lw=1, label="fitted threshold")
        intervals = []
        for label in observations:
            row = self.summary.loc[label]
            *_, patches = ax.hist(
                self.score_draws.loc[label].to_numpy(),
                bins=bins,
                density=True,
                histtype="step",
                lw=1.5,
                label=f"observation {label}: P(outlier) = {row['p_outlier']:.2f}",
            )
            intervals.append((row, patches[0].get_edgecolor()))
        top = ax.get_ylim()[1]
        for i, (row, color) in enumerate(intervals, start=1):
            y = -0.04 * i * top
            ax.plot([row["hdi_lower"], row["hdi_upper"]], [y, y], color=color, lw=3)
            ax.plot(row["score"], y, marker="|", markersize=12, color="black")
        ax.set_ylim(-0.04 * (len(intervals) + 1) * top, top)
        ax.set_xlabel("score (scale of score_samples)")
        ax.set_ylabel("posterior density")
        ax.legend(fontsize="small")
        return ax
