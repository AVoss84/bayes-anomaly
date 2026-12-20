"""The vectorized bin search must give the same numbers as the per-M loop."""

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import simpson

from bhad.utils import (
    Discretize,
    geometric_prior,
    log_marginal_prior_nbins,
    log_marglike_nbins,
    log_marglike_nbins_grid,
)

CANDIDATES = np.arange(1, 60)


def _samples() -> dict[str, np.ndarray]:
    """Return samples with ties, heavy tails, and a constant column.

    Returns
    -------
    dict[str, numpy.ndarray]
        Named one-dimensional samples.
    """
    rng = np.random.default_rng(3)
    return {
        "normal": rng.normal(size=500),
        "heavy_tail": rng.standard_cauchy(size=500).clip(-50, 50),
        "ties": rng.integers(0, 6, size=300).astype(float),
        "skewed": rng.exponential(size=400),
        "constant": np.full(50, 2.0),
    }


@pytest.mark.parametrize("name", list(_samples()))
def test_grid_matches_single_bin_count(name: str) -> None:
    """Every candidate bin count gets the same log marginal likelihood.

    Parameters
    ----------
    name :
        Key of the sample to test.
    """
    y = _samples()[name]
    expected = np.array([log_marglike_nbins(int(m), y) for m in CANDIDATES])
    got = log_marglike_nbins_grid(y, CANDIDATES)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-9)


def test_grid_does_not_modify_input() -> None:
    """The input sample keeps its order, so callers can reuse it."""
    y = np.array([3.0, 1.0, 2.0, 5.0, 4.0])
    before = y.copy()
    log_marglike_nbins_grid(y, np.arange(1, 4))
    np.testing.assert_array_equal(y, before)


def test_marginal_prior_matches_geometric_prior_loop() -> None:
    """The matrix form of the prior equals the per-gamma loop with Simpson's rule."""
    gamma_grid = np.linspace(1e-4, 1 - 1e-4, 30)
    max_M = 40
    ms = np.arange(1, max_M)
    expected = np.array(
        [
            np.log(
                1e-10
                + simpson(
                    np.array(
                        [
                            geometric_prior(M=int(m), gamma=g, max_M=max_M, log=False)
                            for g in gamma_grid
                        ]
                    ),
                    x=gamma_grid,
                )
            )
            for m in ms
        ]
    )
    got = log_marginal_prior_nbins(ms, gamma_grid, max_M)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", ["normal", "ties", "skewed"])
def test_log_post_pmf_nof_bins_is_unchanged(name: str) -> None:
    """The posterior over bin counts keeps its dict shape and its values.

    Parameters
    ----------
    name :
        Key of the sample to test.
    """
    y = _samples()[name]
    disc = Discretize(prior_max_M=45, verbose=False)
    got = disc.log_post_pmf_nof_bins(y)

    gamma_grid = disc.gamma_grid
    expected = {}
    for m in range(1, 45):
        prior = np.log(
            1e-10
            + simpson(
                np.array(
                    [
                        geometric_prior(M=m, gamma=g, max_M=45, log=False)
                        for g in gamma_grid
                    ]
                ),
                x=gamma_grid,
            )
        )
        expected[m] = prior + log_marglike_nbins(m, y)

    assert list(got) == list(expected)
    np.testing.assert_allclose(
        list(got.values()), list(expected.values()), rtol=0, atol=1e-9
    )
    assert max(got, key=got.get) == max(expected, key=expected.get)


def test_fit_picks_the_same_bins_as_before() -> None:
    """Fitting with nbins=None keeps the bin count chosen per feature."""
    rng = np.random.default_rng(11)
    X = pd.DataFrame({"a": rng.normal(size=800), "b": rng.exponential(size=800)})
    disc = Discretize(nbins=None, verbose=False).fit(X)

    chosen = {}
    for col in ["a", "b"]:
        scores = {
            m: np.log(
                1e-10
                + simpson(
                    np.array(
                        [
                            geometric_prior(
                                M=m, gamma=g, max_M=disc.prior_max_M, log=False
                            )
                            for g in disc.gamma_grid
                        ]
                    ),
                    x=disc.gamma_grid,
                )
            )
            + log_marglike_nbins(m, X[col].to_numpy())
            for m in range(1, disc.prior_max_M)
        }
        chosen[col] = max(scores, key=scores.get)

    for col, k in chosen.items():
        # bins = chosen K plus the +inf bin
        assert len(disc.save_binnings_[col]) == k + 1
