import numpy as np
import pytest
from scipy.special import digamma, polygamma

from bhad.posterior import (
    log_probability_mean_and_variance,
    draw_log_bin_probabilities,
    feature_concentration_totals,
    highest_density_interval,
    draw_log_gamma,
    sum_log_probabilities_per_observation,
)

# feature 0: 3 bins (the last one empty), feature 1: 2 bins
CONC = np.array([3.5, 1.5, 0.5, 10.5, 2.5])
STARTS = np.array([0, 3])
COUNTS = CONC - 0.5
SEEN = COUNTS > 0


def test_feature_concentration_totals_repeat_each_feature_sum() -> None:
    np.testing.assert_allclose(
        feature_concentration_totals(CONC, STARTS), [5.5, 5.5, 5.5, 13.0, 13.0]
    )


def test_moments_are_digamma_and_trigamma_differences() -> None:
    totals = feature_concentration_totals(CONC, STARTS)
    mean, var = log_probability_mean_and_variance(CONC, totals)
    np.testing.assert_allclose(mean, digamma(CONC) - digamma(totals))
    np.testing.assert_allclose(var, polygamma(1, CONC) - polygamma(1, totals))


def test_draw_log_gamma_stay_finite_for_tiny_shapes() -> None:
    rng = np.random.default_rng(0)
    draws = draw_log_gamma(np.full(100_000, 1e-3), rng)
    assert np.isfinite(draws).all()


def test_draw_log_gamma_have_the_gamma_log_mean() -> None:
    rng = np.random.default_rng(1)
    shape = np.full(200_000, 0.5)
    np.testing.assert_allclose(
        draw_log_gamma(shape, rng).mean(), digamma(0.5), atol=0.02
    )


def test_full_draws_are_normalized_per_feature() -> None:
    full, _ = draw_log_bin_probabilities(CONC, COUNTS, STARTS, np.random.default_rng(2))
    np.testing.assert_allclose(np.exp(full[:3]).sum(), 1.0)
    np.testing.assert_allclose(np.exp(full[3:]).sum(), 1.0)


def test_leave_one_out_draws_are_undefined_for_empty_bins_only() -> None:
    _, loo = draw_log_bin_probabilities(CONC, COUNTS, STARTS, np.random.default_rng(3))
    assert np.isfinite(loo[SEEN]).all()
    assert np.isneginf(loo[~SEEN]).all()


def test_empty_bins_are_recognized_by_count_not_concentration() -> None:
    """With alpha >= 1 an empty bin has a >= 1 but still no observation to leave out."""
    counts = np.array([3.0, 0.0, 2.0])
    full, loo = draw_log_bin_probabilities(
        counts + 1.0, counts, np.array([0]), np.random.default_rng(8)
    )
    assert np.isfinite(full).all()
    assert np.isneginf(loo[1]) and np.isfinite(loo[[0, 2]]).all()


def draws(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pairs = [draw_log_bin_probabilities(CONC, COUNTS, STARTS, rng) for _ in range(n)]
    return np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])


def test_full_draws_follow_the_posterior() -> None:
    full, _ = draws(40_000, 4)
    mean, var = log_probability_mean_and_variance(
        CONC, feature_concentration_totals(CONC, STARTS)
    )
    np.testing.assert_allclose(full.mean(axis=0), mean, atol=0.03)
    np.testing.assert_allclose(full.var(axis=0), var, rtol=0.05)


def test_leave_one_out_draws_follow_the_posterior_without_one_count() -> None:
    _, loo = draws(40_000, 5)
    totals = feature_concentration_totals(CONC, STARTS)
    mean, var = log_probability_mean_and_variance(CONC[SEEN] - 1, totals[SEEN] - 1)
    np.testing.assert_allclose(loo[:, SEEN].mean(axis=0), mean, atol=0.03)
    np.testing.assert_allclose(loo[:, SEEN].var(axis=0), var, rtol=0.05)


def test_hdi_of_normal_is_symmetric() -> None:
    samples = np.random.default_rng(6).standard_normal((200_000, 2))
    lower, upper = highest_density_interval(samples, 0.95)
    np.testing.assert_allclose(lower, -1.96, atol=0.03)
    np.testing.assert_allclose(upper, 1.96, atol=0.03)


def test_hdi_of_skewed_sample_starts_at_the_mode() -> None:
    samples = np.random.default_rng(7).exponential(size=(200_000, 1))
    lower, upper = highest_density_interval(samples, 0.95)
    assert lower[0] < 0.01
    np.testing.assert_allclose(upper, -np.log(0.05), atol=0.05)


def test_hdi_draws_along_either_axis() -> None:
    samples = np.random.default_rng(9).gamma(2.0, size=(1_000, 3))
    by_column = highest_density_interval(samples, 0.9, axis=0)
    by_row = highest_density_interval(samples.T, 0.9, axis=1)
    np.testing.assert_array_equal(by_column, by_row)


def test_sum_log_probabilities_per_observation_matches_fancy_indexing() -> None:
    rng = np.random.default_rng(10)
    log_probs = rng.standard_normal((6, 4))
    active = np.array([[0, 3], [2, 5], [1, 4]])
    np.testing.assert_allclose(
        sum_log_probabilities_per_observation(log_probs, active),
        log_probs[active].sum(axis=1),
    )
    np.testing.assert_allclose(
        sum_log_probabilities_per_observation(log_probs[:, 0], active),
        log_probs[active, 0].sum(axis=1),
    )


@pytest.mark.parametrize("prob", [0.0, 1.0, 1.5])
def test_hdi_rejects_bad_probability(prob: float) -> None:
    with pytest.raises(ValueError, match="prob"):
        highest_density_interval(np.zeros((10, 1)), prob)
