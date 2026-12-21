import numpy as np

from bhad.utils import ECDF


def test_ecdf_is_the_share_of_values_at_or_below() -> None:
    """Below the minimum 0, at a value the share up to it (ties included), above the maximum 1."""
    cdf = ECDF([3.0, 1.0, 2.0, 2.0])
    result = cdf(np.array([0.0, 1.0, 1.5, 2.0, 3.0, 10.0]))
    np.testing.assert_allclose(result, [0.0, 0.25, 0.25, 0.75, 1.0, 1.0])


def test_ecdf_accepts_a_scalar() -> None:
    """A scalar argument gives a scalar result."""
    assert ECDF([1.0, 2.0])(1.5) == 0.5


def test_ecdf_counts_missing_training_values_but_never_reaches_them() -> None:
    """NaN in the training values counts in n, so the maximum maps to 2/3."""
    cdf = ECDF([1.0, np.nan, 2.0])
    np.testing.assert_allclose(cdf(np.array([1.0, 2.0, 5.0])), [1 / 3, 2 / 3, 2 / 3])
