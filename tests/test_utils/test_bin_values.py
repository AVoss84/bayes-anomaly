"""Assigning values to bins must give the same labels as ``pd.cut``."""

import numpy as np
import pandas as pd
import pytest

from bhad.utils import Discretize, bin_values


def _bins(lower_inf: bool, k: int = 4) -> pd.IntervalIndex:
    """Build left-closed intervals the way ``Discretize.fit`` does.

    Parameters
    ----------
    lower_inf : bool
        Extend the first interval to minus infinity.
    k : int
        Number of finite intervals.

    Returns
    -------
    pandas.IntervalIndex
        Contiguous intervals ending in an open-ended last bin.
    """
    edges = np.linspace(0.0, 4.0, k + 1)
    pairs = [(edges[i], edges[i + 1]) for i in range(k)]
    pairs.append((edges[-1], float("inf")))
    if lower_inf:
        pairs[0] = (float("-inf"), pairs[0][1])
    return pd.IntervalIndex.from_tuples(pairs, closed="left")


def _values() -> np.ndarray:
    """Return values on, between, and beyond the interval edges.

    Returns
    -------
    numpy.ndarray
        Includes NaN, both infinities, and every edge exactly.
    """
    rng = np.random.default_rng(0)
    special = [np.nan, -np.inf, np.inf, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0001, 1e12]
    return np.concatenate([special, rng.uniform(-1, 6, size=200)])


@pytest.mark.parametrize("lower_inf", [True, False])
def test_matches_pd_cut(lower_inf: bool) -> None:
    """Every value gets the label ``pd.cut`` gives, and NaN where ``pd.cut`` has none.

    Parameters
    ----------
    lower_inf : bool
        Whether the first interval reaches minus infinity.
    """
    bins = _bins(lower_inf)
    values = _values()
    expected = pd.cut(values, bins=bins, duplicates="drop", include_lowest=True)
    expected = expected.astype(object)

    got = bin_values(values, bins)

    assert got.dtype == object
    assert got.shape == values.shape
    for g, e in zip(got, expected):
        if pd.isna(e):
            assert pd.isna(g)
        else:
            assert g == e


def test_labels_are_the_interval_objects() -> None:
    """Labels are the intervals themselves, so one-hot names stay the same."""
    bins = _bins(False)
    got = bin_values(np.array([0.5, 10.0]), bins)
    assert got[0] == pd.Interval(0.0, 1.0, closed="left")
    assert got[1] == pd.Interval(4.0, float("inf"), closed="left")
    assert str(got[0]) == "[0.0, 1.0)"


def test_custom_labels_replace_the_intervals() -> None:
    """Labels given by the caller are returned in place of the intervals."""
    bins = _bins(False)
    got = bin_values(np.array([1.5, 10.0, np.nan]), bins, labels=list("abcde"))
    assert got[0] == "b"
    assert got[1] == "e"
    assert pd.isna(got[2])


def test_transform_applies_integer_labels_like_fit() -> None:
    """With make_labels=True, new data is labelled with the same integer names as fit."""
    rng = np.random.default_rng(8)
    train = pd.DataFrame({"a": rng.normal(size=200)})
    disc = Discretize(nbins=4, make_labels=True, verbose=False)
    fitted = disc.fit_transform(train.copy())

    new = pd.DataFrame({"a": rng.normal(size=60)})
    transformed = disc.transform(new)

    allowed = set(fitted["a"].unique()) | {"1", "2", "3", "4", "5"}
    assert set(transformed["a"].dropna().unique()) <= allowed
    assert all(isinstance(v, str) for v in transformed["a"].dropna())


def test_discretize_output_is_unchanged() -> None:
    """Fit and transform of a frame with NaN and out-of-range values match ``pd.cut``."""
    rng = np.random.default_rng(5)
    train = pd.DataFrame({"a": rng.normal(size=300), "b": rng.exponential(size=300)})
    disc = Discretize(nbins=7, lower=0, verbose=False).fit(train.copy())

    test = pd.DataFrame(
        {
            "a": np.r_[rng.normal(size=48) * 5, np.nan, -np.inf],
            "b": np.r_[rng.exponential(size=48) * 5, np.inf, -3.0],
        }
    )
    got = disc.transform(test.copy())
    for col in ["a", "b"]:
        expected = pd.cut(
            test[col].to_numpy(),
            bins=disc.save_binnings_[col],
            duplicates="drop",
            include_lowest=True,
        ).astype(object)
        for g, e in zip(got[col], expected):
            if pd.isna(e):
                assert pd.isna(g)
            else:
                assert g == e
