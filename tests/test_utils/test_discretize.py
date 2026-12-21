import warnings

import pytest
import pandas as pd
import numpy as np
from bhad.utils import Discretize


@pytest.fixture
def sample_data():
    data = {
        "feature1": np.random.randn(100),
        "feature2": np.random.randn(100),
        "feature3": np.random.randn(100),
    }
    return pd.DataFrame(data)


def test_discretize_init():
    discretizer = Discretize(
        columns=["feature1", "feature2"],
        nbins=5,
        lower=0,
        k=2,
        round_intervals=3,
        eps=0.01,
        make_labels=True,
        verbose=False,
    )
    assert discretizer.columns == ["feature1", "feature2"]
    assert discretizer.nof_bins == 5
    assert discretizer.lower == 0
    assert discretizer.k == 2
    assert discretizer.round_intervals == 3
    assert discretizer.eps == 0.01
    assert discretizer.make_labels == True
    assert discretizer.verbose == False


def test_discretize_fit(sample_data):
    discretizer = Discretize(columns=["feature1", "feature2"], nbins=5, verbose=False)
    discretizer.fit(sample_data)
    assert discretizer.nbins == 5
    assert "feature1" in discretizer.save_binnings
    assert "feature2" in discretizer.save_binnings


def test_discretize_transform(sample_data):
    # Only use the columns we want to discretize
    test_data = sample_data[["feature1", "feature2"]]
    discretizer = Discretize(columns=["feature1", "feature2"], nbins=5, verbose=False)
    discretizer.fit(test_data)
    transformed_data = discretizer.transform(test_data)


def test_discretize_fit_transform(sample_data):
    # Only use the columns we want to discretize
    test_data = sample_data[["feature1", "feature2"]]
    discretizer = Discretize(columns=["feature1", "feature2"], nbins=5, verbose=False)
    transformed_data = discretizer.fit_transform(test_data)


def test_lower_zero_clips_negatives_and_resets_index_of_a_copy() -> None:
    """``lower=0`` clips negatives; the result has index 0..n-1, the input keeps its own."""
    data = pd.DataFrame(
        {"x": [-2.0, -1.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0]},
        index=range(5, 13),
    )
    disc = Discretize(columns=["x"], nbins=3, lower=0, verbose=False)
    disc.fit(data)
    assert disc.X_.index[0] == 0
    assert data.index.tolist() == list(range(5, 13))
    assert disc.save_binnings_["x"][0].left == 0
    fresh = pd.DataFrame({"x": [0.2, 1.5, 4.0]}, index=range(3, 6))
    transformed = disc.transform(fresh)
    assert transformed.index[0] == 0
    assert fresh.index.tolist() == [3, 4, 5]


def test_transform_bins_other_data_with_the_training_shape_and_index() -> None:
    """New values are binned even if the frame looks like the training frame."""
    train = pd.DataFrame({"x": np.linspace(0.0, 10.0, 20)})
    other = pd.DataFrame({"x": np.linspace(10.0, 0.0, 20)})  # same shape and index
    disc = Discretize(columns=["x"], nbins=4, verbose=False)
    binned_train = disc.fit_transform(train)
    binned_other = disc.transform(other)
    assert binned_other["x"].tolist() == binned_train["x"].tolist()[::-1]
    assert binned_other["x"].tolist() != binned_train["x"].tolist()


def test_fit_transform_returns_the_binned_training_data() -> None:
    """``fit_transform`` gives the same frame as ``fit`` stores in ``X_``."""
    data = pd.DataFrame({"x": np.random.default_rng(0).normal(size=50)})
    disc = Discretize(columns=["x"], nbins=5, verbose=False)
    result = disc.fit_transform(data)
    pd.testing.assert_frame_equal(result, disc.X_)
    assert result is not disc.X_


def test_make_labels_uses_integer_names() -> None:
    """``make_labels=True`` names bins ``\"1\"``, ``\"2\"``, and so on."""
    data = pd.DataFrame({"x": np.linspace(0.0, 10.0, 40)})
    disc = Discretize(columns=["x"], nbins=3, make_labels=True, verbose=False)
    transformed = disc.fit_transform(data)
    labels = set(transformed["x"].astype(str))
    assert labels <= {str(i) for i in range(1, 5)}
    assert "1" in labels


def test_unsupported_lower_resets_to_none() -> None:
    """A lower bound other than 0 warns and is cleared."""
    with pytest.warns(UserWarning, match="lower != 0"):
        disc = Discretize(columns=["x"], lower=1, verbose=True)
    assert disc.lower is None


def test_transform_of_the_training_data_returns_the_fitted_bins() -> None:
    """Data equal to the training data gets exactly the bins from ``fit``."""
    data = pd.DataFrame(
        {"x": np.random.default_rng(0).normal(size=40), "c": ["a", "b"] * 20}
    )
    disc = Discretize(columns=["x"], nbins=4, verbose=False)
    disc.fit(data)
    pd.testing.assert_frame_equal(disc.transform(data.copy()), disc.X_)


def test_string_columns_are_categorical_without_warnings() -> None:
    """Plain, ``string``, object and category columns all count as categorical.

    Plain string columns are ``object`` on pandas 2 and ``str`` on pandas 3;
    selecting them must not raise pandas' deprecation warning.
    """
    data = pd.DataFrame(
        {
            "x": np.random.default_rng(0).normal(size=20),
            "plain": ["a", "b"] * 10,
            "string": pd.array(["u", "v"] * 10, dtype="string"),
            "obj": pd.Series(["p", "q"] * 10, dtype=object),
            "cat": pd.Categorical(["k", "l"] * 10),
        }
    )
    disc = Discretize(columns=["x"], nbins=4, verbose=False)
    expected = ["plain", "string", "obj", "cat"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        disc.fit(data)
        assert disc.cat_columns == expected
        disc.transform(data.iloc[::-1])
        assert disc.cat_columns == expected
