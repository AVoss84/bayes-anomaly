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


def test_lower_zero_clips_negatives_and_resets_index() -> None:
    """``lower=0`` clips negatives and a non-zero index is reset to zero."""
    data = pd.DataFrame(
        {"x": [-2.0, -1.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0]},
        index=range(5, 13),
    )
    disc = Discretize(columns=["x"], nbins=3, lower=0, verbose=False)
    disc.fit(data)
    assert disc.X_.index[0] == 0
    assert disc.save_binnings_["x"][0].left == 0
    fresh = pd.DataFrame({"x": [0.2, 1.5, 4.0]}, index=range(3, 6))
    transformed = disc.transform(fresh)
    assert transformed.index[0] == 0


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
