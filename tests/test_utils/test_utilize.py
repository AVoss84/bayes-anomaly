import subprocess
import sys

import pytest
import numpy as np
import pandas as pd
import bhad.utils as utils
from bhad.utils import (
    paste,
    jitter,
    freedman_diaconis,
    log_marglike_nbins,
    exp_normalize,
    geometric_prior,
    onehot_encoder,
    Discretize,
    timer,
    mvt2mixture,
    rbartsim,
)


def test_exp_normalize():
    """Test Exp-normalize trick"""
    x = np.random.normal(size=(1000, 1))
    assert (
        np.round(utils.exp_normalize(x).sum(), 5) == 1
    ), "Input vector does not sum to 1!"


def test_log_post_pmf_nof_bins():
    """Test log posterior prob. measure of number of bins"""
    disc = utils.Discretize(nbins=None, prior_max_M=100, verbose=False)
    x = np.random.normal(size=1000)
    lpost = disc.log_post_pmf_nof_bins(x)
    for p in lpost.values():
        assert np.isfinite(p), f"log post. {p} is nan!"


def test_paste_basic():
    assert paste(["a", "b"], ["c", "d"]) == ["a c", "b d"]


def test_paste_with_separator():
    assert paste(["a", "b"], ["c", "d"], sep="-") == ["a-c", "b-d"]


def test_paste_with_collapse():
    assert paste(["a", "b"], ["c", "d"], collapse=",") == "a c,b d"


def test_paste_with_separator_and_collapse():
    assert paste(["a", "b"], ["c", "d"], sep="-", collapse=",") == "a-c,b-d"


def test_paste_different_lengths():
    assert paste(["a", "b"], ["c"]) == ["a c"]


def test_paste_empty_lists():
    assert paste([], []) == []


def test_paste_single_list():
    assert paste(["a", "b"]) == ["a", "b"]


def test_paste_multiple_lists():
    assert paste(["a", "b"], ["c", "d"], ["e", "f"]) == ["a c e", "b d f"]


# ---------- Additional tests for coverage ----------


def test_jitter_shape() -> None:
    """Test that jitter returns the correct number of values."""
    result = jitter(M=100, seed=42)
    assert len(result) == 100
    assert all(np.isfinite(result))


def test_jitter_small_magnitude() -> None:
    """Jitter values should be very small (divided by noise_scale)."""
    result = jitter(M=50, noise_scale=10**5, seed=1)
    assert np.max(np.abs(result)) < 1e-4


def test_freedman_diaconis_nbins() -> None:
    """Test Freedman-Diaconis returns a positive integer number of bins."""
    np.random.seed(42)
    data = np.random.randn(500)
    nbins = freedman_diaconis(data)
    assert isinstance(nbins, int)
    assert nbins > 0


def test_freedman_diaconis_width() -> None:
    """Test Freedman-Diaconis returns a positive bin width."""
    np.random.seed(42)
    data = np.random.randn(500)
    width = freedman_diaconis(data, return_width=True)
    assert width > 0


def test_log_marglike_nbins_finite() -> None:
    """Log marginal likelihood should return finite values."""
    np.random.seed(42)
    y = np.random.randn(200)
    result = log_marglike_nbins(M=5, y=y)
    assert np.isfinite(result)


def test_geometric_prior_sums_roughly_to_one() -> None:
    """Geometric prior over grid should sum approximately to 1."""
    max_M = 100
    total = sum(geometric_prior(m, gamma=0.9, max_M=max_M) for m in range(1, max_M))
    assert 0.8 < total < 1.1  # approximate due to truncation


def test_geometric_prior_log() -> None:
    """Log geometric prior should be finite."""
    result = geometric_prior(M=5, gamma=0.7, max_M=100, log=True)
    assert np.isfinite(result)


def test_geometric_prior_invalid_gamma() -> None:
    """Gamma outside (0,1) should return 0."""
    result = geometric_prior(M=5, gamma=1.5, max_M=100, log=False)
    assert result == 0.0


def test_onehot_encoder_fit_transform() -> None:
    """Test one-hot encoder on categorical data."""
    df = pd.DataFrame(
        {
            "color": ["red", "blue", "green", "red"],
            "size": ["S", "M", "L", "S"],
        }
    )
    enc = onehot_encoder(prefix_sep="__", verbose=False)
    enc.fit(df)
    result = enc.transform(df)
    # 3 colors + 1 OTHERS + 3 sizes + 1 OTHERS = 8 columns
    assert result.shape == (4, 8)
    # Each row should sum to number of features (2)
    assert all(result.toarray().sum(axis=1) == 2)


def test_onehot_encoder_unseen_levels() -> None:
    """Unseen category levels should map to OTHERS bucket."""
    df_train = pd.DataFrame({"color": ["red", "blue", "green"]})
    df_test = pd.DataFrame({"color": ["red", "purple"]})

    enc = onehot_encoder(prefix_sep="__", verbose=False)
    enc.fit(df_train)
    result = enc.transform(df_test)
    # Each row should still sum to 1 (one feature)
    assert all(result.toarray().sum(axis=1) == 1)


def test_onehot_encoder_get_feature_names() -> None:
    """Feature names should be retrievable after fit."""
    df = pd.DataFrame({"cat": ["a", "b", "c"]})
    enc = onehot_encoder(prefix_sep="__", verbose=False)
    enc.fit(df)
    names = enc.get_feature_names_out()
    assert len(names) > 0


def test_onehot_encoder_exclude_columns() -> None:
    """Excluded columns are absent from the dummy names."""
    df = pd.DataFrame({"color": ["red", "blue", "red"], "drop_me": ["a", "b", "a"]})
    enc = onehot_encoder(exclude_columns=["drop_me"], prefix_sep="__", verbose=False)
    enc.fit(df)
    names = enc.get_feature_names_out()
    assert names.tolist() == ["red", "blue", "OTHERS"]
    assert "drop_me" not in enc.selected_col


def test_discretize_transform_new_data() -> None:
    """Transform should apply fitted bins to new data."""
    np.random.seed(42)
    train = pd.DataFrame({"x": np.random.randn(100)})
    test = pd.DataFrame({"x": np.random.randn(20)})

    disc = Discretize(columns=["x"], nbins=5, verbose=False)
    disc.fit(train)
    result = disc.transform(test)
    assert result.shape == test.shape
    # All values should be binned (interval or object dtype, not raw numeric)
    assert result["x"].dtype != np.float64


def test_discretize_map_estimate() -> None:
    """Discretize with nbins=None should estimate bins via MAP."""
    np.random.seed(42)
    data = pd.DataFrame({"x": np.random.randn(200)})
    disc = Discretize(columns=["x"], nbins=None, verbose=False)
    disc.fit(data)
    assert disc.nbins_ is not None
    assert disc.nbins_ > 0


def test_discretize_zero_variance() -> None:
    """Discretize should handle zero-variance features with jitter."""
    data = pd.DataFrame({"x": np.ones(100)})
    disc = Discretize(columns=["x"], nbins=5, verbose=False)
    disc.fit(data)
    result = disc.transform(data)
    assert result.shape == data.shape


def _mixture(k: int, seed: int, gaussian: bool) -> mvt2mixture:
    """Build a two-component mixture generator.

    Parameters
    ----------
    k :
        Number of features.
    seed :
        Seed passed to the generator.
    gaussian :
        Draw a Gaussian mixture when ``True``, otherwise a Student-t mixture.

    Returns
    -------
    mvt2mixture
        Generator ready for ``draw``.
    """
    return mvt2mixture(
        thetas={
            "mean1": np.full(k, -1.0),
            "mean2": np.full(k, 0.5),
            "Sigma1": np.eye(k) * 0.4,
            "Sigma2": np.eye(k) * 0.1,
            "nu1": 3.0 * k,
            "nu2": 3.0 * k,
        },
        seed=seed,
        gaussian=gaussian,
    )


def test_mvt2mixture_draw_shape_and_seed() -> None:
    """``draw`` returns a named frame and repeats when the seed is fixed."""
    k = 3
    first_y, first_x = _mixture(k, seed=7, gaussian=False).draw(
        n_samples=400, k=k, p=0.2
    )
    second_y, second_x = _mixture(k, seed=7, gaussian=False).draw(
        n_samples=400, k=k, p=0.2
    )
    assert first_x.shape == (400, k)
    assert list(first_x.columns) == ["var0", "var1", "var2"]
    assert abs(float(np.mean(first_y)) - 0.2) < 0.08
    assert np.array_equal(first_y, second_y)
    assert first_x.equals(second_x)

    gauss_y, gauss_x = _mixture(k, seed=7, gaussian=True).draw(n_samples=50, k=k, p=0.2)
    assert gauss_x.shape == (50, k)
    assert set(np.unique(gauss_y)).issubset({0, 1})


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
@pytest.mark.parametrize("method, n_axes_dims", [("show2D", 2), ("show3D", 3)])
def test_mixture_plots_draw_all_points(method: str, n_axes_dims: int) -> None:
    """``show2D`` / ``show3D`` put every draw plus the two means on one axes.

    Parameters
    ----------
    method : str
        Name of the plotting method.
    n_axes_dims : int
        2 for a flat axes, 3 for a 3D axes.
    """
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("Agg")
    mixture = _mixture(3, seed=7, gaussian=False)
    mixture.draw(n_samples=100, k=3, p=0.2)
    getattr(mixture, method)()
    (ax,) = plt.gcf().axes
    assert (ax.name == "3d") == (n_axes_dims == 3)
    assert sum(len(c.get_offsets()) for c in ax.collections) == 100 + 2
    plt.close("all")


def test_plotting_without_matplotlib_names_the_extra(monkeypatch) -> None:
    """Without matplotlib the plot raises an ImportError pointing to ``bhad[plot]``.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Hides ``matplotlib.pyplot`` from the import system.
    """
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    mixture = _mixture(2, seed=7, gaussian=False)
    mixture.draw(n_samples=20, k=2, p=0.2)
    with pytest.raises(ImportError, match=r"bhad\[plot\]"):
        mixture.show2D()


def test_importing_bhad_does_not_import_matplotlib() -> None:
    """``bhad`` works without matplotlib installed."""
    code = "import sys, bhad.model, bhad.explainer; print('matplotlib' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_rbartsim_returns_finite_draws() -> None:
    """Accept-reject sampling returns a finite one-dimensional sample."""
    draws = rbartsim(MCsim=200, seed=1, verbose=False)
    assert draws.ndim == 1
    assert len(draws) > 0
    assert np.isfinite(draws).all()


def test_timer_decorator() -> None:
    """Timer decorator should not alter function return value."""

    @timer
    def add(a: int, b: int) -> int:
        return a + b

    assert add(2, 3) == 5


# pytest -v tests


def test_onehot_encoder_transform_indices_match_sparse_matrix() -> None:
    """The column indices and the sparse matrix describe the same encoding."""
    df = pd.DataFrame({"a": ["x", "y", "x", "z"], "b": [1, 2, 2, 1]})
    enc = onehot_encoder(prefix_sep="__", verbose=False).fit(df)
    new = pd.DataFrame({"a": ["z", "unseen", "x"], "b": [2, 1, 7]})
    idx = enc.transform_indices(new)
    dense = enc.transform(new).toarray()
    assert idx.shape == (3, 2)
    assert (dense.sum(axis=1) == 2).all()
    for row, cols in enumerate(idx):
        assert np.flatnonzero(dense[row]).tolist() == cols.tolist()
    # unseen levels land in the OTHERS bucket of their own feature
    assert enc.columns_[idx[1, 0]] == "a__OTHERS"
    assert enc.columns_[idx[2, 1]] == "b__OTHERS"


def test_onehot_encoder_fit_indices_equal_transform_indices() -> None:
    """Encoding the training data again gives the indices stored by ``fit``."""
    df = pd.DataFrame({"a": list("xyxzxy"), "b": list("uvvuuv")})
    enc = onehot_encoder(prefix_sep="__", verbose=False).fit(df)
    np.testing.assert_array_equal(enc.column_indices_, enc.transform_indices(df))
    np.testing.assert_array_equal(enc.dummyX_.toarray(), enc.transform(df).toarray())


def test_onehot_encoder_transform_does_not_return_training_matrix_for_other_data() -> (
    None
):
    """New data with the same shape and index as the training data is encoded anew."""
    df = pd.DataFrame({"a": ["x", "y", "x"]})
    enc = onehot_encoder(prefix_sep="__", verbose=False).fit(df)
    other = pd.DataFrame({"a": ["y", "y", "y"]})
    cols = [enc.columns_[i] for i in enc.transform_indices(other)[:, 0]]
    assert cols == ["a__y"] * 3


def test_onehot_encoder_missing_values_raise() -> None:
    """Missing values cannot be encoded while fitting."""
    df = pd.DataFrame({"a": ["x", None, "y"]})
    enc = onehot_encoder(prefix_sep="__", verbose=False)
    with pytest.raises(ValueError, match="missing"):
        enc.fit(df)


def test_onehot_encoder_missing_value_in_new_data_goes_to_others() -> None:
    """A missing value in new data is treated like an unseen level."""
    enc = onehot_encoder(prefix_sep="__", verbose=False).fit(
        pd.DataFrame({"a": ["x", "y"]})
    )
    idx = enc.transform_indices(pd.DataFrame({"a": ["x", None, np.nan]}))
    assert [enc.columns_[i] for i in idx[:, 0]] == ["a__x", "a__OTHERS", "a__OTHERS"]
