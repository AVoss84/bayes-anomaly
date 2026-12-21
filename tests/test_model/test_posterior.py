import sys

import numpy as np
import pandas as pd
import pytest
from scipy.special import digamma, polygamma
from sklearn.exceptions import NotFittedError

from bhad.model import BHAD


@pytest.fixture
def small_frame() -> pd.DataFrame:
    """Two categorical features with known counts (four observations)."""
    return pd.DataFrame({"color": ["a", "a", "a", "b"], "size": ["S", "S", "M", "M"]})


@pytest.fixture
def mixed_frame() -> pd.DataFrame:
    """One numeric and one categorical feature with a rare level (300 observations)."""
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "amount": rng.standard_normal(300),
            "category": rng.choice(["A", "B", "C"], size=300, p=[0.6, 0.35, 0.05]),
        }
    )


def fitted(X: pd.DataFrame) -> BHAD:
    """Fit BHAD with 5% contamination.

    Parameters
    ----------
    X :
        Training frame.

    Returns
    -------
    BHAD
        The fitted model.
    """
    return BHAD(contamination=0.05, verbose=False).fit(X)


class TestFittedLayout:
    def test_one_dirichlet_per_feature(self, small_frame: pd.DataFrame) -> None:
        model = fitted(small_frame)
        # color: a, b, OTHERS; size: S, M, OTHERS
        np.testing.assert_array_equal(model.feature_start_columns_, [0, 3])
        np.testing.assert_allclose(
            model.dirichlet_concentration_, [3.5, 1.5, 0.5, 2.5, 2.5, 0.5]
        )

    def test_layout_covers_every_one_hot_column(
        self, mixed_frame: pd.DataFrame
    ) -> None:
        model = fitted(mixed_frame)
        assert model.dirichlet_concentration_.size == len(model.enc_.columns_)


class TestScorePosterior:
    def test_exact_moments_of_a_new_observation(
        self, small_frame: pd.DataFrame
    ) -> None:
        model = fitted(small_frame)
        new = pd.DataFrame({"color": ["b"], "size": ["M"]}, index=[10])
        out = model.score_posterior(new, random_state=0)
        # color "b": a = 1.5, size "M": a = 2.5, both features A = 5.5, all bins 11
        shift = 2 * np.log(5.5 / 11)
        mean = digamma(1.5) + digamma(2.5) - 2 * digamma(5.5) + shift
        var = polygamma(1, 1.5) + polygamma(1, 2.5) - 2 * polygamma(1, 5.5)
        assert out.loc[10, "mean"] == pytest.approx(mean)
        assert out.loc[10, "sd"] == pytest.approx(np.sqrt(var))

    def test_exact_moments_of_a_training_observation_leave_it_out(
        self, small_frame: pd.DataFrame
    ) -> None:
        model = fitted(small_frame)
        out = model.score_posterior(small_frame, random_state=0)
        # observation 3 ("b", "M") without itself: a = 0.5 and 1.5, A = 4.5, all bins 9
        shift = 2 * np.log(4.5 / 9)
        mean = digamma(0.5) + digamma(1.5) - 2 * digamma(4.5) + shift
        var = polygamma(1, 0.5) + polygamma(1, 1.5) - 2 * polygamma(1, 4.5)
        assert out.loc[3, "mean"] == pytest.approx(mean)
        assert out.loc[3, "sd"] == pytest.approx(np.sqrt(var))

    def test_score_equals_score_samples(self, mixed_frame: pd.DataFrame) -> None:
        model = fitted(mixed_frame)
        new = mixed_frame.iloc[:40].set_axis(range(100, 140))
        np.testing.assert_array_equal(
            model.score_posterior(new, random_state=0)["score"].to_numpy(),
            model.score_samples(new).to_numpy(),
        )
        np.testing.assert_array_equal(
            model.score_posterior(mixed_frame, random_state=0)["score"].to_numpy(),
            model.scores_.to_numpy(),
        )

    def test_columns_and_index(self, mixed_frame: pd.DataFrame) -> None:
        model = fitted(mixed_frame)
        new = mixed_frame.iloc[:20].set_axis(range(100, 120))
        out = model.score_posterior(new, random_state=0)
        assert list(out.columns) == ["score", "mean", "sd", "hdi_lower", "hdi_upper"]
        assert out.index.equals(new.index)

    @pytest.mark.parametrize("training", [True, False])
    def test_mean_below_score_and_score_inside_interval(
        self, mixed_frame: pd.DataFrame, training: bool
    ) -> None:
        model = fitted(mixed_frame)
        X = mixed_frame if training else mixed_frame.set_axis(range(1000, 1300))
        out = model.score_posterior(X, random_state=0)
        assert (out["mean"] < out["score"]).all()
        assert (out["hdi_lower"] <= out["score"]).all()
        assert (out["score"] <= out["hdi_upper"]).all()

    def test_unseen_level_is_most_uncertain(self, mixed_frame: pd.DataFrame) -> None:
        model = fitted(mixed_frame)
        new = mixed_frame.iloc[:3].set_axis([7, 8, 9])
        new.loc[7, "category"] = "never seen"
        out = model.score_posterior(new, random_state=0)
        assert out.loc[7, "sd"] > out.loc[[8, 9], "sd"].max()

    def test_same_seed_same_result(self, mixed_frame: pd.DataFrame) -> None:
        model = fitted(mixed_frame)
        a = model.score_posterior(mixed_frame, random_state=7)
        b = model.score_posterior(mixed_frame, random_state=7)
        pd.testing.assert_frame_equal(a, b)

    def test_does_not_change_model_state(self, mixed_frame: pd.DataFrame) -> None:
        model = fitted(mixed_frame)
        before = (model.active_columns, model.level_counts, model.scores)
        model.score_posterior(mixed_frame.set_axis(range(1000, 1300)), random_state=0)
        assert model.active_columns is before[0]
        assert model.level_counts is before[1]
        assert model.scores is before[2]

    def test_needs_fit(self, mixed_frame: pd.DataFrame) -> None:
        with pytest.raises(NotFittedError):
            BHAD(verbose=False).score_posterior(mixed_frame)


class TestOutlierProbability:
    def test_values_are_probabilities(self, mixed_frame: pd.DataFrame) -> None:
        model = fitted(mixed_frame)
        p = model.outlier_probability(mixed_frame, random_state=0)
        assert p.shape == (len(mixed_frame),)
        assert ((p >= 0) & (p <= 1)).all()

    def test_clear_cases(self, mixed_frame: pd.DataFrame) -> None:
        model = fitted(mixed_frame)
        new = pd.DataFrame({"amount": [0.0, 50.0], "category": ["A", "never seen"]})
        p = model.outlier_probability(new, random_state=0)
        assert p[0] == 0.0
        assert p[1] == 1.0

    def test_training_observations_flagged_at_contamination_rate(
        self, mixed_frame: pd.DataFrame
    ) -> None:
        """Each draw flags the contamination share (or more, with ties)."""
        model = fitted(mixed_frame)
        p = model.outlier_probability(mixed_frame, random_state=0)
        assert p.mean() >= model.contamination - 1e-12
        assert p.mean() < 2 * model.contamination

    def test_flagged_observations_are_more_likely_outliers(
        self, mixed_frame: pd.DataFrame
    ) -> None:
        model = fitted(mixed_frame)
        p = model.outlier_probability(mixed_frame, random_state=0)
        flagged = model.predict(mixed_frame) == -1
        assert p[flagged].mean() > 0.5 > p[~flagged].mean()

    def test_same_seed_same_result(self, mixed_frame: pd.DataFrame) -> None:
        model = fitted(mixed_frame)
        a = model.outlier_probability(mixed_frame, random_state=3)
        b = model.outlier_probability(mixed_frame, random_state=3)
        np.testing.assert_array_equal(a, b)

    def test_needs_fit(self, mixed_frame: pd.DataFrame) -> None:
        with pytest.raises(NotFittedError):
            BHAD(verbose=False).outlier_probability(mixed_frame)


class TestScorePosteriorDraws:
    @pytest.mark.parametrize("training", [True, False])
    def test_layout(self, mixed_frame: pd.DataFrame, training: bool) -> None:
        model = fitted(mixed_frame)
        X = mixed_frame if training else mixed_frame.iloc[:30].set_axis(range(100, 130))
        result = model.score_posterior_draws(X, n_draws=40, random_state=0)
        assert list(result.summary.columns) == [
            "score",
            "mean",
            "sd",
            "hdi_lower",
            "hdi_upper",
            "p_outlier",
        ]
        assert result.summary.index.equals(X.index)
        assert result.score_draws.index.equals(X.index)
        assert result.score_draws.shape == (len(X), 40)
        assert result.threshold_draws.shape == (40,)
        assert np.isfinite(result.threshold_draws).all()
        assert result.threshold == model.threshold_

    @pytest.mark.parametrize("training", [True, False])
    def test_agrees_with_the_summary_methods(
        self, mixed_frame: pd.DataFrame, training: bool
    ) -> None:
        """Same seed, same draws: the light methods report the same numbers."""
        model = fitted(mixed_frame)
        X = mixed_frame if training else mixed_frame.set_axis(range(1000, 1300))
        result = model.score_posterior_draws(X, n_draws=100, random_state=5)
        pd.testing.assert_frame_equal(
            result.summary.drop(columns="p_outlier"),
            model.score_posterior(X, n_draws=100, random_state=5),
        )
        np.testing.assert_array_equal(
            result.summary["p_outlier"].to_numpy(),
            model.outlier_probability(X, n_draws=100, random_state=5),
        )

    def test_probability_is_share_of_draws_below_threshold(
        self, mixed_frame: pd.DataFrame
    ) -> None:
        model = fitted(mixed_frame)
        result = model.score_posterior_draws(mixed_frame, n_draws=60, random_state=1)
        below = result.score_draws.to_numpy() <= result.threshold_draws
        np.testing.assert_array_equal(
            result.summary["p_outlier"].to_numpy(), below.mean(axis=1)
        )

    def test_interval_comes_from_the_draws(self, mixed_frame: pd.DataFrame) -> None:
        model = fitted(mixed_frame)
        result = model.score_posterior_draws(mixed_frame, n_draws=60, random_state=1)
        draws = result.score_draws.to_numpy()
        assert (result.summary["hdi_lower"].to_numpy() >= draws.min(axis=1)).all()
        assert (result.summary["hdi_upper"].to_numpy() <= draws.max(axis=1)).all()

    def test_does_not_change_model_state(self, mixed_frame: pd.DataFrame) -> None:
        model = fitted(mixed_frame)
        before = (model.active_columns, model.level_counts, model.scores)
        model.score_posterior_draws(mixed_frame.set_axis(range(1000, 1300)), n_draws=10)
        assert model.active_columns is before[0]
        assert model.level_counts is before[1]
        assert model.scores is before[2]

    def test_needs_fit(self, mixed_frame: pd.DataFrame) -> None:
        with pytest.raises(NotFittedError):
            BHAD(verbose=False).score_posterior_draws(mixed_frame)


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_plot_draws_threshold_and_each_observation(mixed_frame: pd.DataFrame) -> None:
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("Agg")
    model = fitted(mixed_frame)
    result = model.score_posterior_draws(mixed_frame, n_draws=50, random_state=0)
    ax = result.plot(observations=[0, 5])
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert any("threshold" in label for label in labels)
    assert sum(label.startswith("observation") for label in labels) == 2
    plt.close("all")


def test_plot_without_matplotlib_names_the_extra(
    mixed_frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without matplotlib the plot raises an ImportError pointing to ``bhad[plot]``.

    Parameters
    ----------
    mixed_frame : pandas.DataFrame
        Training data.
    monkeypatch : pytest.MonkeyPatch
        Hides ``matplotlib.pyplot`` from the import system.
    """
    model = fitted(mixed_frame)
    result = model.score_posterior_draws(mixed_frame, n_draws=10, random_state=0)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    with pytest.raises(ImportError, match=r"bhad\[plot\]"):
        result.plot(observations=[0])
