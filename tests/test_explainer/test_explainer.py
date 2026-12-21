import re

import pytest
import numpy as np
import pandas as pd
from bhad.model import BHAD
from bhad.utils import Discretize
from bhad.explainer import Explainer


@pytest.fixture
def fitted_numeric_model() -> tuple:
    """Create a fitted BHAD model with numeric data and explicit feature lists."""
    np.random.seed(42)
    data = pd.DataFrame(
        {
            "amount": np.random.randn(200),
            "value": np.random.randn(200),
        }
    )
    # Fit discretizer separately (as Explainer expects)
    disc = Discretize(columns=["amount", "value"], nbins=5, verbose=False)
    data_disc = disc.fit_transform(data)

    model = BHAD(
        contamination=0.05,
        num_features=["amount", "value"],
        cat_features=[],
        discretize=False,
        verbose=False,
    )
    model.fit(data_disc)
    return model, disc, data


@pytest.fixture
def fitted_categorical_model() -> tuple:
    """Create a fitted BHAD model with categorical data and explicit feature lists."""
    np.random.seed(42)
    data = pd.DataFrame(
        {
            "color": np.random.choice(["red", "blue", "green"], size=200),
            "size": np.random.choice(["S", "M", "L"], size=200),
        }
    )
    disc = Discretize(columns=[], nbins=5, verbose=False)
    data_disc = disc.fit_transform(data)

    model = BHAD(
        contamination=0.05,
        num_features=[],
        cat_features=["color", "size"],
        discretize=False,
        verbose=False,
    )
    model.fit(data_disc)
    return model, disc, data


class TestExplainerInit:
    """Test Explainer initialization."""

    def test_init_with_fitted_objects(self, fitted_numeric_model: tuple) -> None:
        model, disc, _ = fitted_numeric_model
        explainer = Explainer(model, disc, verbose=False)
        assert explainer.avf is model
        assert explainer.disc is disc

    def test_init_requires_fitted_model(self) -> None:
        """Unfitted model should raise an error."""
        model = BHAD(verbose=False)
        disc = Discretize(verbose=False)
        with pytest.raises(Exception):
            Explainer(model, disc, verbose=False)

    def test_repr(self, fitted_numeric_model: tuple) -> None:
        model, disc, _ = fitted_numeric_model
        explainer = Explainer(model, disc, verbose=False)
        repr_str = repr(explainer)
        assert "Explainer" in repr_str


class TestExplainerFit:
    """Test Explainer fit method."""

    def test_fit_numeric(self, fitted_numeric_model: tuple) -> None:
        model, disc, _ = fitted_numeric_model
        explainer = Explainer(model, disc, verbose=False)
        result = explainer.fit()
        assert result is explainer
        assert hasattr(explainer, "feature_distr_")
        assert hasattr(explainer, "modes_")
        assert hasattr(explainer, "cdfs_")

    def test_fit_categorical(self, fitted_categorical_model: tuple) -> None:
        model, disc, _ = fitted_categorical_model
        explainer = Explainer(model, disc, verbose=False)
        result = explainer.fit()
        assert result is explainer
        assert hasattr(explainer, "modes_")


class TestExplainerGetExplanation:
    """Test Explainer get_explanation method."""

    def test_get_explanation_numeric(self, fitted_numeric_model: tuple) -> None:
        model, disc, _ = fitted_numeric_model
        # Need to call predict/score to populate f_mat
        explainer = Explainer(model, disc, verbose=False)
        explainer.fit()
        result = explainer.get_explanation(nof_feat_expl=2, append=True)
        assert "explanation" in result.columns
        assert len(result) == 200

    def test_get_explanation_append_false(self, fitted_numeric_model: tuple) -> None:
        model, disc, _ = fitted_numeric_model
        explainer = Explainer(model, disc, verbose=False)
        explainer.fit()
        result = explainer.get_explanation(nof_feat_expl=2, append=False)
        assert isinstance(result, pd.Series)
        assert result.name == "explanation"

    def test_global_feature_importance(self, fitted_numeric_model: tuple) -> None:
        model, disc, _ = fitted_numeric_model
        explainer = Explainer(model, disc, verbose=False)
        explainer.fit()
        explainer.get_explanation(nof_feat_expl=2)
        assert hasattr(explainer, "global_feat_imp")
        assert len(explainer.global_feat_imp) > 0
        # Importances should be in [0, 1]
        assert explainer.global_feat_imp.values.max() <= 1.0
        assert explainer.global_feat_imp.values.min() >= 0.0

    def test_categorical_explanation_names_the_level(
        self, fitted_categorical_model: tuple
    ) -> None:
        """A categorical explanation names the feature and its probability.

        Parameters
        ----------
        fitted_categorical_model :
            Fitted BHAD model, discretizer, and the categorical frame.
        """
        model, disc, _ = fitted_categorical_model
        explainer = Explainer(model, disc, verbose=False)
        explainer.fit()
        result = explainer.get_explanation(
            nof_feat_expl=2, thresholds=[1.0, 1.0], append=True
        )
        text = "\n".join(result["explanation"].dropna().astype(str))
        assert "Perc.:" in text
        assert "color" in text or "size" in text

    def test_unseen_category_uses_others_bucket(
        self, fitted_categorical_model: tuple
    ) -> None:
        """A level absent from training is explained via the OTHERS mass.

        Parameters
        ----------
        fitted_categorical_model :
            Fitted BHAD model, discretizer, and the categorical frame.
        """
        model, disc, _ = fitted_categorical_model
        disc.df_orig.loc[0, "color"] = "purple"
        explainer = Explainer(model, disc, verbose=False)
        explainer.fit()
        result = explainer.get_explanation(
            nof_feat_expl=2, thresholds=[1.0, 1.0], append=False
        )
        assert "purple" in str(result.loc[0])
        assert "Perc.:" in str(result.loc[0])

    def test_nof_feat_expl_caps_the_text(self) -> None:
        """``nof_feat_expl`` keeps only that many features in one explanation."""
        values = np.tile(np.arange(20), 5)
        data = pd.DataFrame({"a": values, "b": values, "c": values})
        disc = Discretize(columns=["a", "b", "c"], nbins=5, verbose=False)
        disc.fit_transform(data)
        model = BHAD(
            contamination=0.05,
            num_features=["a", "b", "c"],
            cat_features=[],
            discretize=False,
            verbose=False,
        )
        model.fit(disc.X_)
        explainer = Explainer(model, disc, verbose=False)
        explainer.fit()
        full = explainer.get_explanation(nof_feat_expl=3, append=False)
        capped = explainer.get_explanation(nof_feat_expl=1, append=False)
        assert str(full.loc[0]).count("\n") == 2
        assert "\n" not in str(capped.loc[0])

    def test_custom_thresholds_are_stored(
        self, fitted_categorical_model: tuple
    ) -> None:
        """A caller-supplied threshold list replaces the default 0.2 cutoff.

        Parameters
        ----------
        fitted_categorical_model :
            Fitted BHAD model, discretizer, and the categorical frame.
        """
        model, disc, _ = fitted_categorical_model
        explainer = Explainer(model, disc, verbose=True)
        explainer.fit()
        explainer.get_explanation(thresholds=[0.5, 0.4])
        assert explainer.expl_thresholds == [0.5, 0.4]

    def test_unknown_column_raises(self) -> None:
        """A column outside both feature lists is rejected while fitting."""
        data = pd.DataFrame(
            {
                "amount": np.random.default_rng(0).normal(size=40),
                "extra": np.random.default_rng(1).normal(size=40),
            }
        )
        disc = Discretize(columns=["amount", "extra"], nbins=4, verbose=False)
        disc.fit_transform(data)
        model = BHAD(
            num_features=["amount"],
            cat_features=[],
            discretize=False,
            verbose=False,
        )
        model.fit(disc.X_)
        explainer = Explainer(model, disc, verbose=False)
        with pytest.raises(ValueError, match="extra"):
            explainer.fit()

    def test_get_explanation_before_fit_raises(
        self, fitted_numeric_model: tuple
    ) -> None:
        """``get_explanation`` requires ``Explainer.fit`` first.

        Parameters
        ----------
        fitted_numeric_model :
            Fitted BHAD model, discretizer, and the numeric frame.
        """
        model, disc, _ = fitted_numeric_model
        explainer = Explainer(model, disc, verbose=False)
        with pytest.raises(AssertionError, match="Fit explainer first"):
            explainer.get_explanation()


@pytest.fixture
def fitted_mixed_model() -> tuple:
    """Fit BHAD on numeric and categorical columns together.

    Returns
    -------
    tuple
        The fitted model, its discretizer, and the training frame.
    """
    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        {
            "amount": rng.standard_t(3, size=300),
            "value": rng.standard_t(3, size=300),
            "color": rng.choice(
                ["red", "blue", "green"], size=300, p=[0.8, 0.15, 0.05]
            ),
        }
    )
    model = BHAD(
        num_features=["amount", "value"],
        cat_features=["color"],
        verbose=False,
    ).fit(data)
    return model, model._discretizer, data


class TestExplanationText:
    """Shape of the explanation text and of the returned frame."""

    def test_mixed_lines_have_the_documented_format(
        self, fitted_mixed_model: tuple
    ) -> None:
        """Numeric lines show the cumulative percentage, categorical the share.

        Parameters
        ----------
        fitted_mixed_model :
            Fitted BHAD model, discretizer, and the mixed frame.
        """
        model, disc, _ = fitted_mixed_model
        explainer = Explainer(model, disc, verbose=False).fit()
        result = explainer.get_explanation(
            nof_feat_expl=3, thresholds=[0.5, 0.5, 0.5], append=False
        )
        lines = "\n".join(result.dropna()).split("\n")
        numeric = r"(amount|value) \(Cumul\.perc\.: [01](\.\d+)?\): -?\d+(\.\d+)?"
        categorical = r"color \(Perc\.: 0\.\d+\): (red|blue|green)"
        assert len(lines) > 0
        for line in lines:
            assert re.fullmatch(f"{numeric}|{categorical}", line), line

    def test_nof_feat_expl_limits_lines_per_observation(
        self, fitted_mixed_model: tuple
    ) -> None:
        """No observation gets more lines than ``nof_feat_expl``.

        Parameters
        ----------
        fitted_mixed_model :
            Fitted BHAD model, discretizer, and the mixed frame.
        """
        model, disc, _ = fitted_mixed_model
        explainer = Explainer(model, disc, verbose=False).fit()
        result = explainer.get_explanation(
            nof_feat_expl=2, thresholds=[0.9, 0.9, 1.0], append=False
        )
        assert result.dropna().str.count("\n").max() == 1

    def test_observation_without_flagged_feature_has_no_explanation(
        self, fitted_numeric_model: tuple
    ) -> None:
        """With a zero threshold no numeric value is a tail value, so no text.

        Parameters
        ----------
        fitted_numeric_model :
            Fitted BHAD model, discretizer, and the numeric frame.
        """
        model, disc, _ = fitted_numeric_model
        explainer = Explainer(model, disc, verbose=False).fit()
        result = explainer.get_explanation(thresholds=[0.0, 0.0], append=False)
        assert result.isna().all()

    def test_missing_explanations_are_none_in_an_object_column(
        self, fitted_mixed_model: tuple
    ) -> None:
        """Observations without text hold ``None``, not NaN, on pandas 2 and 3 alike.

        Parameters
        ----------
        fitted_mixed_model :
            Fitted BHAD model, discretizer, and the mixed frame.
        """
        model, disc, _ = fitted_mixed_model
        explainer = Explainer(model, disc, verbose=False).fit()
        result = explainer.get_explanation(append=True)["explanation"]
        assert result.dtype == object
        assert result.notna().any() and result.isna().any()
        assert all(isinstance(v, str) or v is None for v in result)

    def test_non_default_index_keeps_one_explanation_per_observation(
        self, fitted_mixed_model: tuple
    ) -> None:
        """The explanation is aligned by position, not by index label.

        Parameters
        ----------
        fitted_mixed_model :
            Fitted BHAD model, discretizer, and the mixed frame.
        """
        model, disc, data = fitted_mixed_model
        disc.df_orig.index = np.arange(len(data)) + 100
        explainer = Explainer(model, disc, verbose=False).fit()
        result = explainer.get_explanation(append=True)
        assert len(result) == len(data)
        assert result.index.tolist() == (np.arange(len(data)) + 100).tolist()
        assert result["explanation"].notna().any()
