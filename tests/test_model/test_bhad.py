import pytest
import numpy as np
import pandas as pd
from bhad.model import BHAD


@pytest.fixture
def numeric_data() -> pd.DataFrame:
    """Create a simple numeric dataset for testing."""
    np.random.seed(42)
    return pd.DataFrame(
        {
            "f1": np.random.randn(200),
            "f2": np.random.randn(200),
            "f3": np.random.randn(200),
        }
    )


@pytest.fixture
def categorical_data() -> pd.DataFrame:
    """Create a categorical dataset for testing."""
    np.random.seed(42)
    return pd.DataFrame(
        {
            "color": np.random.choice(["red", "blue", "green"], size=200),
            "size": np.random.choice(["S", "M", "L", "XL"], size=200),
        }
    )


@pytest.fixture
def mixed_data() -> pd.DataFrame:
    """Create a mixed numeric + categorical dataset for testing."""
    np.random.seed(42)
    return pd.DataFrame(
        {
            "amount": np.random.randn(200),
            "category": np.random.choice(["A", "B", "C"], size=200),
        }
    )


class TestBHADInit:
    """Test BHAD initialization."""

    def test_default_parameters(self) -> None:
        model = BHAD(verbose=False)
        assert model.contamination == 0.01
        assert model.alpha == 0.5
        assert model.verbose is False
        assert model.discretize is True

    def test_custom_parameters(self) -> None:
        model = BHAD(
            contamination=0.05,
            alpha=1.0,
            nbins=10,
            verbose=False,
        )
        assert model.contamination == 0.05
        assert model.alpha == 1.0
        assert model.nbins == 10

    def test_repr(self) -> None:
        model = BHAD(verbose=False)
        repr_str = repr(model)
        assert "BHAD" in repr_str
        assert "contamination" in repr_str


class TestBHADFit:
    """Test BHAD fit method."""

    def test_fit_numeric(self, numeric_data: pd.DataFrame) -> None:
        model = BHAD(contamination=0.05, nbins=5, verbose=False)
        result = model.fit(numeric_data)
        assert result is model  # fit returns self
        assert hasattr(model, "threshold_")
        assert hasattr(model, "scores_")
        assert hasattr(model, "X_")

    def test_fit_categorical(self, categorical_data: pd.DataFrame) -> None:
        model = BHAD(contamination=0.05, discretize=False, verbose=False)
        result = model.fit(categorical_data)
        assert result is model
        assert hasattr(model, "threshold_")

    def test_fit_with_auto_bins(self, numeric_data: pd.DataFrame) -> None:
        """Test fit with MAP bin estimation (nbins=None)."""
        model = BHAD(contamination=0.05, nbins=None, verbose=False)
        model.fit(numeric_data)
        assert hasattr(model, "threshold_")
        assert model._discretizer is not None


class TestBHADPredict:
    """Test BHAD predict and scoring methods."""

    def test_predict_returns_labels(self, numeric_data: pd.DataFrame) -> None:
        model = BHAD(contamination=0.05, nbins=5, verbose=False)
        model.fit(numeric_data)
        labels = model.predict(numeric_data)
        assert len(labels) == len(numeric_data)
        assert set(np.unique(labels)).issubset({-1, 1})

    def test_fit_predict(self, numeric_data: pd.DataFrame) -> None:
        model = BHAD(contamination=0.05, nbins=5, verbose=False)
        labels = model.fit_predict(numeric_data)
        assert len(labels) == len(numeric_data)
        assert set(np.unique(labels)).issubset({-1, 1})

    def test_decision_function(self, numeric_data: pd.DataFrame) -> None:
        model = BHAD(contamination=0.05, nbins=5, verbose=False)
        model.fit(numeric_data)
        scores = model.decision_function(numeric_data)
        assert len(scores) == len(numeric_data)
        # Scores should be centered around threshold: negative = outlier
        assert np.any(scores > 0)  # at least some inliers

    def test_score_samples(self, numeric_data: pd.DataFrame) -> None:
        model = BHAD(contamination=0.05, nbins=5, verbose=False)
        model.fit(numeric_data)
        scores = model.score_samples(numeric_data)
        assert len(scores) == len(numeric_data)

    def test_predict_on_new_data(self, numeric_data: pd.DataFrame) -> None:
        """Test prediction on unseen data (not training data)."""
        np.random.seed(99)
        new_data = pd.DataFrame(
            {
                "f1": np.random.randn(50),
                "f2": np.random.randn(50),
                "f3": np.random.randn(50),
            }
        )
        model = BHAD(contamination=0.05, nbins=5, verbose=False)
        model.fit(numeric_data)
        labels = model.predict(new_data)
        assert len(labels) == 50
        assert set(np.unique(labels)).issubset({-1, 1})

    def test_score_samples_new_data(self, numeric_data: pd.DataFrame) -> None:
        """Test score_samples on unseen data."""
        np.random.seed(99)
        new_data = pd.DataFrame(
            {
                "f1": np.random.randn(50),
                "f2": np.random.randn(50),
                "f3": np.random.randn(50),
            }
        )
        model = BHAD(contamination=0.05, nbins=5, verbose=False)
        model.fit(numeric_data)
        scores = model.score_samples(new_data)
        assert len(scores) == 50

    def test_score_samples_different_index_is_not_cached(
        self, numeric_data: pd.DataFrame
    ) -> None:
        """A matching shape with a new index is scored again.

        Parameters
        ----------
        numeric_data :
            Training frame with a ``RangeIndex``.
        """
        model = BHAD(contamination=0.05, nbins=5, verbose=False)
        model.fit(numeric_data)
        cached = model.score_samples(numeric_data)
        shifted = numeric_data.copy()
        shifted.index = shifted.index + 1000
        shifted = shifted + 50
        scores = model.score_samples(shifted)
        assert not np.allclose(scores.to_numpy(), cached.to_numpy())

    def test_score_without_fitted_discretizer_raises(
        self, categorical_data: pd.DataFrame
    ) -> None:
        """New numeric observations require a discretizer created during ``fit``.

        Parameters
        ----------
        categorical_data :
            Frame with no numeric columns, so fit stores no discretizer.
        """
        model = BHAD(nbins=4, verbose=False)
        model.fit(categorical_data)
        new_data = categorical_data.iloc[:1].copy()
        new_data["amount"] = [1.0]
        with pytest.raises(ValueError, match="Discretizer not fitted"):
            model.score_samples(new_data)


class TestBHADContamination:
    """Test that contamination parameter affects predictions."""

    def test_higher_contamination_more_outliers(
        self, numeric_data: pd.DataFrame
    ) -> None:
        model_low = BHAD(contamination=0.01, nbins=5, verbose=False)
        model_high = BHAD(contamination=0.10, nbins=5, verbose=False)

        model_low.fit(numeric_data)
        model_high.fit(numeric_data)

        outliers_low = np.sum(model_low.predict(numeric_data) == -1)
        outliers_high = np.sum(model_high.predict(numeric_data) == -1)

        assert outliers_high >= outliers_low


class TestBHADAppendScore:
    """Test append_score functionality."""

    def test_append_score(self, numeric_data: pd.DataFrame) -> None:
        model = BHAD(contamination=0.05, nbins=5, append_score=True, verbose=False)
        model.fit(numeric_data)
        assert "outlier_score" in model.scores_.columns

    def test_predict_and_decision_function_on_training_data(
        self, numeric_data: pd.DataFrame
    ) -> None:
        """With ``append_score=True`` the training data can still be scored.

        Parameters
        ----------
        numeric_data :
            Numeric training frame.
        """
        model = BHAD(contamination=0.05, nbins=5, append_score=True, verbose=False)
        model.fit(numeric_data)
        scores = model.scores_["outlier_score"].to_numpy()
        np.testing.assert_allclose(
            model.decision_function(numeric_data), scores - model.threshold_
        )
        expected = np.where(scores - model.threshold_ <= 0, -1, 1)
        np.testing.assert_array_equal(model.predict(numeric_data), expected)


class TestBHADExcludeCol:
    """Test column exclusion."""

    def test_exclude_columns(self, numeric_data: pd.DataFrame) -> None:
        model = BHAD(contamination=0.05, nbins=5, exclude_col=["f3"], verbose=False)
        model.fit(numeric_data)
        assert "f3" not in model.df_.columns

    def test_new_data_is_scored_without_the_excluded_column(
        self, numeric_data: pd.DataFrame
    ) -> None:
        """Scores equal those of a model that never saw the excluded column.

        Parameters
        ----------
        numeric_data :
            Numeric training frame.
        """
        rng = np.random.default_rng(1)
        new = pd.DataFrame(rng.normal(size=(50, 3)), columns=["f1", "f2", "f3"])
        model = BHAD(nbins=5, exclude_col=["f3"], verbose=False).fit(numeric_data)
        reference = BHAD(nbins=5, verbose=False).fit(numeric_data[["f1", "f2"]])
        np.testing.assert_allclose(
            model.score_samples(new), reference.score_samples(new[["f1", "f2"]])
        )
        np.testing.assert_array_equal(
            model.predict(new), reference.predict(new[["f1", "f2"]])
        )


class TestBHADLevelStatistics:
    """The fitted model keeps one active one-hot column per feature, not dense matrices."""

    @pytest.fixture
    def tiny(self) -> pd.DataFrame:
        """Three observations whose scores can be worked out by hand."""
        return pd.DataFrame({"a": ["x", "x", "y"], "b": ["u", "v", "v"]})

    def test_scores_match_hand_computed_log_probabilities(
        self, tiny: pd.DataFrame
    ) -> None:
        """Training score = sum of leave-one-out log((alpha + count - 1) / (total - d)).

        Parameters
        ----------
        tiny :
            Categorical frame of three observations with known level counts.
        """
        model = BHAD(cat_features=["a", "b"], verbose=False).fit(tiny)
        # 6 one-hot columns (2 levels + 'OTHERS' per feature): total = 0.5 * 6 + 6;
        # leaving the observation out removes one count per feature (d = 2)
        p = lambda count: np.log((0.5 + count - 1) / (9 - 2))
        expected = [p(2) + p(1), p(2) + p(2), p(1) + p(2)]
        np.testing.assert_allclose(model.scores_.to_numpy(), expected)

    def test_training_score_equals_score_from_model_without_that_observation(self) -> None:
        """Each training observation is scored as new data by a model fitted on the others."""
        data = pd.DataFrame(
            {"a": ["x", "x", "y", "y", "y"], "b": ["u", "v", "u", "v", "v"]}
        )
        model = BHAD(cat_features=["a", "b"], verbose=False).fit(data)
        for i in range(len(data)):
            rest = BHAD(cat_features=["a", "b"], verbose=False).fit(data.drop(index=i))
            assert model.scores_.iloc[i] == pytest.approx(
                rest.score_samples(data.iloc[[i]]).iloc[0]
            )

    def test_fit_stores_indices_and_counts_only(self, tiny: pd.DataFrame) -> None:
        """Training state is (n, n_features) arrays, no (n, n_one_hot) matrix.

        Parameters
        ----------
        tiny :
            Categorical frame of three observations with known level counts.
        """
        model = BHAD(cat_features=["a", "b"], verbose=False).fit(tiny)
        assert model.active_columns_.shape == (3, 2)
        assert model.level_counts_.tolist() == [[2, 1], [2, 2], [1, 2]]
        for dense in ("df_one_", "f_mat_", "f_mat_bayes_"):
            assert dense not in vars(model)

    def test_dense_matrices_are_built_on_access(self, tiny: pd.DataFrame) -> None:
        """``df_one_``, ``f_mat_`` and ``f_mat_bayes_`` keep their old meaning.

        Parameters
        ----------
        tiny :
            Categorical frame of three observations with known level counts.
        """
        model = BHAD(cat_features=["a", "b"], verbose=False).fit(tiny)
        assert model.df_one_.shape == (3, 6)
        assert (model.df_one_.sum(axis=1) == 2).all()
        np.testing.assert_array_equal(model.f_mat_.sum(axis=1), [3, 4, 3])
        np.testing.assert_allclose(
            model.f_mat_bayes_.sum(axis=1), model.scores_.to_numpy()
        )
        np.testing.assert_array_equal(model.f_mat_ > 0, model.df_one_)

    def test_new_data_is_scored_against_the_training_counts(
        self, tiny: pd.DataFrame
    ) -> None:
        """New observations use the training counts only; unseen levels go to 'OTHERS'.

        Parameters
        ----------
        tiny :
            Categorical frame of three observations with known level counts.
        """
        model = BHAD(cat_features=["a", "b"], verbose=False).fit(tiny)
        new = pd.DataFrame({"a": ["x", "never_seen"], "b": ["u", "v"]}, index=[10, 11])
        scores = model.score_samples(new)
        assert scores.index.tolist() == [10, 11]
        assert model.level_counts.tolist() == [[2, 1], [0, 2]]
        p = lambda count: np.log((0.5 + count) / 9)
        np.testing.assert_allclose(scores.to_numpy(), [p(2) + p(1), p(0) + p(2)])
        assert model.f_mat.shape == (2, 6)
        np.testing.assert_array_equal(model.f_mat.sum(axis=1), [3, 2])
        assert not hasattr(model, "freq_updated_")

    def test_score_of_an_observation_does_not_depend_on_its_batch(
        self, numeric_data: pd.DataFrame
    ) -> None:
        """An observation scores the same alone, in a larger batch and next to copies of itself.

        Parameters
        ----------
        numeric_data :
            Numeric training frame.
        """
        model = BHAD(nbins=5, verbose=False).fit(numeric_data)
        rng = np.random.default_rng(2)
        batch = pd.DataFrame(rng.normal(size=(30, 3)), columns=["f1", "f2", "f3"])
        row = pd.DataFrame({"f1": [8.0], "f2": [-8.0], "f3": [0.0]}, index=[99])
        alone = model.score_samples(row).iloc[0]
        in_batch = model.score_samples(pd.concat([batch, row])).loc[99]
        copies = model.score_samples(pd.concat([row] * 50, ignore_index=True))
        assert in_batch == alone
        np.testing.assert_array_equal(copies.to_numpy(), alone)

    def test_training_observations_score_without_their_own_count(
        self, numeric_data: pd.DataFrame
    ) -> None:
        """A re-indexed copy of the training observations is new data and keeps the counts.

        Its scores use the full training counts, the training scores leave the
        observation's own count out, so the copy never scores lower.

        Parameters
        ----------
        numeric_data :
            Numeric training frame.
        """
        model = BHAD(nbins=5, verbose=False).fit(numeric_data)
        copy = numeric_data.set_axis(range(1000, 1000 + len(numeric_data)))
        copy_scores = model.score_samples(copy).to_numpy()
        assert (copy_scores > model.scores_.to_numpy()).all()
        np.testing.assert_allclose(
            copy_scores, model.log_pred_[model.active_columns_].sum(axis=1)
        )

    def test_scoring_training_data_restores_training_counts(
        self, tiny: pd.DataFrame
    ) -> None:
        """After scoring new data, scoring the training data resets the counts.

        Parameters
        ----------
        tiny :
            Categorical frame of three observations with known level counts.
        """
        model = BHAD(cat_features=["a", "b"], verbose=False).fit(tiny)
        model.score_samples(pd.DataFrame({"a": ["x"], "b": ["u"]}, index=[10]))
        model.score_samples(tiny)
        assert model.level_counts is model.level_counts_

    def test_many_levels_do_not_need_a_dense_matrix(self) -> None:
        """Thousands of levels per feature fit with a small memory footprint."""
        rng = np.random.default_rng(0)
        n = 5_000
        X = pd.DataFrame(
            {f"c{j}": rng.integers(0, 4_000, size=n).astype(str) for j in range(3)}
        )
        model = BHAD(cat_features=list(X), verbose=False).fit(X)
        assert len(model.enc_.columns_) > 8_000
        assert model.active_columns_.nbytes == n * 3 * 4
        assert model.scores_.notna().all()


def test_dense_compatibility_attributes_keep_their_old_dtypes() -> None:
    """Training matrices are bool/int, matrices for new data float (as before)."""
    data = pd.DataFrame({"a": ["x", "x", "y"], "b": ["u", "v", "v"]})
    model = BHAD(cat_features=["a", "b"], verbose=False).fit(data)
    assert model.df_one.dtype == bool and model.f_mat.dtype == np.int64
    model.score_samples(pd.DataFrame({"a": ["y"], "b": ["u"]}, index=[9]))
    assert model.df_one.dtype == np.float64 and model.f_mat.dtype == np.float64
    assert model.df_one_.dtype == bool and model.f_mat_.dtype == np.int64
    assert model.f_mat_bayes_.dtype == np.float64
    assert model.enc_.dummyX_.dtype == bool
    assert (model.enc_.X_.dtypes == "category").all()
    assert model.enc_.X_["a"].tolist() == ["x", "x", "y"]


class TestBHADTrainingDataDetection:
    """Only the training data itself gets the stored training scores."""

    @staticmethod
    def frame(seed: int, n: int = 150, shift: int = 0) -> pd.DataFrame:
        """Numeric and categorical columns with index ``shift .. shift + n - 1``."""
        rng = np.random.default_rng(seed)
        data = pd.DataFrame(
            {
                "a": rng.normal(size=n),
                "b": rng.normal(size=n),
                "c": rng.choice(["x", "y", "z"], size=n),
            }
        )
        data.index = data.index + shift
        return data

    @staticmethod
    def model() -> BHAD:
        return BHAD(num_features=["a", "b"], cat_features=["c"], verbose=False)

    def test_other_data_with_same_shape_and_index_is_scored_anew(self) -> None:
        """A test set as long as the training set does not get the training scores."""
        train, test = self.frame(0), self.frame(1)
        model = self.model().fit(train)
        assert not np.allclose(model.score_samples(test), model.scores_)
        assert not np.allclose(
            model.decision_function(test), model.scores_ - model.threshold_
        )

    def test_training_data_and_a_copy_get_the_stored_scores(self) -> None:
        """The training frame, or an equal copy of it, returns ``scores_``."""
        train = self.frame(0)
        model = self.model().fit(train)
        pd.testing.assert_series_equal(model.score_samples(train), model.scores_)
        pd.testing.assert_series_equal(model.score_samples(train.copy()), model.scores_)

    def test_one_changed_value_is_enough_to_score_anew(self) -> None:
        """Editing a single cell of the training frame means it is no longer training data."""
        train = self.frame(0)
        model = self.model().fit(train)
        edited = train.copy()
        edited.loc[3, "a"] = 25.0
        assert not np.allclose(model.score_samples(edited), model.scores_)

    def test_training_data_with_a_shifted_index_is_recognised(self) -> None:
        """An index that does not start at 0 does not hide the training data."""
        train = self.frame(0, shift=5)
        model = self.model().fit(train)
        scores = model.score_samples(train)
        pd.testing.assert_series_equal(scores, model.scores_)
        assert (
            model.predict(train) == np.where(model.scores_ <= model.threshold_, -1, 1)
        ).all()

    def test_input_frames_are_not_modified(self) -> None:
        """``fit`` and ``score_samples`` leave the caller's frame alone.

        As before, scores of frames whose index does not start at 0 come back
        with the index ``0..n-1``.
        """
        train, test = self.frame(0, shift=5), self.frame(1, n=60, shift=7)
        train_before, test_before = train.copy(), test.copy()
        model = self.model().fit(train)
        scores = model.score_samples(test)
        pd.testing.assert_frame_equal(train, train_before)
        pd.testing.assert_frame_equal(test, test_before)
        assert model.scores_.index.equals(pd.RangeIndex(len(train)))
        assert scores.index.equals(pd.RangeIndex(len(test)))
        assert model.predict(test).shape == (60,)
