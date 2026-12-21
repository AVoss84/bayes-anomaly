import warnings
from typing import List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OutlierMixin

import bhad.utils as utils
from bhad.utils import Discretize


class BHAD(BaseEstimator, OutlierMixin):

    def __init__(
        self,
        contamination: float = 0.01,
        alpha: float = 1 / 2,
        exclude_col: List[str] = [],
        num_features: List[str] = [],
        cat_features: List[str] = [],
        append_score: bool = False,
        verbose: bool = True,
        # Discretize parameters (optional - set to enable automatic discretization)
        nbins: Optional[int] = None,
        discretize: bool = True,
        lower: Optional[float] = None,
        k: int = 1,
        round_intervals: int = 5,
        eps: float = 0.001,
        make_labels: bool = False,
        prior_gamma: float = 0.9,
        prior_max_M: Optional[int] = None,
    ):
        """
        Bayesian Histogram-based Anomaly Detector (BHAD), see [1] for details.

        Args:
            contamination (float, optional): The amount (fraction) of contamination of the data set, i.e. the proportion
                                             of outliers in the data set. Used when fitting to define the threshold
                                             on the decision function. Defaults to 0.01.
            alpha (float, optional): Hyperparamter ('pseudo counts') of the Dirirchlet prior. Defaults to 1/2.
            exclude_col (Optional[List[str]], optional): List of column names that should be excluded from the model training. Defaults to [].
            num_features (Optional[List[str]], optional): List of numeric feature names (will be discretized). Defaults to [].
            cat_features (Optional[List[str]], optional): List of categorical feature names. Defaults to [].
            append_score (bool, optional): Output input dataset with model scores appended in extra column. Defaults to False.
            verbose (bool, optional): Show user information. Defaults to True.
            nbins (int, optional): Number of bins for discretization. If None, optimal bins are estimated via MAP. Defaults to None.
            discretize (bool, optional): Whether to automatically discretize continuous features. Defaults to True.
            lower (float, optional): Lower bound for binning (e.g., 0 for amounts). Defaults to None.
            k (int, optional): Number of standard deviations for bin intervals. Defaults to 1.
            round_intervals (int, optional): Number of digits to round intervals. Defaults to 5.
            eps (float, optional): Minimum variance threshold for zero-variance check. Defaults to 0.001.
            make_labels (bool, optional): Use integer labels instead of interval labels. Defaults to False.
            prior_gamma (float, optional): Prior hyperparameter for geometric distribution. Defaults to 0.9.
            prior_max_M (int, optional): Maximum number of bins to consider. Defaults to None (auto).

        References:
        -----------
        [1] Vosseler, A. (2022): Unsupervised Insurance Fraud Prediction Based on Anomaly Detector Ensembles, in Risks, 10, (132)
        [2] Vosseler, A. (2023): BHAD: Fast unsupervised anomaly detection using Bayesian histograms, Working paper
        """
        super(BHAD, self).__init__()
        self.contamination = contamination  # outlier proportion in the dataset
        self.alpha = alpha  # uniform Dirichlet prior concentration parameter used for each feature
        self.verbose = verbose
        self.append_score = append_score
        self.numeric_features = num_features
        self.cat_features = cat_features
        self.exclude_col = exclude_col  # list with column names in X of columns to exclude for computation of the score

        # Discretize parameters
        self.nbins = nbins
        self.discretize = discretize
        self.lower = lower
        self.k = k
        self.round_intervals = round_intervals
        self.eps = eps
        self.make_labels = make_labels
        self.prior_gamma = prior_gamma
        self.prior_max_M = prior_max_M
        self._discretizer = None  # will hold the fitted Discretize instance

        if self.verbose:
            print("\n-- Bayesian Histogram-based Anomaly Detector (BHAD) --\n")

    def __del__(self) -> None:
        pass

    def __repr__(self) -> str:
        return f"BHAD(contamination = {self.contamination}, alpha = {self.alpha}, exclude_col = {self.exclude_col}, numeric_features = {self.numeric_features}, cat_features = {self.cat_features}, append_score = {self.append_score}, verbose = {self.verbose}, nbins = {self.nbins}, discretize = {self.discretize})"

    def _dense(self, active_columns: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Spread per-feature values into the dense one-hot layout.

        Parameters
        ----------
        active_columns : np.ndarray of shape (n, n_features)
            Index of the one-hot column that is 1, per observation and feature.
        values : np.ndarray of shape (n, n_features)
            Value to put into that column.

        Returns
        -------
        np.ndarray of shape (n, n_one_hot_columns)
            Zeros except at the active columns.
        """
        dense = np.zeros(
            (active_columns.shape[0], len(self.enc_.columns_)), dtype=values.dtype
        )
        np.put_along_axis(dense, active_columns, values, axis=1)
        return dense

    @property
    def df_one(self) -> np.ndarray:
        """Dense one-hot matrix of the data scored last (built on access).

        Needs ``n x n_one_hot_columns`` bytes (8 times that for new data, which
        is float64); prefer ``active_columns``.
        """
        dtype = bool if self.active_columns is self.active_columns_ else np.float64
        return self._dense(
            self.active_columns, np.ones(self.active_columns.shape, dtype)
        )

    @property
    def df_one_(self) -> np.ndarray:
        """Dense one-hot matrix of the training data (built on access).

        Needs ``n x n_one_hot_columns`` bytes; prefer ``active_columns_``.
        """
        return self._dense(
            self.active_columns_, np.ones(self.active_columns_.shape, bool)
        )

    @property
    def f_mat(self) -> np.ndarray:
        """Dense matrix of level counts for the data scored last (built on access).

        Needs ``8 x n x n_one_hot_columns`` bytes; prefer ``level_counts``.
        Integer for the training data, float64 for new data.
        """
        counts = self.level_counts
        if self.active_columns is not self.active_columns_:
            counts = counts.astype(np.float64)
        return self._dense(self.active_columns, counts)

    @property
    def f_mat_(self) -> np.ndarray:
        """Dense matrix of level counts for the training data (built on access).

        Needs ``8 x n x n_one_hot_columns`` bytes; prefer ``level_counts_``.
        """
        return self._dense(self.active_columns_, self.level_counts_)

    @property
    def f_mat_bayes(self) -> np.ndarray:
        """Dense matrix of log predictive probabilities of the training data.

        Needs ``8 x n x n_one_hot_columns`` bytes. Same as ``f_mat_bayes_``.
        """
        return self.f_mat_bayes_

    @property
    def f_mat_bayes_(self) -> np.ndarray:
        """Dense matrix of leave-one-out log predictive probabilities of the training data.

        Needs ``8 x n x n_one_hot_columns`` bytes; the training score of each
        observation is the sum over its one-hot columns.
        """
        return self._dense(self.active_columns_, self.loo_log_pred(self.level_counts_))

    def loo_log_pred(self, level_counts: np.ndarray) -> np.ndarray:
        """Leave-one-out log predictive probabilities of training observations.

        For a training observation whose bin in feature ``j`` holds ``n``
        training observations (itself included), the probability of that bin
        under the posterior of all other observations is
        ``(alpha + n - 1) / (total - d)``, where
        ``total`` is the sum of ``alpha + count`` over all one-hot columns and
        ``d`` the number of features (one count per feature is removed).

        Parameters
        ----------
        level_counts : numpy.ndarray of shape (n_samples, n_features)
            Training count of the bin each training observation falls into,
            per feature (``level_counts_``).

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_features)
            Log predictive probability per observation and feature; the sums
            over features are the training scores.
        """
        total = np.sum(self.alphas + self.freq) - level_counts.shape[1]
        return np.log((self.alpha + level_counts - 1) / total)

    def _is_same_data(self, X1: pd.DataFrame, X2: pd.DataFrame) -> bool:
        """Tell whether two frames hold the same data.

        Parameters
        ----------
        X1, X2 : pandas.DataFrame
            Frames to compare.

        Returns
        -------
        bool
            True if columns, index and all values are equal (missing values at
            the same places count as equal), False otherwise.
        """
        return X1.equals(X2)

    def _fast_bhad(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Input:
        X:            design matrix as pandas df with all features (must all be categorical,
                        since one-hot enc. will be applied! Otherwise run discretize() first.)
        append_score: Should anomaly score be appended to X?
        return: scores
        """
        assert isinstance(X, pd.DataFrame), "X must be of type pd.DataFrame"
        selected_col = X.columns[~X.columns.isin(self.exclude_col)]
        if len(self.exclude_col) > 0:
            print("Features", self.exclude_col, "excluded.")

        df = X[selected_col].astype(object).copy()
        self.df_shape = df.shape
        self.columns = df.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()  # use only categorical (including discretized numerical)
        if len(self.columns) != self.df_shape[1]:
            warnings.warn("Not all features in X are categorical!!")
        self.df = df

        # One-hot encode the categorical features. Every observation has exactly
        # one active dummy column per feature, so instead of the (n x n_dummies)
        # matrix only the index of that column per feature is kept.
        # -------------------------------------------------------------
        self.enc = utils.onehot_encoder(prefix_sep="__", verbose=self.verbose)
        self.enc.fit(df)
        self.active_columns = self.enc.column_indices_  # shape (n, n_features)
        n_dummies = len(self.enc.columns_)
        if self.verbose:
            print("Matrix dimension after one-hot encoding:", (df.shape[0], n_dummies))
        self.columns_onehot_ = self.enc.get_feature_names_out()

        # Prior parameters and sufficient statistics:
        # ---------------------------------------------
        self.alphas = np.array(
            [self.alpha] * n_dummies
        )  # Dirichlet concentration parameters; aka pseudo counts
        self.freq = np.bincount(
            self.active_columns.ravel(), minlength=n_dummies
        )  # suff. statistics of multinomial likelihood
        self.log_pred = np.log(
            (self.alphas + self.freq) / np.sum(self.alphas + self.freq)
        )  # log posterior predictive probabilities for single trial / multinoulli

        # Frequency of the level each observation takes in each feature;
        # kept for the explanation later
        # -------------------------------------------------------------------
        self.level_counts = self.freq[self.active_columns]

        # Calculate outlier score for each observation, see equation (5) in [1],
        # leaving the observation's own counts out: a training observation is
        # scored like new data by the posterior of the other observations.
        # -----------------------------------------------------
        out = pd.Series(
            self.loo_log_pred(self.level_counts).sum(axis=1), index=df.index
        )
        if self.append_score:
            out = pd.concat([df, pd.DataFrame(out, columns=["outlier_score"])], axis=1)
        return out

    def _discretize_data(self, X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Apply discretization to the input data if enabled.

        Parameters
        ----------
        X : pandas.DataFrame
            The input samples.
        fit : bool
            If True, fit the discretizer on X. If False, use already fitted discretizer.

        Returns
        -------
        X_discretized : pandas.DataFrame
            The discretized data.
        """
        if not self.discretize:
            return X

        # Check if there are any numeric columns to discretize
        numeric_cols = X.select_dtypes(
            include=[np.number, "float", "int"]
        ).columns.tolist()
        if not numeric_cols:
            if self.verbose:
                print("No numeric features found - skipping discretization.")
            return X

        if fit:
            if self.verbose:
                print("Discretizing continuous features...")
            self._discretizer = Discretize(
                columns=numeric_cols,
                nbins=self.nbins,
                lower=self.lower,
                k=self.k,
                round_intervals=self.round_intervals,
                eps=self.eps,
                make_labels=self.make_labels,
                verbose=self.verbose,
                prior_gamma=self.prior_gamma,
                prior_max_M=self.prior_max_M,
            )
            X_discretized = self._discretizer.fit_transform(X)
        else:
            if self._discretizer is None:
                raise ValueError("Discretizer not fitted. Call fit() first.")
            X_discretized = self._discretizer.transform(X)

        return X_discretized

    def fit(self, X: pd.DataFrame, y: Union[np.array, pd.Series] = None) -> "BHAD":
        """
        Apply the BHAD and calculate the outlier threshold value.

        Parameters
        ----------
        X : pandas.DataFrame, shape (n_samples, n_features)
            The input samples. X values should be of type str, or castable to
            str (e.g. catagorical). If discretize=True (default), continuous
            features will be automatically discretized.
        y : Ignored
            Not used, present for API consistency by convention.

        Returns
        -------
        self : BHAD object
        """
        # Store original input for reference
        self.X_orig_ = X.copy()

        # Apply discretization if enabled
        X_disc = self._discretize_data(X, fit=True)

        # Fit model:
        # ------------
        if self.verbose:
            print("Fit BHAD on discretized data.")
            print(f"Input shape: {X_disc.shape}")
        self.scores = self._fast_bhad(X_disc)

        if self.append_score:
            self.threshold_ = np.nanpercentile(
                self.scores["outlier_score"].tolist(), q=100 * self.contamination
            )
        else:
            self.threshold_ = np.nanpercentile(
                self.scores.tolist(), q=100 * self.contamination
            )
        if self.verbose:
            print("Finished training.")

        # Tag as fitted for sklearn compatibility:
        # https://scikit-learn.org/stable/developers/develop.html#estimated-attributes
        self.X_ = X_disc
        self.xindex_fitted_, self.df_, self.scores_, self.freq_ = (
            self.X_.index,
            self.df,
            self.scores,
            self.freq,
        )
        self.enc_, self.active_columns_, self.level_counts_, self.log_pred_ = (
            self.enc,
            self.active_columns,
            self.level_counts,
            self.log_pred,
        )
        self.numeric_features_, self.cat_features_ = (
            self.numeric_features,
            self.cat_features,
        )
        return self

    def score_samples(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Outlier score: the sum of the log posterior predictive probabilities
        of the bins an observation falls into, computed from the training
        counts. The score of an observation does not depend on the other
        observations in X.

        Parameters
        ----------
        X : pandas.DataFrame, shape (n_samples, n_features)
            The input samples. X values should be of type str, or easily castable
            to str (e.g. categorical). If discretize=True, continuous features
            will be automatically discretized using the fitted discretizer.

        Returns
        -------
        scores : numpy.array, shape (n_samples,)
            The outlier score of the input samples centered arount threshold
            value.
        """
        # Check if this is the same data as training (before discretization)
        is_training_data = hasattr(self, "X_orig_") and self._is_same_data(
            X, self.X_orig_
        )

        if is_training_data:
            # Return cached scores for training data
            self.active_columns = self.active_columns_
            self.level_counts = self.level_counts_
            return self.scores_

        # Apply discretization if enabled
        X_disc = self._discretize_data(X, fit=False)

        if self.verbose:
            print("\nScore input data.")
            print("Apply fitted one-hot encoder.")
        self.active_columns = self.enc_.transform_indices(
            X_disc[self.df_.columns]
        )  # the columns used in fit, i.e. without exclude_col

        # Score against the training posterior only: adding the counts of X
        # would make each observation's score depend on the other observations in X.
        self.log_pred = self.log_pred_
        self.level_counts = self.freq_[self.active_columns]
        self.scores = pd.Series(
            self.log_pred[self.active_columns].sum(axis=1), index=X_disc.index
        )

        return self.scores

    def decision_function(self, X: pd.DataFrame) -> np.array:
        """
        Outlier score centered around the threshold value. Outliers are scored
        negatively (<= 0) and inliers are scored positively (> 0).

        Parameters
        ----------
        X : pandas.DataFrame, shape (n_samples, n_features)
            The input samples. X values should be of type str, or easily castable
            to str (e.g. categorical). If discretize=True, continuous features
            will be automatically discretized using the fitted discretizer.

        Returns
        -------
        scores : numpy.array, shape (n_samples,)
            The outlier score of the input samples centered arount threshold
            value.
        """
        # Check if this is the same data as training (before discretization)
        is_training_data = hasattr(self, "X_orig_") and self._is_same_data(
            X, self.X_orig_
        )

        # Center scores; divide into outlier and inlier (-/+)
        if is_training_data:
            if self.verbose:
                print("Score input data.")
            scores = (
                self.scores_["outlier_score"] if self.append_score else self.scores_
            )
            self.anomaly_scores = scores.to_numpy() - self.threshold_
        else:
            self.anomaly_scores = self.score_samples(X).to_numpy() - self.threshold_
        return self.anomaly_scores

    def predict(self, X: pd.DataFrame) -> np.array:
        """
        Returns labels for X.

        Returns -1 for outliers and 1 for inliers.

        Parameters
        ----------
        X : pandas.DataFrame, shape (n_samples, n_features)
            The input samples. X values should be of type str, or easily castable
            to str (e.g. categorical). If discretize=True, continuous features
            will be automatically discretized using the fitted discretizer.

        Returns
        -------
        scores : array, shape (n_samples,)
            The outlier labels of the input samples.
            -1 means an outlier, 1 means an inlier.
        """
        anomaly_scores = self.decision_function(X)  # get centered anomaly scores
        outliers = np.asarray(
            -1 * np.asarray(anomaly_scores <= 0).astype(int)
        )  # for sklearn compatibility
        inliers = np.asarray(np.asarray(anomaly_scores > 0).astype(int))
        return outliers + inliers
