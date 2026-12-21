import os, warnings, functools, time
from functools import wraps
from typing import List, Tuple, Dict, Any, Optional, Union
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from scipy.special import loggamma
from scipy.integrate import simpson
from scipy.sparse import csr_matrix
from scipy.stats import wishart, bernoulli, norm
from scipy.optimize import minimize_scalar
from types import ModuleType

# "string" also selects pandas 3's default str dtype; "str" would fail on pandas 2
CATEGORICAL_DTYPES = ["object", "category", "string"]


def import_pyplot() -> ModuleType:
    """Import ``matplotlib.pyplot``, which only the plotting helpers need.

    Returns
    -------
    types.ModuleType
        The ``matplotlib.pyplot`` module.

    Raises
    ------
    ImportError
        If matplotlib is not installed; the message names the ``bhad[plot]``
        extra that installs it.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as err:
        raise ImportError(
            "Plotting needs matplotlib. Install it with: pip install 'bhad[plot]'"
        ) from err
    return plt


# timer decorator for any function func:
def timer(func):
    """Print the runtime of the decorated function"""

    @wraps(func)
    def wrapper_timer(*args, **kwargs):
        start_time = time.perf_counter()
        value = func(*args, **kwargs)
        end_time = time.perf_counter()
        run_time = end_time - start_time
        print(f"Finished {func.__name__!r} in {run_time:.4f} secs")
        return value

    return wrapper_timer


def paste(
    *lists: List[Any], sep: str = " ", collapse: Optional[str] = None
) -> Union[List[str], str]:
    """
    Concatenates elements from multiple lists element-wise into strings, similar to R's paste function.

    Args:
        lists: One or more lists of elements to be concatenated element-wise.
        sep (str, optional): Separator to use between elements from each list. Defaults to " ".
        collapse (str, optional): If provided, concatenates all resulting strings into a single string using this separator. Defaults to None.

    Returns:
        List[str] or str: A list of concatenated strings if collapse is None, otherwise a single concatenated string.

    Examples:
        >>> paste(['a', 'b'], [1, 2])
        ['a 1', 'b 2']
        >>> paste(['a', 'b'], [1, 2], sep='-')
        ['a-1', 'b-2']
        >>> paste(['a', 'b'], [1, 2], collapse=', ')
        'a 1, b 2'
    """

    def reduce_concat(x: Any, sep: str = "") -> str:
        return functools.reduce(lambda x, y: str(x) + sep + str(y), x)

    result = map(lambda x: reduce_concat(x, sep=sep), zip(*lists))
    if collapse is not None:
        return reduce_concat(result, sep=collapse)
    return list(result)


def jitter(M: int, noise_scale: float = 10**5.0, seed: int = None) -> np.array:
    """Generates jitter that can be added to any float, e.g.
    helps when used with pd.qcut to produce unique class edges
    M: number of random draws, i.e. size
    """
    if seed is not None:
        np.random.seed(seed)
    return np.random.random(M) / noise_scale


class Discretize(BaseEstimator, TransformerMixin):
    """
    Discretize continous features by binning. Compute posterior of number of bins and MAP estimate.
    Will be used as input for Bayesian histogram anomaly detector (BHAD)

    Input:
    ------
    columns: list of feature names
    nbins: number of bins to discretize numeric features into, if None MAP estimates will be computed for each feature
    lower: optional lower value for the first bin, very often 0, e.g. amounts
    k: number of standard deviations to be used for the intervals, see k*np.std(v)
    round_intervals: number of digits to round the intervals
    eps: minimum value of variance of a numeric features (check for 'zero-variance features')
    make_labels: assign integer labels to bins instead of technical intervals
    """

    def __init__(
        self,
        columns: List[str] = [],
        nbins: int = None,
        lower: float = None,
        k: int = 1,
        round_intervals: int = 5,
        eps: float = 0.001,
        make_labels: bool = False,
        verbose: bool = True,
        prior_gamma: float = 0.9,
        prior_max_M: int = None,
        **kwargs,
    ):

        super(Discretize, self).__init__()
        self.columns = columns
        self.round_intervals = round_intervals
        self.nof_bins = (
            nbins  # -1    # there will be +/- Inf endpoints added; correct for that
        )
        self.nbins, self.xindex_fitted, self.df_orig = None, None, None
        self.counts_binned, self.save_binnings = dict(), dict()
        self.lower = lower
        self.verbose = verbose
        self.k = k
        self.gamma_grid = np.linspace(1e-4, 1 - 1e-4, 30)
        self.prior_gamma = prior_gamma
        self.prior_max_M = prior_max_M
        self.eps = eps  # threshold for close-to-zero-variance
        self.make_labels = make_labels

        if self.lower and (self.lower != 0):
            if self.verbose:
                warnings.warn(
                    "'\nNote: lower != 0 not supported currently, will be set to None!'"
                )
            self.lower = None

    def __del__(self):
        class_name = self.__class__.__name__
        # print(class_name, "destroyed")

    def __repr__(self):
        return f"Discretize(columns = {self.columns}, nbins = {self.nof_bins}, lower = {self.lower}, k = {self.k}, round_intervals = {self.round_intervals}, eps = {self.eps}, make_labels = {self.make_labels}, prior_gamma = {self.prior_gamma}, prior_max_M = {self.prior_max_M}, verbose = {self.verbose})"

    def log_post_pmf_nof_bins(self, feature_values: np.array) -> Dict[int, float]:
        """
        Evaluate log posterior prob. measure of number of bins (over grid of supported values)
        see paper section 'posteriors'.

        Args:
            feature_values (np.array): univariate variable values

        Returns:
            Dict[int, float]: grid of number of bin values with log-pmf values
        """
        ms = np.arange(1, self.prior_max_M)

        # 'Integrate out' out hyperparameter gamma from joint prior via Simpson's rule:
        log_marg_prior = log_marginal_prior_nbins(ms, self.gamma_grid, self.prior_max_M)

        # Evaluate log posterior prob. measure of number of bins (over grid of supported values):
        log_post = log_marg_prior + log_marglike_nbins_grid(feature_values, ms)
        return dict(zip(ms.tolist(), log_post.tolist()))

    # @timer
    def fit(self, X: pd.DataFrame) -> "Discretize":

        assert isinstance(X, pd.DataFrame), "Input X must be pandas dataframe!"
        # Set a maximum number of bins [1,max_M]:
        if self.prior_max_M is None:
            # Square root choice:
            # https://en.wikipedia.org/wiki/Histogram
            h_sq = np.ceil(np.sqrt(X.shape[0]))
            self.prior_max_M = min(250, int(h_sq))
            if self.verbose:
                print(f"Setting maximum number of bins {self.prior_max_M }.")

        df_new = X.copy()
        if len(df_new) and df_new.index[0] != 0:
            # conform with a 0...n-1 index in explainer and elsewhere
            # (on a copy; the caller's frame is left as is)
            df_new = df_new.reset_index(drop=True)
        self.nbins = (
            self.nof_bins
        )  # initialize (might be changed in case of low variance features)
        self.cat_columns = df_new.select_dtypes(
            include=CATEGORICAL_DTYPES
        ).columns.tolist()  # categorical (for later reference in postproc.)
        if not self.columns:
            self.columns = df_new.select_dtypes(
                include=[np.number, "float", "int"]
            ).columns.tolist()  # numeric features only

        if self.verbose:
            print(f"Input shape: {X.shape}")
            print(
                f"Used {len(self.columns)} numeric feature(s) and {len(self.cat_columns)} categorical feature(s)."
            )

        df_new[self.columns] = df_new[self.columns].astype(float)
        ptive_inf, ntive_inf = float("inf"), float("-inf")
        self.df_orig = df_new[
            self.columns + self.cat_columns
        ].copy()  # train data with non-discretized values for numeric features for model explainer

        for col in self.columns:
            v = df_new[col].values.copy()  # writable copy of feature values
            # ---------------------------------------------------
            # Determine optimal number of bins per feature
            # using its Bayesian Maximum A-Posteriori estimate:
            # ---------------------------------------------------
            if self.nof_bins is None:
                if self.verbose:
                    print("Determining optimal number of bins for numeric features")
                # print(f'FD rule: {freedman_diaconis(v)}')
                # print(f'Sturges: {1 + ceil(np.log2(len(v)))}')

                # Evaluate log posterior prob. measure of number of bins:
                # ---------------------------------------------------------
                lpr = self.log_post_pmf_nof_bins(feature_values=v)

                # Compute K_MAP for each feature:
                # ---------------------------------
                self.nbins = max(lpr, key=lpr.get)
                if self.verbose:
                    print("Feature {} using {} bins".format(col, self.nbins))

            # Add some low variance white noise
            # to make bins unique (thus more robust):
            # ----------------------------------------
            if (
                np.nanvar(v) < self.eps
            ):  # check for close to zero-variance feature .np.nanstd(v)
                self.nbins = len(set(v))
                v += jitter(M=len(v), noise_scale=10**5.0)
                if self.verbose:
                    print(
                        "{} has close to zero variance - jitter applied! Overwriting nbins to {}.".format(
                            col, self.nbins
                        )
                    )

            if (self.lower == 0) & any(v < 0):
                if self.verbose:
                    print("Replacing negative values for", col)
                v = np.where(v < 0, 0, v)

            # Define knots for the binning (equally spaced) -> histogram
            if self.lower is None:
                bounds = np.linspace(
                    min(v) - self.k * np.std(v),
                    max(v) + self.k * np.std(v),
                    num=self.nbins + 1,
                )
                bs = []  # add -Inf as lower bound
            else:
                bounds = np.linspace(
                    self.lower, max(v) + self.k * np.std(v), num=self.nbins + 1
                )
                bs = []

            bs = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]

            # Add +Inf as upper bound
            # --------------------------
            bs.insert(len(bs), (bounds[len(bounds) - 1], ptive_inf))

            # Add -Inf as lower bound
            # --------------------------
            if self.lower is None:
                bs[0] = (ntive_inf, bs[0][1])

            # Make left closed [..) interval to be save in cases like: [0,..)
            # --------------------------------------------------------------------
            my_bins = pd.IntervalIndex.from_tuples(bs, closed="left")
            self.save_binnings[col] = my_bins
            assert (self.nbins + 1) == len(set(my_bins)), (
                "Your created bins in " + str(col) + " are not unique my_bins!"
            )
            labels = (
                [str(i) for i in range(1, len(bs) + 1)] if self.make_labels else None
            )  # integer labels instead of intervals
            df_new[col] = bin_values(v, my_bins, labels=labels)
            # self.counts_binned[col] = df_new[col].value_counts()
            if self.nof_bins is not None:
                self.nbins = (
                    self.nof_bins
                )  # resetting nbins, in case of zero variance features...

        # Tag as fitted for sklearn compatibility:
        # https://scikit-learn.org/stable/developers/develop.html#estimated-attributes
        self.X_ = df_new.copy()
        self.columns_ = self.columns
        self.nbins_ = self.nbins
        self.xindex_fitted_ = df_new.index
        self.save_binnings_ = self.save_binnings
        # self.counts_binned_ = self.counts_binned
        self.lower_ = self.lower
        self.k_ = self.k
        self.eps_ = self.eps
        self.make_labels_ = self.make_labels
        self.df_orig_ = self.df_orig.copy()
        if self.verbose and (self.nof_bins is not None):
            print("Binned continous features into", self.nbins, "bins.")
        return self

    # @timer
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Map the numeric columns of X to the bins learned in ``fit``.

        Parameters
        ----------
        X : pandas.DataFrame
            Data with the numeric columns used in ``fit``. It is not modified.
            If its index does not start at 0, the result has the index
            ``0..n-1``.

        Returns
        -------
        pandas.DataFrame
            Copy of ``X`` with the numeric columns replaced by their bins.
        """
        df_new = X.copy()
        if len(df_new) and df_new.index[0] != 0:
            # conform with a 0...n-1 index in explainer and elsewhere
            # (on a copy; the caller's frame is left as is)
            df_new = df_new.reset_index(drop=True)
        self.cat_columns = df_new.select_dtypes(
            include=CATEGORICAL_DTYPES
        ).columns.tolist()  # categorical (for later reference in postproc.)
        numerical_columns = df_new.select_dtypes(
            include=[np.number, "float", "int"]
        ).columns.tolist()  # numeric features only

        # Check if columns in X and X_train are compatible:
        for col in numerical_columns:
            assert (
                col in self.columns_
            ), "Column {} not among loaded X_train columns!".format(col)
        df_new[self.columns_] = df_new[self.columns_].astype(float)

        # Update & Keep for model explainer
        self.df_orig = df_new[self.columns_ + self.cat_columns].copy()

        # The training data itself: return the bins from fit (they include the
        # jitter of close-to-zero-variance features)
        if self.df_orig.equals(self.df_orig_):
            return self.X_.copy()

        # Vectorized mapping of new values to discrete training buckets/bins:
        for col in self.columns_:
            bin_intervals = self.save_binnings_[col]
            values = df_new[col].values

            # Same labels as in fit, including integer labels if make_labels was set
            labels = (
                [str(i) for i in range(1, len(bin_intervals) + 1)]
                if self.make_labels_
                else None
            )
            df_new[col] = bin_values(values, bin_intervals, labels=labels)

        return df_new

    def fit_transform(
        self, X: pd.DataFrame, y: None = None, **fit_params
    ) -> pd.DataFrame:
        """Fit to X and return its binned version.

        The binned training data is a by-product of ``fit`` (it includes the
        jitter added to features with close to zero variance), so it is returned
        as is instead of being binned a second time; ``transform`` does the same
        when it is given data equal to the training data.

        Parameters
        ----------
        X : pandas.DataFrame
            Training data. It is not modified. If its index does not start at
            0, the result has the index ``0..n-1``.
        y : None
            Ignored, present for API consistency.
        **fit_params
            Ignored.

        Returns
        -------
        pandas.DataFrame
            Copy of ``X`` with the numeric columns replaced by their bins.
        """
        return self.fit(X).X_.copy()


def freedman_diaconis(data: np.array, return_width: bool = False) -> int:
    """
    Use Freedman Diaconis rule to compute optimal histogram bin width or
    number of bins.

    Parameters
    ----------
    data: np.ndarray
        One-dimensional array.

    return_width: Boolean
    """
    q75, q25 = np.percentile(data, [75, 25])
    IQR = q75 - q25
    N = len(data)
    bw = (2 * IQR) / np.power(N, 1 / 3)

    if return_width:
        result = bw
    else:
        datmin, datmax = data.min(), data.max()
        datrng = datmax - datmin
        result = int((datrng / bw) + 1)
    return result


def log_marglike_nbins(M: int, y: np.array) -> float:
    """
    Log-posterior of number of bins M
    using conjugate Jeffreys' prior for the bin probabilities
    and a flat improper prior for the number of bins.
    This is therefore equivalent to the marginal log-likelihood
    of the number of bins.

    Args:
        M (int): number of bins parameter
        y (np.array): univariate sample data points

    Returns:
        float: log posterior probability value
    """
    N = len(y)
    counts, _ = np.histogram(
        y, bins=np.linspace(min(y), max(y), M + 1)
    )  # evenly spaced bins
    post_M = (
        N * np.log(M)
        + loggamma(M / 2)
        - M * loggamma(1 / 2)
        - loggamma(N + M / 2)
        + np.sum(loggamma(counts + 1 / 2))
    )
    return post_M


def bin_values(
    values: np.ndarray,
    bins: pd.IntervalIndex,
    labels: Optional[List[str]] = None,
) -> np.ndarray:
    """Assign each value to its bin and return the bin label.

    Gives the labels ``pd.cut(values, bins).astype(object)`` would give for
    contiguous, left-closed intervals, without building an interval lookup
    table or one new ``Interval`` object per observation. Each bin's label
    object is created once and reused.

    Parameters
    ----------
    values : numpy.ndarray
        Numeric values to bin. NaN, and values outside every interval, get NaN.
    bins : pandas.IntervalIndex
        Contiguous, left-closed intervals sorted in ascending order.
    labels : list of str, optional
        One label per interval. The intervals themselves are used by default.

    Returns
    -------
    numpy.ndarray
        Object array with the label of each value, shaped like ``values``.
    """
    values = np.asarray(values, dtype=float)
    lefts = bins.left.to_numpy()
    rights = bins.right.to_numpy()

    codes = np.searchsorted(lefts, values, side="right") - 1
    safe = np.clip(codes, 0, None)
    inside = (codes >= 0) & (values < rights[safe])  # False for NaN

    pool = np.empty(len(bins), dtype=object)
    for i, label in enumerate(bins if labels is None else labels):
        pool[i] = label
    out = pool[safe]
    out[~inside] = np.nan
    return out


def log_marglike_nbins_grid(y: np.ndarray, ms: np.ndarray) -> np.ndarray:
    """Log marginal likelihood of the number of bins for many candidates at once.

    Gives the same values as calling :func:`log_marglike_nbins` once per
    candidate, but sorts the sample a single time. The count in each bin is
    then the difference of two binary-search positions instead of a new
    histogram pass over all observations.

    Parameters
    ----------
    y : numpy.ndarray
        Univariate sample. It is not modified.
    ms : numpy.ndarray
        Candidate numbers of equal-width bins, each at least 1.

    Returns
    -------
    numpy.ndarray
        One log marginal likelihood per entry of ``ms``.
    """
    sorted_y = np.sort(np.asarray(y, dtype=float))
    n = sorted_y.size
    lo, hi = sorted_y[0], sorted_y[-1]
    ms = np.asarray(ms)

    count_term = np.empty(ms.size)
    for i, m in enumerate(ms):
        edges = np.linspace(lo, hi, int(m) + 1)
        # Number of observations below each edge; the top edge is closed.
        positions = np.searchsorted(sorted_y, edges, side="left")
        positions[0], positions[-1] = 0, n
        count_term[i] = np.sum(loggamma(np.diff(positions) + 1 / 2))

    return (
        n * np.log(ms)
        + loggamma(ms / 2)
        - ms * loggamma(1 / 2)
        - loggamma(n + ms / 2)
        + count_term
    )


def log_marginal_prior_nbins(
    ms: np.ndarray, gamma_grid: np.ndarray, max_M: int
) -> np.ndarray:
    """Log prior of the number of bins with the geometric parameter integrated out.

    Evaluates :func:`geometric_prior` for every candidate and every value of
    ``gamma_grid`` in one array operation, and integrates over ``gamma_grid``
    with Simpson's rule.

    Parameters
    ----------
    ms : numpy.ndarray
        Candidate numbers of bins.
    gamma_grid : numpy.ndarray
        Grid of values in (0, 1) for the geometric hyperparameter.
    max_M : int
        Largest number of bins the prior supports.

    Returns
    -------
    numpy.ndarray
        One log prior probability per entry of ``ms``.
    """
    g = np.asarray(gamma_grid)[np.newaxis, :]
    m = np.asarray(ms)[:, np.newaxis]
    density = (1 - g) / (1 - g**max_M) * g**m
    return np.log(1e-10 + simpson(density, x=gamma_grid, axis=1))


def exp_normalize(x: np.array) -> np.array:
    """Exp-normalize trick
    https://timvieira.github.io/blog/post/2014/02/11/exp-normalize-trick/

    Args:
        x (np.array): sample data points

    Returns:
        np.array: Normalized input array
    """
    y = np.exp(x - x.max())
    return y / y.sum()


class ECDF:
    """Empirical cumulative distribution function of a sample.

    ``ECDF(sample)(x)`` is the share of sample values less than or equal to
    ``x``. Missing values in the sample count towards its size but are never
    reached, so the function then stays below 1.

    Parameters
    ----------
    sample : array-like of shape (n,)
        Values the distribution is estimated from.

    Attributes
    ----------
    x : np.ndarray of shape (n,)
        Sorted sample values.
    y : np.ndarray of shape (n,)
        Cumulative shares ``1/n, 2/n, ..., 1`` belonging to ``x``.
    """

    def __init__(self, sample: Any) -> None:
        self.x = np.sort(np.asarray(sample, dtype=float))
        self.y = np.linspace(1.0 / len(self.x), 1.0, len(self.x))

    def __call__(self, values: Any) -> np.ndarray | float:
        """Evaluate the distribution function.

        Parameters
        ----------
        values : float or array-like
            Points to evaluate at.

        Returns
        -------
        np.ndarray or float
            Share of sample values at or below each point; same shape as
            ``values``.
        """
        index = np.searchsorted(self.x, values, side="right")
        return np.r_[0.0, self.y][index]


def geometric_prior(
    M: int, gamma: float = 0.7, max_M: int = 100, log: bool = False
) -> float:
    """
    Geometric (power series) prior

    Args:
        M (int): number of bins
        gamma (float, optional): prior hyperparameter. Defaults to 0.7.
        max_M (int, optional): max value of M. Defaults to 100.
        log (bool, optional): use log prior. Defaults to True.

    Returns:
        float: (log) prior density
    """
    # Assuming |gamma| < 1 for convergence of the series
    gamma = (
        gamma if 0 < gamma < 1 else 0
    )  # indicator function according to uniform prior
    P_0 = (1 - gamma) / (1 - gamma ** (max_M))
    if log:
        return np.log(P_0 * (gamma**M) + 1e-9)
    else:
        return P_0 * (gamma**M)


# def log_joint_post_nbins_gamma(m : int, gamma : float, y : np.array, max_M : int = 100)-> float:
#     """
#     Log joint posterior of number of bins M and gamma
#     """
#     return log_marglike_nbins(m, y) + geometric_prior(m, gamma, max_M, log = True)


def bart_simpson_density(x: np.array, m: int = 4) -> np.array:
    """
    Calculate density of Bart Simpson distr. aka The Claw
    (see Larry Wasserman, All of nonparametric statistics, section 6)

    Args:
        x (np.array): discrete grid over support of the distribution
        m (int, optional): number of mixture components. Defaults to 4.

    Returns:
        np.array: density values
    """
    mix = 0
    for j in range(m + 1):
        mix += norm.pdf(x, loc=(j / 2) - 1, scale=0.1)
    return 0.5 * norm.pdf(x, loc=0, scale=1) + 0.1 * mix


def accratio(x: np.array) -> np.array:
    """
    Gaussian proposal density
    x : grid of values on the support of x, e.g.: np.linspace(1e-8,1-1e-8,100)
    """
    return bart_simpson_density(x, m=4) / norm.pdf(x, loc=0, scale=1)  # target/proposal


def rbartsim(MCsim: int = 10**4, seed: int = None, verbose: bool = True) -> np.array:
    """
    Sample from Bart Simpson density via Accept-Reject algorithm with a normal proposal distribution.

    Parameters:
        MCsim (int): Number of Monte Carlo simulations (random draws) to perform. Default is 10**4.
        seed (int, optional): Random seed for reproducibility. Default is None.
        verbose (bool): If True, prints the acceptance rate. Default is True.

    Returns:
        np.array: Array of accepted random draws from the proposal distribution.

    Notes:
        - The function maximizes the acceptance ratio function `accratio` to determine the scaling constant.
        - Uses a normal distribution (mean=0, std=1) as the proposal distribution.
        - The acceptance ratio function `accratio` must be defined elsewhere in the code.
    """
    if seed:
        np.random.seed(seed)
    result = minimize_scalar(lambda t: -accratio(t))  # maximize function
    M = -result.fun
    u = np.random.uniform(0, 1, size=MCsim)
    x = np.random.normal(0, 1, size=MCsim)  # candidate draws
    # x = np.random.standard_t(50, size=MCsim)
    accepted = u <= accratio(x) / M
    draws = x[accepted]  # accepted random draws from proposal
    rate = sum(accepted) / MCsim  # acceptance rate
    if verbose:
        print(f"Acceptance rate: {rate}\n")
    return draws


class mvt2mixture:

    def __init__(
        self,
        thetas: dict = {
            "mean1": None,
            "mean2": None,
            "Sigma1": None,
            "Sigma2": None,
            "nu1": None,
            "nu2": None,
        },
        seed: int = None,
        gaussian: bool = False,
        **figure_param,
    ):
        """
        Multivariate 2-component Student-t mixture random generator.
        Direct random sampling using the Student-t representation as a continous scale mixture distr.

        Input:
        thetas: Component-wise parameters; note that Sigma1,2 are the scale matrices of the
                Wishart priors of the precision matrices of the Student-t's.
        gaussian: boolean, generate from Gaussian mixture if True, otherwise from Student-t
        seed: set seed for rng.
        """
        self.thetas = thetas
        self.seed = seed
        self.gaussian = gaussian
        self.para = figure_param
        if self.seed is not None:
            np.random.seed(seed)

    def draw(self, n_samples: int = 100, k: int = 2, p: float = 0.5) -> Tuple:
        """
        Random number generator:
        Input:
        -------
        n_samples: Number of realizations to generate
        k:         Number of features (Dimension of the t-distr.)
        p:         Success probability Bernoulli(p) p.m.f.
        """
        self.n_samples = n_samples
        self.k = k
        self.p = p
        # m = 2  # number of mixture components
        assert (len(self.thetas["mean1"]) == k) & (
            self.thetas["Sigma1"].shape[0] == k
        ), "Number of dimensions does not match k!"

        if self.gaussian:
            cov1, cov2 = self.thetas["Sigma1"], self.thetas["Sigma2"]
        else:
            cov1 = wishart.rvs(
                df=self.thetas["nu1"], scale=self.thetas["Sigma1"], size=1
            )
            cov2 = wishart.rvs(
                df=self.thetas["nu2"], scale=self.thetas["Sigma2"], size=1
            )

        self.var1 = (
            self.thetas["nu1"] / (self.thetas["nu1"] - 2) * cov1
        )  # variance covariance matrix of first Student-t component
        self.var2 = self.thetas["nu2"] / (self.thetas["nu2"] - 2) * cov2
        self.phi_is = bernoulli.rvs(p=self.p, size=self.n_samples)  # m=2
        Phi = (
            np.tile(self.phi_is, self.k).reshape(self.k, self.n_samples).T
        )  # repeat phi vector to match with random matrix
        rn1 = np.random.multivariate_normal(self.thetas["mean1"], cov1, self.n_samples)
        rn2 = np.random.multivariate_normal(self.thetas["mean2"], cov2, self.n_samples)
        self.sum1 = np.multiply(Phi, rn1)
        self.sum2 = np.multiply(1 - Phi, rn2)
        self.x_draws = np.add(self.sum1, self.sum2)
        return self.phi_is, pd.DataFrame(
            self.x_draws, columns=["var" + str(s) for s in range(self.k)]
        )

    def show2D(self, save_plot: bool = False, legend_on: bool = True, **kwargs):
        """
        Make scatter plot for first two dimensions of the random draws
        """
        plt = import_pyplot()
        comp1, comp2 = self.x_draws[self.phi_is == 1], self.x_draws[self.phi_is == 0]
        x_comp1, y_comp1 = comp1[:, 0], comp1[:, 1]
        x_comp2, y_comp2 = comp2[:, 0], comp2[:, 1]
        fig = plt.figure(**self.para)
        la = plt.scatter(x_comp1, y_comp1, c="blue", **kwargs)
        lb = plt.scatter(x_comp2, y_comp2, c="orange", **kwargs)
        lc = plt.scatter(
            [self.thetas["mean1"][0], self.thetas["mean2"][0]],
            [self.thetas["mean1"][1], self.thetas["mean2"][1]],
            c="black",
            s=6**2,
            alpha=0.5,
        )
        # plt.title("Draws from 2-component \nmultivariate Student-t mixture \n(first two dimensions shown)")
        plt.xlabel(r"$x_{1}$")
        plt.ylabel(r"$x_{2}$")
        if legend_on:
            plt.legend(
                (la, lb),
                ("Outlier", "Inlier"),
                scatterpoints=1,
                loc="lower right",
                ncol=3,
                fontsize=8,
            )
        plt.show()
        if save_plot:
            fig.savefig("mixturePlot2D.jpg")
            print("Saved to:", os.getcwd())

    def show3D(self, save_plot: bool = False, legend_on: bool = True, **kwargs):
        """
        Make scatter plot for first three dimensions of the random draws
        """
        plt = import_pyplot()
        fig = plt.figure(**self.para)
        ax = fig.add_subplot(projection="3d")
        comp1, comp2 = self.x_draws[self.phi_is == 1], self.x_draws[self.phi_is == 0]
        x_comp1, y_comp1, z_comp1 = comp1[:, 0], comp1[:, 1], comp1[:, 2]
        x_comp2, y_comp2, z_comp2 = comp2[:, 0], comp2[:, 1], comp2[:, 2]
        la = ax.scatter(x_comp1, y_comp1, z_comp1, c="blue", **kwargs)
        lb = ax.scatter(x_comp2, y_comp2, z_comp2, c="orange", **kwargs)
        lc = ax.scatter(
            [self.thetas["mean1"][0], self.thetas["mean2"][0]],
            [self.thetas["mean1"][1], self.thetas["mean2"][1]],
            [self.thetas["mean1"][2], self.thetas["mean2"][2]],
            c="black",
            s=6**2,
            alpha=0.2,
        )

        # plt.title("Draws from 2-component \nmultivariate mixture \n(first three dimensions shown)")
        ax.set_xlabel(r"$x_{1}$")
        ax.set_ylabel(r"$x_{2}$")
        ax.set_zlabel(r"$x_{3}$")
        if legend_on:
            ax.legend(
                (la, lb),
                ("Outlier", "Inlier"),
                scatterpoints=1,
                loc="lower left",
                ncol=3,
                fontsize=8,
            )
        plt.show()
        if save_plot:
            fig.savefig("mixturePlot3D.jpg")
            print("Saved to:", os.getcwd())


class onehot_encoder(TransformerMixin, BaseEstimator):

    def __init__(
        self,
        exclude_columns: List[str] = [],
        prefix_sep: str = "_",
        oos_token: str = "OTHERS",
        verbose: bool = True,
        **kwargs,
    ):
        """
        One-hot encoder that handles out-of-sample levels of categorical variables.

        Parameters
        ----------
        exclude_columns : list of str, optional
            Columns of the input that are not encoded.
        prefix_sep : str, optional
            Separator between feature name and level in the dummy column names.
        oos_token : str, optional
            Name of the bucket that collects levels not seen in ``fit``.
        verbose : bool, optional
            Print progress information.
        **kwargs
            Ignored. Kept for backwards compatibility; they used to be passed on
            to ``pandas.get_dummies``.
        """
        super(onehot_encoder, self).__init__()
        self.oos_token_ = oos_token
        self.kwargs = kwargs
        self.exclude_col = exclude_columns
        self.prefix_sep_ = prefix_sep
        self.verbose = verbose
        self.unique_categories_, self.value2name_ = dict(), dict()
        if self.verbose:
            print("One-hot encoding categorical features.")

    def __repr__(self):
        return f"onehot_encoder(exclude_columns = {self.exclude_col}, prefix_sep = {self.prefix_sep_}, oos_token = {self.oos_token_}, verbose = {self.verbose})"

    def fit(self, X: pd.DataFrame) -> "onehot_encoder":
        """Learn the levels of every column and encode the training data.

        Parameters
        ----------
        X : pandas.DataFrame
            Categorical (or discretized) training data. Missing values are not
            allowed.

        Returns
        -------
        onehot_encoder
            The fitted encoder. ``column_indices_`` holds, for each training observation
            and column, the index of the one-hot column that is 1.

        Raises
        ------
        ValueError
            If a column contains missing values.
        """
        self.selected_col = X.columns[~X.columns.isin(self.exclude_col)]
        if self.exclude_col:
            print("Features", self.exclude_col, "excluded.")
        df = X[self.selected_col]

        self.columns_ = []  # all final column names of the dummy matrix
        self.unique_categories_, self.value2name_ = dict(), dict()
        indices = np.empty(df.shape, dtype=np.int32)
        for z, var in enumerate(str(c) for c in df.columns):
            codes, uniques = pd.factorize(
                df.iloc[:, z]
            )  # levels in order of appearance
            if (codes < 0).any():
                raise ValueError(f"Column {var!r} contains missing values.")
            levels = uniques.tolist()
            self.unique_categories_[var] = levels
            indices[:, z] = codes + len(self.columns_)
            # Add 'Unknown/Others' bucket for out of sample levels; it is left
            # out of value2name_ for consistency
            names = [
                f"{var}{self.prefix_sep_}{level}"
                for level in levels + [self.oos_token_]
            ]
            self.columns_ += names
            self.value2name_[var] = dict(zip(levels, names[:-1]))

        self.names2index_ = {
            dummy_names: z for z, dummy_names in enumerate(self.columns_)
        }
        self.column_indices_ = indices
        self.training_index_ = df.index
        return self

    @property
    def X_(self) -> pd.DataFrame:
        """Training data with categorical columns (incl. the 'Others' level), built on access."""
        columns = {}
        for z, (var, levels) in enumerate(self.unique_categories_.items()):
            oos_index = self.names2index_[var + self.prefix_sep_ + self.oos_token_]
            columns[var] = pd.Categorical.from_codes(
                self.column_indices_[:, z] - (oos_index - len(levels)),
                categories=levels + [self.oos_token_],
            )
        return pd.DataFrame(columns, index=self.training_index_)

    @property
    def dummyX_(self) -> csr_matrix:
        """Sparse (bool) one-hot matrix of the training data, built on access."""
        return self._to_sparse(self.column_indices_, dtype=bool)

    def _to_sparse(self, indices: np.ndarray, dtype: type = np.float64) -> csr_matrix:
        """Turn column indices (one per observation and feature) into a sparse matrix.

        Parameters
        ----------
        indices : np.ndarray of shape (n_rows, n_features)
            Index of the one-hot column that is 1, per observation and feature.
        dtype : type, optional
            Data type of the stored ones.

        Returns
        -------
        scipy.sparse.csr_matrix of shape (n_rows, n_dummy_columns)
            One-hot matrix with ``n_features`` ones per observation.
        """
        n_rows, n_features = indices.shape
        return csr_matrix(
            (
                np.ones(indices.size, dtype=dtype),
                indices.ravel(),
                np.arange(0, indices.size + 1, n_features),
            ),
            shape=(n_rows, len(self.columns_)),
        )

    def transform_indices(self, X: pd.DataFrame) -> np.ndarray:
        """Map every value to the index of its one-hot column.

        Levels not seen in ``fit`` (and missing values) go to the 'Others'
        column of their feature. Costs ``O(n_rows * n_features)``, independent
        of the number of levels.

        Parameters
        ----------
        X : pandas.DataFrame
            Discretized/binned input data with the columns used in ``fit``.

        Returns
        -------
        np.ndarray of shape (n_rows, n_features), dtype int32
            Index of the one-hot column that is 1, per observation and feature.
        """
        check_is_fitted(self)
        self.selected_col = X.columns[~X.columns.isin(self.exclude_col)]
        df = X[self.selected_col]
        out = np.empty(df.shape, dtype=np.int32)
        for z, var in enumerate(str(c) for c in df.columns):
            oos_index = self.names2index_[var + self.prefix_sep_ + self.oos_token_]
            lookup = {
                level: self.names2index_[name]
                for level, name in self.value2name_[var].items()
            }
            codes, uniques = pd.factorize(df.iloc[:, z])
            # one lookup per distinct value; the last entry serves code -1 (missing)
            table = np.array(
                [lookup.get(u, oos_index) for u in uniques] + [oos_index],
                dtype=np.int32,
            )
            out[:, z] = table[codes]
        return out

    def transform(self, X: pd.DataFrame) -> csr_matrix:
        """Map X values to respective bins and encode as one-hot

        Parameters
        ----------
        X : pandas.DataFrame
            Discretized/binned input dataframe.

        Returns
        -------
        scipy.sparse.csr_matrix
            Dummy/One-hot matrix.
        """
        return self._to_sparse(self.transform_indices(X))

    def get_feature_names_out(self, input_features: list = None) -> np.array:
        """
        Get feature names as used in one-hot encoder,
        i.e. after binning/disretizing

        Returns:
            [numpy array]: feature names as used in discretizer, e.g. intervals
        """
        check_is_fitted(self)

        if input_features is None:
            input_features = self.selected_col
        self.dummy_names, self.dummy_names_index, self.dummy_names_by_feat = [], {}, {}
        for col_name in input_features:
            mask = [str(col_name) + self.prefix_sep_ in col for col in self.columns_]
            if any(mask):
                index = np.where(np.array(mask))[0]
                self.dummy_names_index[col_name] = index
                full_dummy_names_feat = np.array(self.columns_)[index].tolist()
                # Remove separator from pandas get_dummy to retrieve original bin names from discretize fct.:
                # Note: self.prefix_sep_ = '__' must be kept here!
                dummy_name_2_orig_val = [
                    item.split("__")[1] for item in full_dummy_names_feat
                ]  # {item: item.split('__')[1] for item in full_dummy_names_feat}
                self.dummy_names_by_feat[col_name] = dummy_name_2_orig_val
                self.dummy_names += self.dummy_names_by_feat[col_name]
        return np.array(self.dummy_names, dtype=object)
