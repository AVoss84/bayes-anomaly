from typing import List, Tuple, Type
from copy import deepcopy
import numpy as np
import pandas as pd
from statsmodels.distributions.empirical_distribution import ECDF
from sklearn.utils.validation import check_is_fitted
from tqdm.auto import tqdm
from bhad.model import BHAD
from bhad.utils import Discretize, timer


class Explainer:

    def __init__(
        self,
        bhad_obj: Type["BHAD"],
        discretize_obj: Type["Discretize"],
        verbose: bool = True,
    ):
        """
        Create model explanations per observation.
        Args:
            bhad_obj (sklearn estimator): fitted bhad class instance
                                         that cointains all relevant attributes
            discretize_obj (sklearn transformer): fitted discretize class instance
            verbose (bool, optional): [description]. Defaults to True.
        """

        # Check if objects are properly fitted sklearn objects:
        # --------------------------------------------------------
        check_is_fitted(bhad_obj)
        check_is_fitted(discretize_obj)
        if verbose:
            print("--- BHAD Model Explainer ---\n")
            print("Using fitted BHAD and discretizer.")
        self.verbose = verbose
        self.avf = bhad_obj
        self.disc = discretize_obj
        assert (
            len(self.avf.numeric_features_ + self.avf.cat_features_) > 0
        ), f"\nAt least one numeric or categorical column has to be specified in {self.avf} explicitly!"

    def __del__(self) -> None:
        class_name = self.__class__.__name__

    def __repr__(self):
        return f"Explainer(bhad_obj = {self.avf}, discretize_obj = {self.disc})"

    def fit(self) -> "Explainer":
        self.feature_distr_, self.modes_, self.cdfs_ = self._calculate_references()
        return self

    def _calculate_references(self) -> Tuple[dict, dict, dict]:
        """
        Calculate marginal frequency distr. and empirical cdfs per feature,
        used in model explanation. df_orig must be the train set!
        This will be shown in the explanation as a reference why an obseravtion
        may be anomalous compared to its empirical distribution

        Input:
        ------
        df_original : dataframe incl. numeric features with original values before discretization;
                      will be used to estimate c.d.f. of continous feature
        """
        df_orig = deepcopy(self.disc.df_orig_)  # train set
        cols = df_orig.columns

        # Compute margins for each feature:
        # -------------------------------------
        feat_info, modes, cdfs = dict(), dict(), dict()
        for c in cols:
            if c in self.avf.numeric_features_:
                cdfs[c] = ECDF(
                    df_orig[c].tolist()
                )  # fit empirical cdf to the non-discretized numeric orig. values
                feat_info[c] = "not available"
                modes[c] = "not available"
            elif c in self.avf.cat_features_:
                cdfs[c] = "not available"
                val_index = self.avf.enc_.dummy_names_index[c]
                counts = pd.DataFrame(
                    self.avf.freq_[val_index],
                    index=self.avf.enc_.dummy_names_by_feat[c],
                    columns=["pmf"],
                )
                pmfs = counts / np.sum(counts["pmf"].values)  # rel. freq./estimate pmf
                feat_info[c] = pmfs  # per feature, i.e. column
                single = feat_info.get(c).pmf
                modes[c] = single.idxmax(
                    axis=0, skipna=True
                )  # take argmax to get the x.value of the mode
                # feat_info[c] = (pmfs.rank(method="max").sort_values(by=['pmf'])/pmfs.shape[0])                                # per feature, i.e. column
            else:
                raise ValueError(
                    f"Column {c} missing in provided num./cat. lists! Please check your arguments."
                )

            if isinstance(modes[c], pd._libs.interval.Interval):
                modes[c] = round(modes[c].mid, 4)
        if self.verbose:
            print(
                "Marginal distributions estimated using train set of shape {}".format(
                    df_orig.shape
                )
            )
        return feat_info, modes, cdfs

    def _format_cells(
        self, name: str, values: np.ndarray, selected: np.ndarray
    ) -> np.ndarray:
        """
        Format the explanation text of every selected cell of one feature.

        The text has the form ``"<name> (<reference>): <value>"``, where the
        reference is the cumulative percentage (numeric features) or the
        relative frequency of the level (categorical features) in the train set.

        Parameters
        ----------
        name : str
            Name of the feature.
        values : np.ndarray of shape (n,)
            Original (not binned) values of the feature, one per observation.
        selected : np.ndarray of shape (n,), dtype bool
            Observations for which text is needed; all other cells stay ``None``.

        Returns
        -------
        np.ndarray of shape (n,), dtype object
            Text per observation, ``None`` where ``selected`` is False. Numeric
            cells holding NaN (or no number) have no text and stay ``None``.
        """
        out = np.full(len(values), None, dtype=object)
        rows = np.flatnonzero(selected)
        if rows.size == 0:
            return out

        if name in self.avf.numeric_features_:
            x = pd.to_numeric(pd.Series(values[rows]), errors="coerce").to_numpy(float)
            ok = ~np.isnan(x)
            rows, x = rows[ok], x[ok]
            # Mimic round() on the scalars the values had before: numpy floats
            # round with numpy, python floats with python (differ on ties).
            cum = np.round(self.cdfs_[name](x), 3).tolist()
            vals = (
                np.round(x, 2).tolist()
                if values.dtype != object
                else [round(v, 2) for v in x.tolist()]
            )
            out[rows] = [f"{name} (Cumul.perc.: {c}): {v}" for c, v in zip(cum, vals)]
        elif name in self.avf.cat_features_:
            pmf = self.feature_distr_[name]["pmf"]
            # first match wins, as with a linear search over the levels
            pmf_by_level = dict(zip(pmf.index[::-1], pmf.to_numpy()[::-1]))
            oos_pmf = pmf_by_level.get(self.avf.enc_.oos_token_)
            levels = [str(v) for v in values[rows]]
            codes, uniques = pd.factorize(np.array(levels, dtype=object))
            texts = np.empty(len(uniques), dtype=object)
            for k, level in enumerate(uniques):
                # unseen level -> use the mass of the 'Others' category
                p = pmf_by_level.get(level, oos_pmf)
                texts[k] = f"{name} (Perc.: {round(np.float64(p), 3)}): {level}"
            out[rows] = texts[codes]
        else:
            print(name, "neither numeric nor categorical!")
        return out

    # @timer
    def get_explanation(
        self,
        thresholds: List[float] = None,
        nof_feat_expl: int = 5,
        append: bool = True,
    ) -> pd.DataFrame:
        """
        Find most infrequent feature realizations based on the BHAD output.
        Motivation: the BHAD anomaly score is simply the unweighted average of the log probabilities
        per feature level/bin (categ. + discretized numerical). Therefore the levels which lead an observation to being
        outlierish are those with (relatively) infrequent counts.

        Parameters
        ----------
        nof_feat_expl: max. number of features to report (e.g. the 5 most infrequent features per obs.)
        thresholds:    list of threshold values per feature between [0,1], referring to rel. freq.

        Returns:
        --------
        df_original: original dataset + additional column with explanations
        """
        assert hasattr(self, "feature_distr_"), "Fit explainer first!"
        df_orig = deepcopy(
            self.disc.df_orig[self.avf.df_.columns]
        )  # raw data (no preprocessing/binning) to get the original values of features (not the discretized/binned versions)
        if self.verbose:
            print(
                "Create local explanations for {} observations.".format(
                    df_orig.shape[0]
                )
            )
        if thresholds is None:
            self.expl_thresholds = [0.2] * self.avf.df_.shape[1]
        else:
            self.expl_thresholds = thresholds
            if self.verbose:
                print("Using custom thresholds.")

        nof_feat_expl = max(
            nof_feat_expl, 1
        )  # use at least one feature for explanation
        # -----------------------------
        # Use the level counts
        # based on data in predict:
        # -----------------------------
        nz_freq = self.avf.level_counts  # frequency of each obs.' level per feature
        n = nz_freq.shape[0]  # sample size current sample
        n_ = self.avf.level_counts_.shape[
            0
        ]  # sample size train set; used to convert to rel. freq.
        i = np.arange(len(nz_freq))[:, np.newaxis]  # set new x-axis
        j = np.argsort(nz_freq, axis=1)  # sort freq. per row and return indices
        nz = pd.DataFrame(
            nz_freq, columns=self.avf.df_.columns
        )  # absolute frequencies/counts
        df_relfreq = nz / n_  # relative marginal frequencies
        df_filter = np.zeros(
            list(df_relfreq.shape), dtype=bool
        )  # initialize; take only 'significantly' anomalous values
        cols = list(df_relfreq.columns)  # all column names

        # -------------------------------------------------------------
        # Compute global feature importances (from local importances)
        # -------------------------------------------------------------
        ranks = np.argsort(j, axis=1)  # array with ranks for each observ./cell
        avg_ranks = np.mean(ranks, axis=0)  # avg. rank per feature

        # List feat. in ascend. order of rel. importance
        # Note this is currently based on the actual level counts
        # and hence which dataset has been used in the predict method of BHAD
        # In case you want this only (or additionally for the train set),
        # use self.avf.level_counts_ (=fit method)
        global_feat_imp = pd.DataFrame(
            avg_ranks, index=cols, columns=["avg ranks"]
        ).sort_values(by=["avg ranks"], ascending=False)
        self.global_feat_imp = (
            global_feat_imp.max().iloc[0] - global_feat_imp + 1
        )  # Importance := max(avg(rank)) - avg(rank)

        self.global_feat_imp = (
            self.global_feat_imp / self.global_feat_imp.max().iloc[0]
        )  # scale to unit interval
        # --------------------------------------------------------------------------
        # 'Identify' outliers, with relative freq. below threshold
        # (=decision rule)
        # Note: smallest (here) 5 features do not necesserily need to have anomalous values
        # Once identified we calculate a baseline/reference for the user
        # for numeric: use the ECDF; for categorical: mode of the pmf
        # (see calculate_references() fct above)
        # --------------------------------------------------------------------------
        for z, col in enumerate(cols):

            if col in self.avf.numeric_features_:
                x = df_orig[col].tolist()
                # Check if indiv. values of feat. z are in left or right tail
                emp_ci = np.quantile(
                    x,
                    q=[self.expl_thresholds[z] / 2, 1 - self.expl_thresholds[z] / 2],
                    method="higher",
                )
                lower_point, upper_point = emp_ci[0], emp_ci[1]
                if lower_point < upper_point:
                    df_filter[:, z] = np.logical_or(x < lower_point, x > upper_point)
            else:
                # To handle distr. with few categories
                # hence levels will concentrate all freq. mass (e.g. degenerate)
                if not any(df_relfreq[col].values <= self.expl_thresholds[z]):
                    self.expl_thresholds[z] = min(
                        min(df_relfreq[col].values), 0.8
                    )  # to exclude minima = 1.0 (-> cannot be outlier!)

                df_filter[:, z] = df_relfreq[col].values <= self.expl_thresholds[z]

        # Keep, per observation, the nof_feat_expl most relevant flagged features
        # (relevance = ascending frequency, i.e. the order given by j).
        df_filter_twist = df_filter[i, j]  # sorted filter of 'relevance'
        keep_twist = df_filter_twist & (
            np.cumsum(df_filter_twist, axis=1) <= nof_feat_expl
        )
        keep = np.zeros_like(keep_twist)
        np.put_along_axis(keep, j, keep_twist, axis=1)  # back to column order

        # Format only the kept cells, one feature (column) at a time.
        cell_text = np.full((n, len(cols)), None, dtype=object)
        df_values = df_orig.values
        for z, col in enumerate(cols):
            cell_text[:, z] = self._format_cells(col, df_values[:, z], keep[:, z])
        text_twist = cell_text[i, j]  # sorted like the features

        explanation = np.full(n, None, dtype=object)
        has_text = keep_twist.any(axis=1).tolist()
        for obs in tqdm(range(n)):
            if not has_text[obs]:
                continue
            parts = [t for t in text_twist[obs, keep_twist[obs]] if t is not None]
            if parts:
                explanation[obs] = "\n".join(parts)
        # object dtype keeps None for "no explanation" (pandas 3 would infer str and NaN)
        df_orig["explanation"] = pd.Series(
            explanation, index=df_orig.index, dtype=object
        )
        if append:
            return df_orig
        else:
            return df_orig["explanation"]
