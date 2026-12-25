"""sklearn-compatible wrapper around statsmodels OLS."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils._tags import RegressorTags
from sklearn.utils.validation import check_is_fitted


def _as_frame(features):
    if isinstance(features, pd.DataFrame):
        return features.copy()
    array = np.asarray(features, dtype=float)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    columns = [f"x{i}" for i in range(array.shape[1])]
    return pd.DataFrame(array, columns=columns)


class OLSRegressor(BaseEstimator, RegressorMixin):
    """Wrap sm.OLS and optionally model log(price) with a smearing correction."""

    def __init__(self, log_target=False, cov_type="nonrobust"):
        self.log_target = log_target
        self.cov_type = cov_type

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "regressor"
        tags.regressor_tags = RegressorTags()
        tags.target_tags.required = True
        return tags

    def fit(self, X, y):
        features = _as_frame(X)
        target = np.asarray(y, dtype=float)
        if self.log_target:
            if np.any(target <= 0):
                raise ValueError("log(price) requires strictly positive prices")
            modelled_target = np.log(target)
        else:
            modelled_target = target

        design = sm.add_constant(features, has_constant="add")
        fitted = sm.OLS(modelled_target, design).fit()
        self.unrobust_results_ = fitted
        if self.cov_type != "nonrobust":
            self.results_ = sm.OLS(modelled_target, design).fit(cov_type=self.cov_type)
        else:
            self.results_ = fitted
        self.feature_names_in_ = np.asarray(list(features.columns), dtype=object)
        self.design_columns_ = list(design.columns)
        self.n_features_in_ = features.shape[1]
        residuals = modelled_target - np.asarray(fitted.fittedvalues, dtype=float)
        if self.log_target:
            self.smearing_factor_ = float(np.mean(np.exp(residuals)))
        else:
            self.smearing_factor_ = 1.0
        self.fitted_design_ = design
        self.modelled_target_ = modelled_target
        return self

    def _design(self, X):
        check_is_fitted(self, "results_")
        features = _as_frame(X)
        features = features.reindex(columns=list(self.feature_names_in_), fill_value=0.0)
        return sm.add_constant(features, has_constant="add")

    def predict(self, X):
        design = self._design(X)
        modelled = np.asarray(self.results_.predict(design), dtype=float)
        if self.log_target:
            return np.exp(modelled) * self.smearing_factor_
        return modelled

    def prediction_interval(self, X, alpha=0.05):
        """Return mean prediction and 95% interval on the modelled scale, then price."""
        design = self._design(X)
        prediction = self.unrobust_results_.get_prediction(design)
        summary = prediction.summary_frame(alpha=alpha)
        mean_modelled = np.asarray(summary["mean"], dtype=float)
        lower_modelled = np.asarray(summary["obs_ci_lower"], dtype=float)
        upper_modelled = np.asarray(summary["obs_ci_upper"], dtype=float)
        if self.log_target:
            mean_price = np.exp(mean_modelled) * self.smearing_factor_
            lower_price = np.exp(lower_modelled) * self.smearing_factor_
            upper_price = np.exp(upper_modelled) * self.smearing_factor_
        else:
            mean_price = mean_modelled
            lower_price = lower_modelled
            upper_price = upper_modelled
        return pd.DataFrame(
            {
                "prediction": mean_price,
                "pi_lower": lower_price,
                "pi_upper": upper_price,
            }
        )


def coefficient_table(results):
    """Build a readable coefficient table from a fitted statsmodels result."""
    conf = np.asarray(results.conf_int(), dtype=float)
    table = pd.DataFrame(
        {
            "feature": list(results.model.exog_names),
            "coefficient": np.asarray(results.params, dtype=float),
            "std_err": np.asarray(results.bse, dtype=float),
            "t": np.asarray(results.tvalues, dtype=float),
            "p_value": np.asarray(results.pvalues, dtype=float),
            "ci_lower": conf[:, 0],
            "ci_upper": conf[:, 1],
        }
    )
    return table


def model_fit_stats(results):
    """Collect F-test, adjusted R2, AIC and BIC."""
    return {
        "f_statistic": float(results.fvalue),
        "f_p_value": float(results.f_pvalue),
        "adjusted_r2": float(results.rsquared_adj),
        "r2": float(results.rsquared),
        "aic": float(results.aic),
        "bic": float(results.bic),
        "nobs": int(results.nobs),
        "df_model": float(results.df_model),
        "df_resid": float(results.df_resid),
    }
