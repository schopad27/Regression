"""OLS assumption checks and model-comparison hypothesis tests."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera

ALPHA = 0.05


def decision(p_value, alpha=ALPHA):
    """Reject H0 only when the p-value is below alpha."""
    if p_value < alpha:
        return "reject H0"
    return "do not reject H0"


def format_test(name, h0, statistic, p_value, extra=None, alpha=ALPHA):
    """Format H0, statistic, p-value and decision in one block."""
    lines = [
        f"{name}",
        f"  H0: {h0}",
        f"  statistic: {statistic}",
        f"  p-value: {p_value}",
        f"  decision (alpha={alpha}): {decision(p_value, alpha=alpha)}",
        "  note: not rejecting H0 does not mean H0 is true",
    ]
    if extra:
        lines.append(f"  extra: {extra}")
    return "\n".join(lines)


def nadeau_bengio_corrected_t_test(differences, n_train, n_test):
    """Corrected resampled t-test on paired fold RMSE differences.

    Variance is multiplied by (1/J + n_test/n_train). A negative mean
    difference means the first model has lower RMSE than the second.
    """
    diffs = np.asarray(differences, dtype=float)
    n_folds = len(diffs)
    mean_diff = float(np.mean(diffs))
    if n_folds < 2:
        return {
            "mean_diff": mean_diff,
            "t_statistic": np.nan,
            "p_value": np.nan,
            "df": n_folds - 1,
        }
    variance = float(np.var(diffs, ddof=1))
    correction = (1.0 / n_folds) + (float(n_test) / float(n_train))
    standard_error = np.sqrt(correction * variance)
    if standard_error == 0:
        t_statistic = 0.0 if mean_diff == 0 else np.copysign(np.inf, mean_diff)
        p_value = 1.0 if mean_diff == 0 else 0.0
    else:
        t_statistic = mean_diff / standard_error
        p_value = float(2.0 * stats.t.sf(np.abs(t_statistic), df=n_folds - 1))
    return {
        "mean_diff": mean_diff,
        "t_statistic": float(t_statistic),
        "p_value": p_value,
        "df": n_folds - 1,
        "n_folds": n_folds,
        "correction": correction,
    }


def holm_adjust(p_values):
    """Holm-adjust a family of p-values."""
    p_values = np.asarray(p_values, dtype=float)
    if p_values.size == 0:
        return np.array([]), np.array([], dtype=bool)
    reject, adjusted, _, _ = multipletests(p_values, method="holm")
    return adjusted, reject


def bias_t_test(residuals):
    """One-sample t-test that out-of-fold residuals have mean zero."""
    residuals = np.asarray(residuals, dtype=float)
    statistic, p_value = stats.ttest_1samp(residuals, popmean=0.0)
    return {
        "mean_residual": float(np.mean(residuals)),
        "t_statistic": float(statistic),
        "p_value": float(p_value),
        "n": int(len(residuals)),
    }


def run_ols_assumption_tests(results, output_dir, prefix="ols"):
    """Run linearity, variance, normality, VIF and Cook checks on training OLS."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fitted = results
    exog = np.asarray(fitted.model.exog, dtype=float)
    resid = np.asarray(fitted.resid, dtype=float)
    n_obs = int(fitted.nobs)

    reset = linear_reset(fitted, power=2, use_f=True)
    reset_stat = float(np.asarray(reset.statistic).reshape(-1)[0])
    reset_p = float(np.asarray(reset.pvalue).reshape(-1)[0])

    bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(resid, exog)
    jb_stat, jb_p, skew, kurtosis = jarque_bera(resid)

    vif_rows = []
    names = list(fitted.model.exog_names)
    for index, name in enumerate(names):
        vif_value = float(variance_inflation_factor(exog, index))
        vif_rows.append(
            {
                "feature": name,
                "vif": vif_value,
                "flag_vif_gt_5": bool(vif_value > 5 and name != "const"),
            }
        )
    vif_table = pd.DataFrame(vif_rows)
    vif_table.to_csv(output_dir / f"{prefix}_vif.csv", index=False)

    influence = OLSInfluence(fitted)
    cooks = np.asarray(influence.cooks_distance[0], dtype=float)
    cooks_threshold = 4.0 / n_obs
    cooks_table = pd.DataFrame(
        {
            "row": np.arange(n_obs),
            "cooks_distance": cooks,
            "flag_gt_4_over_n": cooks > cooks_threshold,
        }
    )
    cooks_table.to_csv(output_dir / f"{prefix}_cooks_distance.csv", index=False)

    fig = sm.graphics.qqplot(resid, line="s")
    plt.title(f"{prefix} residual Q-Q plot")
    fig.savefig(output_dir / f"{prefix}_qq.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    blocks = [
        format_test(
            "Linearity (Ramsey RESET)",
            "the linear specification is adequate (no omitted nonlinear terms)",
            reset_stat,
            reset_p,
        ),
        format_test(
            "Constant variance (Breusch-Pagan LM)",
            "residual variance is constant",
            float(bp_lm),
            float(bp_lm_p),
            extra=f"F statistic={float(bp_f)}, F p-value={float(bp_f_p)}",
        ),
        format_test(
            "Normal residuals (Jarque-Bera)",
            "residuals are normally distributed",
            float(jb_stat),
            float(jb_p),
            extra=f"skew={float(skew)}, kurtosis={float(kurtosis)}",
        ),
        "Multicollinearity (VIF)",
        "  H0: not a formal hypothesis test; VIF > 5 is flagged",
        f"  flagged features: {vif_table.loc[vif_table['flag_vif_gt_5'], 'feature'].tolist()}",
        "Influence (Cook's distance)",
        f"  H0: not a formal hypothesis test; flag Cook's distance > 4/n = {cooks_threshold}",
        f"  flagged rows: {int(cooks_table['flag_gt_4_over_n'].sum())} of {n_obs}",
        f"  max Cook's distance: {float(np.max(cooks))}",
        "  note: features and rows are not dropped automatically",
    ]
    report = "\n".join(blocks) + "\n"
    (output_dir / f"{prefix}_assumption_tests.txt").write_text(report, encoding="utf-8")
    heteroskedastic = float(bp_lm_p) < ALPHA
    return {
        "reset_statistic": reset_stat,
        "reset_p_value": reset_p,
        "bp_lm": float(bp_lm),
        "bp_lm_p_value": float(bp_lm_p),
        "jb_statistic": float(jb_stat),
        "jb_p_value": float(jb_p),
        "vif_table": vif_table,
        "cooks_flagged": int(cooks_table["flag_gt_4_over_n"].sum()),
        "cooks_threshold": cooks_threshold,
        "heteroskedastic": heteroskedastic,
        "report": report,
    }


def write_regression_hypothesis_report(
    output_dir,
    fit_stats,
    coefficients,
    assumptions,
    log_target,
    hc3_coefficients=None,
):
    """Write one report covering OLS fit tests and regression assumption checks."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    inference = hc3_coefficients if hc3_coefficients is not None else coefficients
    inference_label = "HC3 robust standard errors" if hc3_coefficients is not None else "classical OLS standard errors"
    target_label = "log(price)" if log_target else "price"

    lines = [
        "House price regression hypothesis-testing report",
        f"Target specification: {target_label}",
        f"Inference used for coefficients: {inference_label}",
        "Alpha: 0.05",
        "Training data only. Not rejecting H0 does not mean H0 is true.",
        "",
        format_test(
            "Overall regression (F-test)",
            "all slope coefficients are zero",
            fit_stats["f_statistic"],
            fit_stats["f_p_value"],
            extra=(
                f"adjusted R2={fit_stats['adjusted_r2']}, "
                f"AIC={fit_stats['aic']}, BIC={fit_stats['bic']}"
            ),
        ),
        "",
        "Coefficient t-tests",
        "  H0 for each feature: the coefficient is zero",
    ]
    for row in inference.itertuples(index=False):
        lines.append(
            f"  {row.feature}: coef={row.coefficient:.6g}, se={row.std_err:.6g}, "
            f"t={row.t:.4g}, p={row.p_value:.4g}, "
            f"95% CI=({row.ci_lower:.6g}, {row.ci_upper:.6g}), "
            f"decision={decision(row.p_value)}"
        )

    lines.extend(
        [
            "",
            assumptions["report"].rstrip(),
            "",
            "Plain-English summary",
            (
                "  The overall F-test "
                + (
                    "rejects the hypothesis that all slopes are zero, so the predictors jointly explain price."
                    if fit_stats["f_p_value"] < ALPHA
                    else "does not reject the hypothesis that all slopes are zero."
                )
            ),
            (
                "  RESET "
                + (
                    "rejects linearity, so omitted nonlinear terms may remain."
                    if assumptions["reset_p_value"] < ALPHA
                    else "does not reject linearity of the fitted specification."
                )
            ),
            (
                "  Breusch-Pagan "
                + (
                    "rejects constant variance; HC3 coefficient results are reported."
                    if assumptions["heteroskedastic"]
                    else "does not reject constant residual variance."
                )
            ),
            (
                "  Jarque-Bera "
                + (
                    "rejects normal residuals."
                    if assumptions["jb_p_value"] < ALPHA
                    else "does not reject normal residuals."
                )
            ),
            (
                "  VIF flagged features: "
                + str(assumptions["vif_table"].loc[assumptions["vif_table"]["flag_vif_gt_5"], "feature"].tolist())
            ),
            (
                f"  Cook's distance flagged {assumptions['cooks_flagged']} training rows. "
                "No features or rows were dropped automatically."
            ),
        ]
    )
    report = "\n".join(lines) + "\n"
    report_path = output_dir / "regression_hypothesis_report.txt"
    report_path.write_text(report, encoding="utf-8")
    return report
