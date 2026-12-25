"""Cross-validate candidate models on training data and keep a shortlist."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR

from src.data_preparation import build_preprocessor, split_xy
from src.hypothesis_tests import (
    ALPHA,
    bias_t_test,
    format_test,
    holm_adjust,
    nadeau_bengio_corrected_t_test,
)
from src.ols_model import OLSRegressor

OUTPUT_DIR = Path("outputs/model_shortlist")
RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = int(os.environ.get("CV_N_REPEATS", "10"))
KEEP_OTHER_MODELS = 3


def make_pipeline(estimator, scale=True, for_ols=False):
    """Wrap an estimator in the unfitted preprocessor pipeline."""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(scale=scale, for_ols=for_ols)),
            ("model", estimator),
        ]
    )


def candidate_models():
    """Return Dummy, OLS and the required ML candidates."""
    return {
        "Dummy": make_pipeline(DummyRegressor(strategy="median"), scale=True, for_ols=False),
        "OLS": make_pipeline(OLSRegressor(log_target=False), scale=False, for_ols=True),
        "Ridge": make_pipeline(Ridge(random_state=RANDOM_STATE), scale=True),
        "Lasso": make_pipeline(Lasso(random_state=RANDOM_STATE, max_iter=20000), scale=True),
        "ElasticNet": make_pipeline(
            ElasticNet(random_state=RANDOM_STATE, max_iter=20000),
            scale=True,
        ),
        "KNN": make_pipeline(KNeighborsRegressor(), scale=True),
        "SVR": make_pipeline(SVR(), scale=True),
        "RandomForest": make_pipeline(
            RandomForestRegressor(random_state=RANDOM_STATE),
            scale=True,
        ),
        "ExtraTrees": make_pipeline(
            ExtraTreesRegressor(random_state=RANDOM_STATE),
            scale=True,
        ),
        "GradientBoosting": make_pipeline(
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            scale=True,
        ),
        "HistGradientBoosting": make_pipeline(
            HistGradientBoostingRegressor(random_state=RANDOM_STATE),
            scale=True,
        ),
    }


def repeated_cv():
    """Shared RepeatedKFold splits for every model."""
    return RepeatedKFold(
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
    )


def _score_fold(y_true, y_pred):
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def cross_validate_models(x_train, y_train, models, cv):
    """Score every model on the same repeated folds."""
    splits = list(cv.split(x_train, y_train))
    n_train = len(splits[0][0])
    n_test = len(splits[0][1])
    fold_scores = {name: {"rmse": [], "mae": [], "r2": []} for name in models}
    for train_idx, test_idx in splits:
        x_fold_train = x_train.iloc[train_idx]
        y_fold_train = y_train.iloc[train_idx]
        x_fold_test = x_train.iloc[test_idx]
        y_fold_test = y_train.iloc[test_idx]
        for name, estimator in models.items():
            fitted = clone(estimator)
            fitted.fit(x_fold_train, y_fold_train)
            predictions = fitted.predict(x_fold_test)
            scores = _score_fold(y_fold_test, predictions)
            for metric, value in scores.items():
                fold_scores[name][metric].append(value)
    return fold_scores, n_train, n_test


def out_of_fold_residuals(x_train, y_train, estimator):
    """One prediction per training row from a single shuffled 5-fold run."""
    splitter = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    predictions = np.zeros(len(y_train), dtype=float)
    for train_idx, test_idx in splitter.split(x_train, y_train):
        fitted = clone(estimator)
        fitted.fit(x_train.iloc[train_idx], y_train.iloc[train_idx])
        predictions[test_idx] = fitted.predict(x_train.iloc[test_idx])
    residuals = y_train.to_numpy(dtype=float) - predictions
    return residuals


def compare_models(fold_scores, n_train, n_test, residuals_by_model):
    """Compare each model with OLS and Dummy, then Holm-correct p-values."""
    names = list(fold_scores)
    comparison_rows = []
    raw_p_values = []
    for name in names:
        vs_ols = nadeau_bengio_corrected_t_test(
            np.asarray(fold_scores[name]["rmse"]) - np.asarray(fold_scores["OLS"]["rmse"]),
            n_train=n_train,
            n_test=n_test,
        )
        vs_dummy = nadeau_bengio_corrected_t_test(
            np.asarray(fold_scores[name]["rmse"]) - np.asarray(fold_scores["Dummy"]["rmse"]),
            n_train=n_train,
            n_test=n_test,
        )
        comparison_rows.append({"model": name, "vs_ols": vs_ols, "vs_dummy": vs_dummy})
        raw_p_values.extend([vs_ols["p_value"], vs_dummy["p_value"]])

    holm_p, holm_reject = holm_adjust(raw_p_values)
    bias_rows = []
    bias_p_values = []
    for name in names:
        bias = bias_t_test(residuals_by_model[name])
        bias_rows.append(bias)
        bias_p_values.append(bias["p_value"])
    bias_holm, bias_reject = holm_adjust(bias_p_values)

    records = []
    report_blocks = []
    holm_index = 0
    for row_index, name in enumerate(names):
        vs_ols = comparison_rows[row_index]["vs_ols"]
        vs_dummy = comparison_rows[row_index]["vs_dummy"]
        p_ols_holm = float(holm_p[holm_index])
        reject_ols = bool(holm_reject[holm_index])
        holm_index += 1
        p_dummy_holm = float(holm_p[holm_index])
        reject_dummy = bool(holm_reject[holm_index])
        holm_index += 1
        rmse_values = np.asarray(fold_scores[name]["rmse"], dtype=float)
        records.append(
            {
                "model": name,
                "rmse_mean": float(np.mean(rmse_values)),
                "rmse_std": float(np.std(rmse_values, ddof=1)),
                "mae_mean": float(np.mean(fold_scores[name]["mae"])),
                "mae_std": float(np.std(fold_scores[name]["mae"], ddof=1)),
                "r2_mean": float(np.mean(fold_scores[name]["r2"])),
                "r2_std": float(np.std(fold_scores[name]["r2"], ddof=1)),
                "p_vs_ols_raw": vs_ols["p_value"],
                "p_vs_ols_holm": p_ols_holm,
                "t_vs_ols": vs_ols["t_statistic"],
                "mean_rmse_diff_vs_ols": vs_ols["mean_diff"],
                "p_vs_dummy_raw": vs_dummy["p_value"],
                "p_vs_dummy_holm": p_dummy_holm,
                "t_vs_dummy": vs_dummy["t_statistic"],
                "mean_rmse_diff_vs_dummy": vs_dummy["mean_diff"],
                "bias_mean_residual": bias_rows[row_index]["mean_residual"],
                "bias_t": bias_rows[row_index]["t_statistic"],
                "bias_p_raw": bias_rows[row_index]["p_value"],
                "bias_p_holm": float(bias_holm[row_index]),
            }
        )
        report_blocks.append(
            format_test(
                f"{name} vs OLS (Nadeau-Bengio corrected t-test on fold RMSE)",
                "mean fold RMSE difference vs OLS is zero",
                vs_ols["t_statistic"],
                vs_ols["p_value"],
                extra=(
                    f"Holm p={p_ols_holm}, Holm reject={reject_ols}, "
                    f"mean RMSE diff={vs_ols['mean_diff']}"
                ),
            )
        )
        report_blocks.append(
            format_test(
                f"{name} vs Dummy (Nadeau-Bengio corrected t-test on fold RMSE)",
                "mean fold RMSE difference vs Dummy is zero",
                vs_dummy["t_statistic"],
                vs_dummy["p_value"],
                extra=(
                    f"Holm p={p_dummy_holm}, Holm reject={reject_dummy}, "
                    f"mean RMSE diff={vs_dummy['mean_diff']}"
                ),
            )
        )
        report_blocks.append(
            format_test(
                f"{name} bias (one-sample t-test on 5-fold OOF residuals)",
                "mean out-of-fold residual is zero",
                bias_rows[row_index]["t_statistic"],
                bias_rows[row_index]["p_value"],
                extra=(
                    f"Holm p={float(bias_holm[row_index])}, "
                    f"Holm reject={bool(bias_reject[row_index])}, "
                    f"mean residual={bias_rows[row_index]['mean_residual']}"
                ),
            )
        )
    results = pd.DataFrame(records).sort_values("rmse_mean").reset_index(drop=True)
    return results, "\n\n".join(report_blocks) + "\n"


def choose_shortlist(results):
    """Keep OLS plus the best three other non-dummy models by RMSE."""
    others = results.loc[~results["model"].isin(["Dummy", "OLS"])].sort_values("rmse_mean")
    kept = ["OLS"] + others["model"].head(KEEP_OTHER_MODELS).tolist()
    return kept


def run_shortlist(train_df, output_dir=OUTPUT_DIR):
    """Cross-validate candidates on train only and write shortlist outputs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    x_train, y_train = split_xy(train_df)
    models = candidate_models()
    fold_scores, n_train, n_test = cross_validate_models(
        x_train,
        y_train,
        models,
        repeated_cv(),
    )
    residuals_by_model = {
        name: out_of_fold_residuals(x_train, y_train, estimator)
        for name, estimator in models.items()
    }
    results, report = compare_models(fold_scores, n_train, n_test, residuals_by_model)
    results.to_csv(output_dir / "cv_results.csv", index=False)
    (output_dir / "hypothesis_tests.txt").write_text(report, encoding="utf-8")
    shortlist = choose_shortlist(results)
    payload = {
        "shortlist": shortlist,
        "n_splits": N_SPLITS,
        "n_repeats": N_REPEATS,
        "alpha": ALPHA,
        "reference": "OLS",
    }
    (output_dir / "shortlist.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return results, shortlist
