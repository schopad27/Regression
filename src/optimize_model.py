"""Tune shortlisted models, compare with OLS, evaluate once, and save."""

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
    VotingRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, RandomizedSearchCV, RepeatedKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

from src.data_preparation import build_preprocessor, split_xy, transform_to_frame
from src.hypothesis_tests import (
    ALPHA,
    format_test,
    holm_adjust,
    nadeau_bengio_corrected_t_test,
    run_ols_assumption_tests,
    write_regression_hypothesis_report,
)
from src.ols_model import OLSRegressor, coefficient_table, model_fit_stats
from src.shortlist import make_pipeline

OUTPUT_DIR = Path("outputs/optimize_model")
SHORTLIST_PATH = Path("outputs/model_shortlist/shortlist.json")
RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = int(os.environ.get("CV_N_REPEATS", "10"))
SEARCH_N_ITER = int(os.environ.get("SEARCH_N_ITER", "20"))
INNER_CV_SPLITS = int(os.environ.get("INNER_CV_SPLITS", "3"))
MODEL_PATH = OUTPUT_DIR / "final_model.joblib"
METADATA_PATH = OUTPUT_DIR / "final_model_metadata.json"


def inner_cv():
    return KFold(n_splits=INNER_CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)


def outer_cv():
    return RepeatedKFold(
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
    )


def search_spaces():
    """Hyperparameter distributions for shortlisted ML models."""
    return {
        "Ridge": {"model__alpha": loguniform(1e1, 1e6)},
        "Lasso": {"model__alpha": loguniform(1e1, 1e6)},
        "ElasticNet": {
            "model__alpha": loguniform(1e1, 1e6),
            "model__l1_ratio": uniform(0.05, 0.9),
        },
        "KNN": {
            "model__n_neighbors": randint(3, 25),
            "model__weights": ["uniform", "distance"],
        },
        "SVR": {
            "model__C": loguniform(1e3, 1e7),
            "model__epsilon": loguniform(1e4, 1e6),
            "model__gamma": ["scale", "auto"],
        },
        "RandomForest": {
            "model__n_estimators": randint(100, 400),
            "model__max_depth": [None, 4, 8, 12, 16],
            "model__min_samples_leaf": randint(1, 8),
        },
        "ExtraTrees": {
            "model__n_estimators": randint(100, 400),
            "model__max_depth": [None, 4, 8, 12, 16],
            "model__min_samples_leaf": randint(1, 8),
        },
        "GradientBoosting": {
            "model__n_estimators": randint(80, 300),
            "model__learning_rate": loguniform(0.01, 0.2),
            "model__max_depth": randint(2, 5),
        },
        "HistGradientBoosting": {
            "model__max_iter": randint(80, 300),
            "model__learning_rate": loguniform(0.01, 0.2),
            "model__max_depth": [None, 3, 5, 8],
        },
    }


def base_ml_estimators():
    return {
        "Ridge": Ridge(random_state=RANDOM_STATE),
        "Lasso": Lasso(random_state=RANDOM_STATE, max_iter=20000),
        "ElasticNet": ElasticNet(random_state=RANDOM_STATE, max_iter=20000),
        "KNN": KNeighborsRegressor(),
        "SVR": SVR(),
        "RandomForest": RandomForestRegressor(random_state=RANDOM_STATE),
        "ExtraTrees": ExtraTreesRegressor(random_state=RANDOM_STATE),
        "GradientBoosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
    }


def ols_pipeline(log_target=False, cov_type="nonrobust"):
    return make_pipeline(
        OLSRegressor(log_target=log_target, cov_type=cov_type),
        scale=False,
        for_ols=True,
    )


def tune_ml_model(name, x_train, y_train):
    """RandomizedSearchCV on the provided training rows only."""
    pipeline = make_pipeline(base_ml_estimators()[name], scale=True, for_ols=False)
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=search_spaces()[name],
        n_iter=SEARCH_N_ITER,
        scoring="neg_root_mean_squared_error",
        cv=inner_cv(),
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
    )
    search.fit(x_train, y_train)
    return search.best_estimator_, search.best_params_, float(-search.best_score_)


def fit_ols_pair(x_train, y_train):
    price_model = ols_pipeline(log_target=False)
    log_model = ols_pipeline(log_target=True)
    price_model.fit(x_train, y_train)
    log_model.fit(x_train, y_train)
    return price_model, log_model


def build_ensembles(fitted_members):
    """Voting and stacking ensembles that include OLS as a member."""
    estimators = list(fitted_members.items())
    voting = VotingRegressor(estimators=estimators)
    stacking = StackingRegressor(
        estimators=estimators,
        final_estimator=Ridge(random_state=RANDOM_STATE),
        cv=inner_cv(),
    )
    return voting, stacking


def _rmse(y_true, y_pred):
    return float(root_mean_squared_error(y_true, y_pred))


def nested_cv_scores(x_train, y_train, ml_names):
    """Tune inside each outer training fold and score the outer test fold."""
    splits = list(outer_cv().split(x_train, y_train))
    n_train = len(splits[0][0])
    n_test = len(splits[0][1])
    candidate_names = ["OLS_price", "OLS_log"] + list(ml_names) + ["Voting", "Stacking"]
    fold_rmse = {name: [] for name in candidate_names}

    for fold_number, (train_idx, test_idx) in enumerate(splits, start=1):
        x_outer_train = x_train.iloc[train_idx]
        y_outer_train = y_train.iloc[train_idx]
        x_outer_test = x_train.iloc[test_idx]
        y_outer_test = y_train.iloc[test_idx]

        ols_price, ols_log = fit_ols_pair(x_outer_train, y_outer_train)
        fold_rmse["OLS_price"].append(_rmse(y_outer_test, ols_price.predict(x_outer_test)))
        fold_rmse["OLS_log"].append(_rmse(y_outer_test, ols_log.predict(x_outer_test)))

        tuned = {}
        for name in ml_names:
            best_estimator, _, _ = tune_ml_model(name, x_outer_train, y_outer_train)
            tuned[name] = best_estimator
            fold_rmse[name].append(_rmse(y_outer_test, best_estimator.predict(x_outer_test)))

        members = {"OLS": ols_price}
        members.update(tuned)
        voting, stacking = build_ensembles(members)
        voting.fit(x_outer_train, y_outer_train)
        stacking.fit(x_outer_train, y_outer_train)
        fold_rmse["Voting"].append(_rmse(y_outer_test, voting.predict(x_outer_test)))
        fold_rmse["Stacking"].append(_rmse(y_outer_test, stacking.predict(x_outer_test)))
        print(f"nested CV fold {fold_number}/{len(splits)} complete")

    return fold_rmse, n_train, n_test


def choose_ols_spec(fold_rmse):
    """Pick the OLS target specification with lower mean outer RMSE."""
    price_rmse = float(np.mean(fold_rmse["OLS_price"]))
    log_rmse = float(np.mean(fold_rmse["OLS_log"]))
    if log_rmse < price_rmse:
        return "OLS_log", True
    return "OLS_price", False


def select_winner(fold_rmse, ols_name, n_train, n_test):
    """Pick lowest CV RMSE unless it is not significantly better than OLS."""
    other_names = [name for name in fold_rmse if name not in {"OLS_price", "OLS_log"}]
    candidate_names = ["OLS_price", "OLS_log"] + other_names
    mean_rmse = {name: float(np.mean(fold_rmse[name])) for name in candidate_names}
    ranked = sorted(mean_rmse, key=mean_rmse.get)
    best_name = ranked[0]

    comparison_rows = []
    raw_p = []
    ols_scores = np.asarray(fold_rmse[ols_name], dtype=float)
    for name in candidate_names:
        test = nadeau_bengio_corrected_t_test(
            np.asarray(fold_rmse[name], dtype=float) - ols_scores,
            n_train=n_train,
            n_test=n_test,
        )
        comparison_rows.append((name, test))
        raw_p.append(test["p_value"])
    holm_p, holm_reject = holm_adjust(raw_p)

    table_rows = []
    report_blocks = []
    holm_lookup = {}
    for index, (name, test) in enumerate(comparison_rows):
        holm_lookup[name] = {
            "p_holm": float(holm_p[index]),
            "reject": bool(holm_reject[index]),
            "p_raw": test["p_value"],
            "t": test["t_statistic"],
            "mean_diff": test["mean_diff"],
        }
        table_rows.append(
            {
                "model": name,
                "rmse_mean": mean_rmse[name],
                "rmse_std": float(np.std(fold_rmse[name], ddof=1)),
                "p_vs_ols_raw": test["p_value"],
                "p_vs_ols_holm": float(holm_p[index]),
                "t_vs_ols": test["t_statistic"],
                "mean_rmse_diff_vs_ols": test["mean_diff"],
            }
        )
        report_blocks.append(
            format_test(
                f"{name} vs {ols_name} (nested CV, Nadeau-Bengio)",
                "mean outer-fold RMSE difference vs OLS is zero",
                test["t_statistic"],
                test["p_value"],
                extra=(
                    f"Holm p={float(holm_p[index])}, "
                    f"Holm reject={bool(holm_reject[index])}, "
                    f"mean RMSE diff={test['mean_diff']}"
                ),
            )
        )

    selected = best_name
    reason = f"{best_name} has the lowest nested CV RMSE"
    if best_name in {"OLS_price", "OLS_log"}:
        selected = ols_name
        reason = f"{selected} has the lowest nested CV RMSE"
    else:
        holm_vs_ols = holm_lookup[best_name]["p_holm"]
        better = mean_rmse[best_name] < mean_rmse[ols_name]
        significant = holm_vs_ols < ALPHA and better
        if not significant:
            selected = ols_name
            reason = (
                f"{best_name} has the lowest nested CV RMSE but is not significantly "
                f"better than OLS after Holm correction (p={holm_vs_ols}); pick OLS"
            )
        else:
            reason = (
                f"{best_name} has the lowest nested CV RMSE and is significantly "
                f"better than OLS after Holm correction (p={holm_vs_ols})"
            )
    table = pd.DataFrame(table_rows).sort_values("rmse_mean").reset_index(drop=True)
    return selected, reason, table, "\n\n".join(report_blocks) + "\n", holm_lookup


def fit_full_ols_reports(x_train, y_train, output_dir, log_target):
    """Always save OLS summary, coefficients and assumption tests."""
    preprocessor = build_preprocessor(scale=False, for_ols=True)
    preprocessor.fit(x_train, y_train)
    transformed = transform_to_frame(preprocessor, x_train)
    wrapper = OLSRegressor(log_target=log_target, cov_type="nonrobust")
    wrapper.fit(transformed, y_train)
    results = wrapper.unrobust_results_
    summary_text = results.summary().as_text()
    (output_dir / "ols_summary.txt").write_text(summary_text, encoding="utf-8")

    coefs = coefficient_table(results)
    coefs.to_csv(output_dir / "ols_coefficients.csv", index=False)
    fit_stats = model_fit_stats(results)
    pd.Series(fit_stats).to_csv(output_dir / "ols_fit_stats.csv", header=["value"])

    assumptions = run_ols_assumption_tests(
        results,
        output_dir=output_dir,
        prefix="ols_log" if log_target else "ols_price",
    )
    hc3_table = None
    if assumptions["heteroskedastic"]:
        hc3_wrapper = OLSRegressor(log_target=log_target, cov_type="HC3")
        hc3_wrapper.fit(transformed, y_train)
        hc3_table = coefficient_table(hc3_wrapper.results_)
        hc3_table.to_csv(output_dir / "ols_coefficients_hc3.csv", index=False)
        (output_dir / "ols_summary_hc3.txt").write_text(
            hc3_wrapper.results_.summary().as_text(),
            encoding="utf-8",
        )
    hypothesis_report = write_regression_hypothesis_report(
        output_dir=output_dir,
        fit_stats=fit_stats,
        coefficients=coefs,
        assumptions=assumptions,
        log_target=log_target,
        hc3_coefficients=hc3_table,
    )
    return {
        "preprocessor": preprocessor,
        "wrapper": wrapper,
        "results": results,
        "coefficients": coefs,
        "fit_stats": fit_stats,
        "assumptions": assumptions,
        "hc3_coefficients": hc3_table,
        "hypothesis_report": hypothesis_report,
        "transformed": transformed,
    }


def refit_winner(selected, ols_log, ml_names, x_train, y_train):
    """Tune on the full training set and refit the selected model."""
    ols_price, ols_log_model = fit_ols_pair(x_train, y_train)
    ols_model = ols_log_model if ols_log else ols_price
    tuned = {}
    best_params = {}
    for name in ml_names:
        estimator, params, _ = tune_ml_model(name, x_train, y_train)
        tuned[name] = estimator
        best_params[name] = params

    if selected == "OLS_price":
        return ols_price, {"ols_log_target": False}, ols_price, ols_log_model, tuned
    if selected == "OLS_log":
        return ols_log_model, {"ols_log_target": True}, ols_price, ols_log_model, tuned
    if selected in tuned:
        return tuned[selected], {"best_params": best_params[selected]}, ols_price, ols_log_model, tuned

    members = {"OLS": ols_model}
    members.update(tuned)
    voting, stacking = build_ensembles(members)
    if selected == "Voting":
        voting.fit(x_train, y_train)
        return voting, {"members": list(members)}, ols_price, ols_log_model, tuned
    stacking.fit(x_train, y_train)
    return stacking, {"members": list(members)}, ols_price, ols_log_model, tuned


def evaluate_test(winner, ols_model, x_test, y_test, output_dir):
    """Score the winner once on the held-out test set."""
    winner_pred = winner.predict(x_test)
    ols_pred = ols_model.predict(x_test)
    metrics = {
        "rmse": float(root_mean_squared_error(y_test, winner_pred)),
        "mae": float(mean_absolute_error(y_test, winner_pred)),
        "r2": float(r2_score(y_test, winner_pred)),
        "ols_rmse": float(root_mean_squared_error(y_test, ols_pred)),
        "ols_mae": float(mean_absolute_error(y_test, ols_pred)),
        "ols_r2": float(r2_score(y_test, ols_pred)),
    }
    winner_abs = np.abs(y_test.to_numpy(dtype=float) - winner_pred)
    ols_abs = np.abs(y_test.to_numpy(dtype=float) - ols_pred)
    if np.allclose(winner_abs, ols_abs):
        wilcoxon = {
            "statistic": np.nan,
            "p_value": np.nan,
            "note": "winner and OLS absolute errors are identical; Wilcoxon is not informative",
        }
        report = (
            "Paired Wilcoxon test on test absolute errors\n"
            "  H0: the distribution of paired absolute-error differences is symmetric about zero\n"
            "  statistic: not computed\n"
            "  p-value: not computed\n"
            "  decision: not applied because the winner is OLS\n"
            "  note: this test is reported only and is never used to reselect the model\n"
        )
    else:
        statistic, p_value = stats.wilcoxon(winner_abs, ols_abs)
        wilcoxon = {"statistic": float(statistic), "p_value": float(p_value)}
        report = format_test(
            "Paired Wilcoxon test on test absolute errors (winner vs OLS)",
            "the distribution of paired absolute-error differences is symmetric about zero",
            float(statistic),
            float(p_value),
            extra="reported only; the test set is never used to reselect the model",
        )
        report += "\n"
    predictions = pd.DataFrame(
        {
            "price": y_test.to_numpy(dtype=float),
            "winner_prediction": winner_pred,
            "ols_prediction": ols_pred,
            "winner_abs_error": winner_abs,
            "ols_abs_error": ols_abs,
        }
    )
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    pd.Series(metrics).to_csv(output_dir / "test_metrics.csv", header=["value"])
    (output_dir / "wilcoxon_test.txt").write_text(report, encoding="utf-8")
    return metrics, wilcoxon, report


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    return value


def load_shortlist(path=SHORTLIST_PATH):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    names = [name for name in payload["shortlist"] if name != "OLS"]
    return names


def run_optimize(train_df, test_df, output_dir=OUTPUT_DIR):
    """Tune, select, evaluate once, and persist the final model plus OLS reports."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    x_train, y_train = split_xy(train_df)
    x_test, y_test = split_xy(test_df)
    ml_names = load_shortlist()

    fold_rmse, n_train, n_test = nested_cv_scores(x_train, y_train, ml_names)
    ols_name, ols_log = choose_ols_spec(fold_rmse)
    selected, reason, nested_table, nested_report, _ = select_winner(
        fold_rmse,
        ols_name,
        n_train,
        n_test,
    )
    nested_table.to_csv(output_dir / "nested_cv_results.csv", index=False)
    (output_dir / "nested_cv_tests.txt").write_text(nested_report, encoding="utf-8")

    ols_reports = fit_full_ols_reports(x_train, y_train, output_dir, log_target=ols_log)
    winner, winner_info, ols_price, ols_log_model, tuned = refit_winner(
        selected,
        ols_log,
        ml_names,
        x_train,
        y_train,
    )
    ols_reference = ols_log_model if ols_log else ols_price
    metrics, wilcoxon, wilcoxon_report = evaluate_test(
        winner,
        ols_reference,
        x_test,
        y_test,
        output_dir,
    )

    joblib.dump(winner, output_dir / "final_model.joblib")
    metadata = {
        "selected_model": selected,
        "selection_reason": reason,
        "ols_specification": ols_name,
        "ols_log_target": ols_log,
        "heteroskedastic": ols_reports["assumptions"]["heteroskedastic"],
        "winner_info": winner_info,
        "test_metrics": metrics,
        "wilcoxon": wilcoxon,
        "shortlisted_ml_models": ml_names,
        "n_repeats": N_REPEATS,
        "search_n_iter": SEARCH_N_ITER,
    }
    (output_dir / "final_model_metadata.json").write_text(
        json.dumps(_json_safe(metadata), indent=2),
        encoding="utf-8",
    )
    (output_dir / "selection.txt").write_text(reason + "\n", encoding="utf-8")
    return metadata, ols_reports, nested_table


def load_final_model(model_path=MODEL_PATH, metadata_path=METADATA_PATH):
    model = joblib.load(model_path)
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    return model, metadata


def predict_with_interval(model, metadata, features):
    """Predict prices and, for OLS, attach a 95% prediction interval."""
    predictions = np.asarray(model.predict(features), dtype=float)
    result = pd.DataFrame({"prediction": predictions})
    selected = metadata["selected_model"]
    notes = []
    if selected in {"OLS_price", "OLS_log"}:
        interval = model.named_steps["model"].prediction_interval(
            model.named_steps["preprocess"].transform(features)
        )
        result["pi_lower"] = interval["pi_lower"].to_numpy()
        result["pi_upper"] = interval["pi_upper"].to_numpy()
        if metadata.get("ols_log_target"):
            notes.append(
                "The 95% interval is formed on the log scale and mapped back with the "
                "smearing factor; coverage on the original price scale is therefore limited."
            )
        if metadata.get("heteroskedastic"):
            notes.append(
                "Breusch-Pagan rejected constant variance, so HC3 coefficient results "
                "are reported; the prediction interval still uses the classical OLS "
                "residual variance and is limited under heteroskedasticity."
            )
    else:
        notes.append("Prediction intervals are printed only when the saved model is OLS.")
    return result, notes
