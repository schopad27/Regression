# Coding thought process: house price regression

This note records why the project is built the way it is. The goals are to predict `price` and to explain that prediction with tested statistical evidence.

## 1. Start from the rules and the data, not from a model

The first step was to read every file in `.cursor/rules/`, including the glob-specific rules for preprocessing, EDA, shortlisting, optimization, and hypothesis testing. Those rules fix the pipeline order, the metric, the split, and the statistical tests.

Then the data dictionary was checked against `data/raw/Housing.csv`:

- 545 rows and 13 columns
- no missing values and no duplicate rows
- `price` and `area` are positive
- bedrooms, bathrooms, and stories are at least 1
- parking is at least 0
- categorical values match the dictionary

Raw data stays immutable. Every later table is written under `outputs/<step>/`.

## 2. Treat this as regression, not classification

`price` is continuous, so the project uses RMSE as the primary metric, plus MAE and R2. Errors stay in original price units.

That rules out classification tools such as `predict_proba`, ROC-AUC, F1, confusion matrices, `LabelEncoder` on the target, `StratifiedKFold`, and `stratify=price`. Cross-validation uses shuffled `KFold` or `RepeatedKFold`.

The baseline is `DummyRegressor(strategy="median")`. A useful model has to beat “always predict the median training price.”

## 3. Split first, then explore only the training rows

The data is split with `train_test_split(test_size=0.2, random_state=42)` and no stratification. The test set is saved and left unused until a winner has already been chosen.

EDA on the training rows looks at:

- describe tables
- skew
- numeric correlations
- median price per category

Price and area are right-skewed. That is why a log target is tested later. Exploration does not use the test rows, so the hold-out set cannot leak into feature decisions.

## 4. Fit preprocessing on training data only

`build_preprocessor(scale=True)` returns an unfitted `ColumnTransformer`. It is fitted inside each training fold or on the full training set, never on the test set.

Design choices:

- Numeric columns: median imputation. `StandardScaler` is used only when `scale=True`.
- OLS uses `scale=False`, so coefficients stay in original units.
- yes/no columns: `OrdinalEncoder` with `["no", "yes"]`, which is the 0/1 encoding in the dictionary.
- `furnishingstatus` for ML: ordered as unfurnished < semi-furnished < furnished.
- `furnishingstatus` for OLS: dummy columns, with unfurnished dropped as the baseline.
- Feature names stay readable through `get_feature_names_out`, because the OLS summary has to be interpretable.

The dictionary also suggests testing `log1p` for area. The preprocessing rule is more specific, so the ColumnTransformer follows that rule: impute, optionally scale, and encode.

## 5. Use OLS as the explanation model and the reference model

Prediction and explanation are separate jobs.

- Machine-learning models can win on RMSE.
- OLS is required because it produces coefficients, standard errors, t-tests, confidence intervals, an F-test, adjusted R2, AIC, and BIC.

`OLSRegressor(BaseEstimator, RegressorMixin)` wraps `statsmodels` OLS. Fit and predict both call `sm.add_constant(X, has_constant="add")`.

Two OLS specifications are fitted:

- `price`
- `log(price)`

A log model is converted back with a smearing correction, so RMSE is still measured in original price units. The metrics example uses `TransformedTargetRegressor` with `log1p`. For OLS, the hypothesis-testing rule is more specific: `log(price)` plus smearing. With prices in the millions, `log` and `log1p` are almost the same.

sklearn 1.10 does not treat the required class order as a regressor unless tags are set. The class order from the rule was kept, and regressor tags were added so Voting and Stacking can include OLS.

## 6. Check regression assumptions on training data only

Assumption tests are applied to OLS, not to trees, KNN, or SVR.

| Check | Method | What a rejection means |
|---|---|---|
| Linearity | Ramsey RESET | The linear form may be missing nonlinear terms |
| Constant variance | Breusch-Pagan | Residual spread changes with the fitted values |
| Normal residuals | Jarque-Bera and a Q-Q plot | Residual shape is not normal |
| Multicollinearity | VIF, flag > 5 | Predictors overlap too much |
| Influence | Cook's distance, flag > 4/n | Some rows pull the fit strongly |

If Breusch-Pagan rejects constant variance, coefficient inference is also reported with `cov_type="HC3"`.

Features and rows are not dropped automatically because of a p-value or Cook's distance. A non-significant coefficient is reported as “do not reject H0.” That does not prove the coefficient is truly zero.

The combined write-up is saved as `outputs/optimize_model/regression_hypothesis_report.txt`.

## 7. Shortlist models on training CV, not on the test set

The candidate set is Dummy, OLS, Ridge, Lasso, ElasticNet, KNN, SVR, RandomForest, ExtraTrees, GradientBoosting, and HistGradientBoosting. Each model sits in a preprocessing Pipeline.

Every model uses the same `RepeatedKFold(n_splits=5, n_repeats=10)` splits. Fold RMSE differences versus OLS and versus Dummy are tested with the Nadeau-Bengio corrected t-test:

`variance x (1/J + n_test/n_train)`

Those p-values are Holm-adjusted. Bias is tested with a one-sample t-test on out-of-fold residuals from one shuffled 5-fold run.

The shortlist keeps OLS plus the best three other non-dummy models by RMSE. In the final run that was OLS, Ridge, Lasso, and RandomForest.

## 8. Tune with nested CV, then choose without the test set

Shortlisted ML models are tuned with `RandomizedSearchCV`. OLS has no hyperparameters, so the two target specifications are compared instead.

Voting and stacking ensembles are also tried, with OLS as a member.

For significance tests, tuning happens inside each outer training fold. That nested design stops the outer RMSE from being optimistic.

Selection rule:

1. Pick the lowest nested CV RMSE.
2. If that model is not OLS, keep it only when it is significantly better than OLS after Holm correction (`p < 0.05`).
3. Otherwise pick OLS.

In the final run, log-price OLS had the lowest nested CV RMSE, so it was chosen.

## 9. Use the test set once

After the winner is chosen, the model is refit on the full training set and scored once on the test set:

- RMSE: 1,295,625
- MAE: 959,542
- R2: 0.668

Winner and OLS absolute errors are compared with a paired Wilcoxon test. That test is reported only. It is never used to reselect the model. When the winner is OLS, the two error vectors are identical, so the Wilcoxon test is not informative.

The final model is saved as `outputs/optimize_model/final_model.joblib`.

## 10. Keep `main.py` to two actions

`main.py` asks one question:

- `1` trains the model, runs the hypothesis tests, and writes the report
- anything else predicts a price

Prediction accepts all feature columns in one consolidated line, for example:

```text
area: 7420, bedrooms: 4, bathrooms: 2, stories: 3, parking: 2, mainroad: yes, guestroom: no, basement: no, hotwaterheating: no, airconditioning: yes, prefarea: yes, furnishingstatus: furnished
```

The program separates each column name from its value, checks the same range and category rules used for the raw data, and prints the predicted price in ordinary units. If the saved model is OLS, it also prints a 95% prediction interval and states the limits of a log-scale interval and of HC3.

If `python` points at another interpreter, `main.py` switches to the project `.venv` so the saved model loads with the same library versions that trained it.

## 11. What the final evidence says

The predictors jointly explain price: the OLS F-test rejects “all slopes are zero.”

On the log-price model, area, bathrooms, stories, parking, main road, basement, hot-water heating, air conditioning, preferred area, and furnishing are associated with higher price. Bedrooms and guest room are not distinguishable from zero after HC3 correction.

RESET does not reject linearity. Breusch-Pagan rejects constant variance, so HC3 results are the ones used for coefficient tests. Jarque-Bera rejects normal residuals. No feature has VIF > 5. Thirty training rows have Cook's distance above 4/n, and none of those rows were dropped.

The coding sequence is therefore: validate, split, explore train only, preprocess on train only, compare models with repeated CV and corrected tests, tune with nested CV, choose without the test set, score the test set once, and keep OLS evidence even if another model had won.
