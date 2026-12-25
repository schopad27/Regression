# House price regression

End-to-end regression pipeline for `data/raw/Housing.csv`. The project predicts `price` and explains it with OLS coefficients and hypothesis tests.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

Run the program and answer the first question. Enter `1` to train; any other value starts prediction:

```powershell
.\.venv\Scripts\python.exe main.py
```

You can also skip that question:

```powershell
.\.venv\Scripts\python.exe main.py 1
.\.venv\Scripts\python.exe main.py predict
```

Training fits the model, runs the regression hypothesis tests, and writes the report. Prediction asks for all feature columns in one consolidated line.

Example input:

```text
area: 7420, bedrooms: 4, bathrooms: 2, stories: 3, parking: 2, mainroad: yes, guestroom: no, basement: no, hotwaterheating: no, airconditioning: yes, prefarea: yes, furnishingstatus: furnished
```

The hypothesis-testing report is saved to `outputs/optimize_model/regression_hypothesis_report.txt`.

## Pipeline

1. `src/get_data.py` loads the raw CSV without changing values and validates columns, ranges and dictionary categories.
2. `src/eda.py` splits 80/20 with `random_state=42` and explores the training rows only.
3. `src/data_preparation.py` builds the unfitted preprocessor. OLS is unscaled and uses furnishing dummies; ML models scale numeric columns and encode furnishing as ordinal.
4. `src/shortlist.py` cross-validates Dummy, OLS and the candidate ML models on train with `RepeatedKFold(5, 10)`.
5. `src/ols_model.py` and `src/hypothesis_tests.py` fit statsmodels OLS, run assumption checks, and compare models with the Nadeau-Bengio corrected t-test and Holm correction.
6. `src/optimize_model.py` tunes the shortlist with nested CV, may add Voting/Stacking ensembles that include OLS, selects a winner without using the test set, then scores the test set once.

Primary metric: RMSE in original price units. MAE and R2 are also reported. The Dummy baseline is the median price.
