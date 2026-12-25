"""Train or predict house prices. Usage: python main.py 1  (train) or other (predict)."""

import re
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"


def relaunch_with_project_venv():
    """Use the project .venv so the saved model loads with matching library versions."""
    if not VENV_PYTHON.exists():
        return
    current = Path(sys.executable).resolve()
    target = VENV_PYTHON.resolve()
    if current == target:
        return
    print(f"Switching to the project environment: {target}", flush=True)
    completed = subprocess.run(
        [str(target), str(PROJECT_ROOT / "main.py"), *sys.argv[1:]],
        check=False,
    )
    raise SystemExit(completed.returncode)


relaunch_with_project_venv()

import pandas as pd

from src.data_preparation import FEATURE_COLUMNS, prepare_training_frames
from src.eda import split_and_explore
from src.get_data import FURNISHING_VALUES, YES_NO_COLUMNS, YES_NO_VALUES, get_data
from src.optimize_model import load_final_model, predict_with_interval, run_optimize
from src.shortlist import run_shortlist

EXAMPLE_HOUSE = {
    "area": 7420,
    "bedrooms": 4,
    "bathrooms": 2,
    "stories": 3,
    "mainroad": "yes",
    "guestroom": "no",
    "basement": "no",
    "hotwaterheating": "no",
    "airconditioning": "yes",
    "parking": 2,
    "prefarea": "yes",
    "furnishingstatus": "furnished",
}
NUMERIC_RULES = {
    "area": {"minimum": 0, "strictly_greater": True},
    "bedrooms": {"minimum": 1, "strictly_greater": False},
    "bathrooms": {"minimum": 1, "strictly_greater": False},
    "stories": {"minimum": 1, "strictly_greater": False},
    "parking": {"minimum": 0, "strictly_greater": False},
}


def format_price(value):
    """Format a price in original units without scientific notation."""
    return f"{float(value):,.0f}"


def train():
    """Run the full training pipeline, write the hypothesis report, and save the model."""
    pd.set_option("display.float_format", lambda value: f"{value:,.2f}")
    housing = get_data()
    train_df, test_df = split_and_explore(housing)
    prepare_training_frames()
    cv_results, shortlist = run_shortlist(train_df)
    print("Shortlist CV results (original price units):")
    print(cv_results.to_string(index=False))
    print("Shortlisted models:", shortlist)
    metadata, ols_reports, nested_table = run_optimize(train_df, test_df)
    print("Nested CV results:")
    print(nested_table.to_string(index=False))
    print("Selected model:", metadata["selected_model"])
    print("Selection reason:", metadata["selection_reason"])
    metrics = metadata["test_metrics"]
    print(
        "Test metrics: "
        f"RMSE={format_price(metrics['rmse'])}, "
        f"MAE={format_price(metrics['mae'])}, "
        f"R2={metrics['r2']:.3f}"
    )
    print("OLS fit stats:", ols_reports["fit_stats"])
    print(ols_reports["hypothesis_report"])
    print("Hypothesis report saved to outputs/optimize_model/regression_hypothesis_report.txt")
    return metadata


def example_consolidated_input():
    """Return the example house as one column: value line."""
    return ", ".join(f"{column}: {EXAMPLE_HOUSE[column]}" for column in FEATURE_COLUMNS)


def parse_consolidated_input(raw_text):
    """Split a single input string into column names and values."""
    text = raw_text.strip()
    if not text:
        raise ValueError("Input is empty.")

    pairs = {}
    named_pairs = re.findall(r"([A-Za-z_]+)\s*[:=]\s*([^\s,;]+)", text)
    if named_pairs:
        for column, value in named_pairs:
            pairs[column.strip().lower()] = value.strip()
    elif ":" not in text and "=" not in text:
        values = [value for value in re.split(r"[,;\s]+", text) if value]
        if len(values) != len(FEATURE_COLUMNS):
            raise ValueError(
                "Give either column: value pairs or "
                f"{len(FEATURE_COLUMNS)} values in this order: {', '.join(FEATURE_COLUMNS)}"
            )
        pairs = dict(zip(FEATURE_COLUMNS, values))
    else:
        raise ValueError("Could not separate column names from values. Use column: value.")

    missing = [column for column in FEATURE_COLUMNS if column not in pairs]
    extra = [column for column in pairs if column not in FEATURE_COLUMNS]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if extra:
        raise ValueError(f"Unknown columns: {extra}")
    return {column: pairs[column] for column in FEATURE_COLUMNS}


def validate_house_row(raw_row):
    """Convert and check one parsed house against the project rules."""
    row = {}
    for column, rule in NUMERIC_RULES.items():
        try:
            value = float(raw_row[column])
        except ValueError as exc:
            raise ValueError(f"{column} must be a number.") from exc
        if rule["strictly_greater"] and value <= rule["minimum"]:
            raise ValueError(f"{column} must be greater than {rule['minimum']}.")
        if not rule["strictly_greater"] and value < rule["minimum"]:
            raise ValueError(f"{column} must be at least {rule['minimum']}.")
        row[column] = value

    for column in YES_NO_COLUMNS:
        value = str(raw_row[column]).strip().lower()
        if value not in YES_NO_VALUES:
            raise ValueError(f"{column} must be yes or no.")
        row[column] = value

    furnishing = str(raw_row["furnishingstatus"]).strip().lower()
    if furnishing not in FURNISHING_VALUES:
        raise ValueError(
            "furnishingstatus must be unfurnished, semi-furnished or furnished."
        )
    row["furnishingstatus"] = furnishing
    return row


def read_consolidated_input():
    """Ask for one consolidated line of all feature columns."""
    print("Enter all column values in one line, using column: value.")
    print("Example:")
    print(example_consolidated_input())
    while True:
        raw_text = input("House input: ").strip()
        try:
            parsed = parse_consolidated_input(raw_text)
            row = validate_house_row(parsed)
            return pd.DataFrame([row])[FEATURE_COLUMNS]
        except ValueError as error:
            print(error)
            print("Please try again with the full consolidated input.")


def features_from_args():
    """Read consolidated values from the command line when they are present."""
    extras = sys.argv[2:]
    if not extras:
        return None
    joined = " ".join(extras)
    candidate = Path(joined)
    if candidate.exists() and candidate.suffix.lower() == ".csv":
        features = pd.read_csv(candidate)
        if set(FEATURE_COLUMNS).issubset(features.columns):
            return features[FEATURE_COLUMNS]
        raise ValueError(f"Prediction file must contain columns: {FEATURE_COLUMNS}")
    row = validate_house_row(parse_consolidated_input(joined))
    return pd.DataFrame([row])[FEATURE_COLUMNS]


def predict():
    """Accept consolidated column values and predict price."""
    model_path = Path("outputs/optimize_model/final_model.joblib")
    if not model_path.exists():
        raise FileNotFoundError("No trained model found. Run python main.py 1 first.")
    features = features_from_args()
    if features is None:
        features = read_consolidated_input()
    model, metadata = load_final_model()
    predictions, notes = predict_with_interval(model, metadata, features)
    output = pd.concat([features.reset_index(drop=True), predictions], axis=1)
    output_dir = Path("outputs/predict")
    output_dir.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_dir / "predictions.csv", index=False)
    for _, row in output.iterrows():
        print(f"Predicted price: {format_price(row['prediction'])}")
        if "pi_lower" in output.columns and "pi_upper" in output.columns:
            print(
                "95% prediction interval: "
                f"{format_price(row['pi_lower'])} to {format_price(row['pi_upper'])}"
            )
    for note in notes:
        print(note)
    return output


def read_mode():
    """Ask whether to train or predict when no command-line choice is given."""
    if len(sys.argv) > 1:
        return sys.argv[1]
    print("House price regression")
    print("Enter 1 to train the model.")
    print("Enter anything else to predict a price.")
    return input("Your choice: ").strip()


def main():
    mode = read_mode()
    if mode == "1":
        train()
        return
    predict()


if __name__ == "__main__":
    main()
