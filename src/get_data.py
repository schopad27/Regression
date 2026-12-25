"""Load and validate the immutable raw housing CSV."""

from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/raw/Housing.csv")
OUTPUT_DIR = Path("outputs/get_data")

EXPECTED_COLUMNS = [
    "price",
    "area",
    "bedrooms",
    "bathrooms",
    "stories",
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "parking",
    "prefarea",
    "furnishingstatus",
]
YES_NO_COLUMNS = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
]
YES_NO_VALUES = {"yes", "no"}
FURNISHING_VALUES = {"unfurnished", "semi-furnished", "furnished"}


def load_raw_data(path=RAW_PATH):
    """Read the CSV without changing any values."""
    return pd.read_csv(path)


def validate_housing(df):
    """Fail if required columns, ranges, or dictionary categories are invalid."""
    errors = []
    missing_columns = [column for column in EXPECTED_COLUMNS if column not in df.columns]
    extra_columns = [column for column in df.columns if column not in EXPECTED_COLUMNS]
    if missing_columns:
        errors.append(f"Missing columns: {missing_columns}")
    if extra_columns:
        errors.append(f"Unexpected columns: {extra_columns}")
    if errors:
        raise ValueError("; ".join(errors))

    if df["price"].isna().any() or (df["price"] <= 0).any():
        errors.append("price must be present and strictly positive")
    if (df["area"] <= 0).any():
        errors.append("area must be greater than 0")
    for column in ["bedrooms", "bathrooms", "stories"]:
        if (df[column] < 1).any():
            errors.append(f"{column} must be at least 1")
    if (df["parking"] < 0).any():
        errors.append("parking must be at least 0")

    for column in YES_NO_COLUMNS:
        observed = set(df[column].dropna().unique())
        unexpected = sorted(observed - YES_NO_VALUES)
        if unexpected:
            errors.append(f"{column} has values not in the data dictionary: {unexpected}")
    furnishing_observed = set(df["furnishingstatus"].dropna().unique())
    furnishing_unexpected = sorted(furnishing_observed - FURNISHING_VALUES)
    if furnishing_unexpected:
        errors.append(
            "furnishingstatus has values not in the data dictionary: "
            f"{furnishing_unexpected}"
        )

    if errors:
        raise ValueError("; ".join(errors))
    return df


def report_quality(df, output_dir=OUTPUT_DIR):
    """Write row, duplicate and null counts without altering the raw file."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    nulls = df.isna().sum()
    report = pd.DataFrame(
        {
            "metric": ["rows", "columns", "duplicate_rows", "total_nulls"],
            "value": [
                int(len(df)),
                int(df.shape[1]),
                int(df.duplicated().sum()),
                int(nulls.sum()),
            ],
        }
    )
    report.to_csv(output_dir / "quality_report.csv", index=False)
    nulls.rename("null_count").to_csv(output_dir / "null_counts.csv", header=True)
    summary_lines = [
        f"rows: {len(df)}",
        f"columns: {df.shape[1]}",
        f"duplicate_rows: {int(df.duplicated().sum())}",
        f"total_nulls: {int(nulls.sum())}",
        "nulls_by_column:",
    ]
    summary_lines.extend(f"  {column}: {int(count)}" for column, count in nulls.items())
    (output_dir / "quality_report.txt").write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )
    return report


def get_data(path=RAW_PATH, output_dir=OUTPUT_DIR):
    """Load, validate and report on the raw housing data."""
    df = load_raw_data(path)
    validate_housing(df)
    report_quality(df, output_dir=output_dir)
    return df
