"""Split first, then explore the training partition only."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

OUTPUT_DIR = Path("outputs/eda")
TARGET = "price"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CATEGORY_COLUMNS = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
    "furnishingstatus",
]


def split_data(df, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Hold out 20% of rows with no stratification on price."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def explore_train(train_df, output_dir=OUTPUT_DIR):
    """Describe, skew, correlate and summarise median price on train only."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    describe = train_df.describe(include="all")
    describe.to_csv(output_dir / "describe.csv")

    numeric = train_df.select_dtypes(include="number")
    skew = numeric.skew(numeric_only=True).rename("skew")
    skew.to_csv(output_dir / "skew.csv", header=True)

    correlations = numeric.corr(numeric_only=True)
    correlations.to_csv(output_dir / "numeric_correlations.csv")

    median_rows = []
    for column in CATEGORY_COLUMNS:
        grouped = train_df.groupby(column, dropna=False)[TARGET].median()
        for level, median_price in grouped.items():
            median_rows.append(
                {
                    "column": column,
                    "level": level,
                    "median_price": median_price,
                    "n": int((train_df[column] == level).sum()),
                }
            )
    median_table = pd.DataFrame(median_rows)
    median_table.to_csv(output_dir / "median_price_per_category.csv", index=False)
    return {
        "describe": describe,
        "skew": skew,
        "correlations": correlations,
        "median_price_per_category": median_table,
    }


def split_and_explore(df, output_dir=OUTPUT_DIR):
    """Save train/test CSVs and write training-only EDA tables."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df, test_df = split_data(df)
    train_df.to_csv(output_dir / "train.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)
    explore_train(train_df, output_dir=output_dir)
    return train_df, test_df
