"""Unfitted column preprocessing for ML models and OLS."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

TARGET = "price"
NUMERIC_FEATURES = ["area", "bedrooms", "bathrooms", "stories", "parking"]
YES_NO_FEATURES = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
]
FURNISHING_FEATURE = "furnishingstatus"
FEATURE_COLUMNS = NUMERIC_FEATURES + YES_NO_FEATURES + [FURNISHING_FEATURE]
TRAIN_PATH = Path("outputs/eda/train.csv")
TEST_PATH = Path("outputs/eda/test.csv")
OUTPUT_DIR = Path("outputs/data_preparation")


def split_xy(df):
    """Separate features and the original-unit price target."""
    features = df[FEATURE_COLUMNS].copy()
    target = df[TARGET].copy()
    return features, target


def load_train_test(train_path=TRAIN_PATH, test_path=TEST_PATH):
    """Load the EDA split files."""
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


def build_preprocessor(scale=True, for_ols=False):
    """Return an unfitted ColumnTransformer.

    Numeric columns are median-imputed and scaled only when scale=True.
    yes/no columns use OrdinalEncoder with ["no", "yes"].
    furnishingstatus is ordinal for ML and dummy-coded for OLS, with
    unfurnished dropped as the baseline.
    """
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(numeric_steps)

    yes_no_encoder = OrdinalEncoder(
        categories=[["no", "yes"] for _ in YES_NO_FEATURES],
        handle_unknown="error",
    )

    if for_ols:
        furnishing_encoder = OneHotEncoder(
            categories=[["unfurnished", "semi-furnished", "furnished"]],
            drop=["unfurnished"],
            handle_unknown="error",
            sparse_output=False,
        )
    else:
        furnishing_encoder = OrdinalEncoder(
            categories=[["unfurnished", "semi-furnished", "furnished"]],
            handle_unknown="error",
        )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("yes_no", yes_no_encoder, YES_NO_FEATURES),
            ("furnishing", furnishing_encoder, [FURNISHING_FEATURE]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def transform_to_frame(preprocessor, features):
    """Apply a fitted preprocessor and keep readable feature names."""
    transformed = preprocessor.transform(features)
    names = preprocessor.get_feature_names_out()
    return pd.DataFrame(transformed, columns=names, index=features.index)


def prepare_training_frames(output_dir=OUTPUT_DIR):
    """Load the split, write a short preparation note, and return train X/y."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df, test_df = load_train_test()
    x_train, y_train = split_xy(train_df)
    note = "\n".join(
        [
            "Preprocessing is fitted on training folds or the full training set only.",
            f"train_rows: {len(train_df)}",
            f"test_rows_held_out: {len(test_df)}",
            "numeric: median impute; StandardScaler for ML when scale=True",
            "OLS: scale=False so coefficients stay in original units",
            "yes/no: OrdinalEncoder(['no', 'yes'])",
            "furnishingstatus ML: unfurnished < semi-furnished < furnished",
            "furnishingstatus OLS: dummies with unfurnished as baseline",
        ]
    )
    (output_dir / "preparation_notes.txt").write_text(note + "\n", encoding="utf-8")
    return train_df, test_df, x_train, y_train
