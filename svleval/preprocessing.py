"""Leakage-safe preprocessing utilities for SvLEval."""

from dataclasses import dataclass
from typing import Any, List

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .exceptions import PreprocessingError
from .splitting import DatasetSplit


@dataclass(frozen=True)
class PreprocessedSplit:
    """Transformed train/test partitions and fitted preprocessing metadata."""

    X_train: Any
    X_test: Any
    y_train: pd.Series
    y_test: pd.Series
    preprocessor: ColumnTransformer
    feature_names: List[str]
    numeric_columns: List[str]
    categorical_columns: List[str]


def detect_feature_types(frame: pd.DataFrame) -> tuple[list, list]:
    """Detect numeric and categorical columns; reject unsupported dtypes."""
    numeric_columns = frame.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = frame.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()
    recognized = set(numeric_columns) | set(categorical_columns)
    unsupported = [column for column in frame.columns if column not in recognized]
    if unsupported:
        details = {column: str(frame[column].dtype) for column in unsupported}
        raise PreprocessingError(
            "Unsupported feature data type(s). Convert these columns to numeric, "
            f"string, category, or boolean first: {details}"
        )
    if not numeric_columns and not categorical_columns:
        raise PreprocessingError("No supported feature columns were found.")
    return numeric_columns, categorical_columns


def build_preprocessor(numeric_columns: list, categorical_columns: list) -> ColumnTransformer:
    """Create an unfitted preprocessing transformer."""
    transformers = []
    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant",
                        fill_value="__svleval_missing__",
                        keep_empty_features=True,
                    ),
                ),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    if not transformers:
        raise PreprocessingError("Cannot build a preprocessor without feature columns.")
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def preprocess_split(split: DatasetSplit) -> PreprocessedSplit:
    """Fit preprocessing on training data only, then transform both partitions."""
    if not isinstance(split, DatasetSplit):
        raise PreprocessingError("split must be a DatasetSplit returned by SvLEval.")
    if split.X_train.empty or split.X_test.empty:
        raise PreprocessingError("Training and test features must both contain rows.")

    numeric_columns, categorical_columns = detect_feature_types(split.X_train)
    preprocessor = build_preprocessor(numeric_columns, categorical_columns)
    try:
        X_train = preprocessor.fit_transform(split.X_train)
        X_test = preprocessor.transform(split.X_test)
        feature_names = preprocessor.get_feature_names_out().tolist()
    except Exception as exc:
        raise PreprocessingError(f"Feature preprocessing failed: {exc}") from exc

    return PreprocessedSplit(
        X_train=X_train,
        X_test=X_test,
        y_train=split.y_train.copy(),
        y_test=split.y_test.copy(),
        preprocessor=preprocessor,
        feature_names=feature_names,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )
