"""Dataset loading and validation utilities for SvLEval."""

from pathlib import Path
from typing import Union

import pandas as pd

from .exceptions import DatasetError, TargetError

DataSource = Union[pd.DataFrame, str, Path]


def load_dataset(data: DataSource) -> pd.DataFrame:
    """Load a CSV file or copy an existing DataFrame.

    Parameters
    ----------
    data:
        A pandas DataFrame or a path to a CSV file.

    Returns
    -------
    pandas.DataFrame
        A copy of the loaded dataset.
    """
    if isinstance(data, pd.DataFrame):
        if data.empty:
            raise DatasetError("The supplied DataFrame is empty.")
        return data.copy(deep=True)

    if isinstance(data, (str, Path)):
        path = Path(data).expanduser()
        if not path.exists():
            raise DatasetError(f"Dataset file does not exist: {path}")
        if not path.is_file():
            raise DatasetError(f"Dataset path is not a file: {path}")
        if path.suffix.lower() != ".csv":
            raise DatasetError("Only CSV files are supported in SvLEval v1.0.0.")
        try:
            frame = pd.read_csv(path)
        except Exception as exc:
            raise DatasetError(f"Could not read CSV file: {exc}") from exc
        if frame.empty:
            raise DatasetError("The supplied CSV file contains no rows.")
        return frame

    raise DatasetError(
        "Unsupported data input. Pass a pandas DataFrame or a path to a CSV file."
    )


def validate_dataset(frame: pd.DataFrame, target: str) -> None:
    """Validate the dataset structure and classification target."""
    if not isinstance(frame, pd.DataFrame):
        raise DatasetError("Internal dataset must be a pandas DataFrame.")
    if frame.empty:
        raise DatasetError("The dataset contains no rows.")
    if len(frame.columns) < 2:
        raise DatasetError("The dataset must contain at least one feature and one target column.")
    if not frame.columns.is_unique:
        duplicates = frame.columns[frame.columns.duplicated()].tolist()
        raise DatasetError(f"Duplicate column names are not supported: {duplicates}")
    if not isinstance(target, str) or not target.strip():
        raise TargetError("Target must be a non-empty column name.")
    if target not in frame.columns:
        raise TargetError(
            f"Target column '{target}' was not found. Available columns: {frame.columns.tolist()}"
        )
    if frame[target].isna().any():
        missing_count = int(frame[target].isna().sum())
        raise TargetError(
            f"Target column '{target}' contains {missing_count} missing value(s). "
            "Remove or resolve missing target values before evaluation."
        )
    if frame[target].nunique(dropna=True) < 2:
        raise TargetError("Classification requires at least two distinct target classes.")
    if frame.shape[1] == 1:
        raise DatasetError("The dataset must contain at least one feature column.")
