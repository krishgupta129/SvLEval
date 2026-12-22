"""Train-test splitting utilities for SvLEval."""

from dataclasses import dataclass
from typing import Any, Optional

import pandas as pd
from sklearn.model_selection import train_test_split

from .exceptions import SplitError


@dataclass(frozen=True)
class DatasetSplit:
    """Container holding one reproducible train-test split."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    stratified: bool

    @property
    def feature_names(self) -> list[str]:
        return self.X_train.columns.tolist()



def _stratification_is_feasible(y: pd.Series, test_size: Any) -> bool:
    """Return whether every class can appear in both partitions."""
    counts = y.value_counts(dropna=False)
    n_samples = len(y)
    n_classes = len(counts)

    if counts.min() < 2:
        return False

    if isinstance(test_size, float):
        n_test = int(test_size * n_samples)
        if n_test < test_size * n_samples:
            n_test += 1
    else:
        n_test = int(test_size)

    n_train = n_samples - n_test
    return n_test >= n_classes and n_train >= n_classes


def split_dataset(
    frame: pd.DataFrame,
    target: str,
    test_size: float = 0.2,
    random_state: Optional[int] = 42,
    stratify: bool = True,
) -> DatasetSplit:
    """Split features and target, stratifying when requested and feasible."""
    if isinstance(test_size, bool) or not isinstance(test_size, (int, float)):
        raise SplitError("test_size must be a float between 0 and 1, or an integer between 1 and n_samples - 1.")
    if isinstance(test_size, float):
        valid_test_size = 0 < test_size < 1
    else:
        valid_test_size = 1 <= test_size < len(frame)
    if not valid_test_size:
        raise SplitError("test_size must be a float between 0 and 1, or an integer between 1 and n_samples - 1.")
    if not isinstance(stratify, bool):
        raise SplitError("stratify must be True or False.")

    X = frame.drop(columns=[target])
    y = frame[target].copy()
    use_stratify = bool(stratify and _stratification_is_feasible(y, test_size))

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y if use_stratify else None,
        )
    except ValueError as exc:
        raise SplitError(f"Could not create train-test split: {exc}") from exc

    return DatasetSplit(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        stratified=use_stratify,
    )
