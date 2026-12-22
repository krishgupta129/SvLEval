"""Public evaluator interface for the SvLEval development package."""

from typing import Optional, Union
from pathlib import Path

import pandas as pd

from .dataset import DataSource, load_dataset, validate_dataset
from .exceptions import DatasetError
from .splitting import DatasetSplit, split_dataset
from .preprocessing import PreprocessedSplit, preprocess_split
from .training import EvaluationResults, train_all_models


class Evaluator:
    """Prepare a classification dataset for supervised model evaluation.

    Prepares data, trains all built-in classifiers and evaluates their test-set performance.
    """

    def __init__(
        self,
        target: str,
        test_size: float = 0.2,
        random_state: Optional[int] = 42,
        stratify: bool = True,
    ) -> None:
        self.target = target
        self.test_size = test_size
        self.random_state = random_state
        self.stratify = stratify
        self.dataset_: Optional[pd.DataFrame] = None
        self.split_: Optional[DatasetSplit] = None
        self.preprocessed_: Optional[PreprocessedSplit] = None
        self.results_: Optional[EvaluationResults] = None

    def prepare_data(self, data: DataSource) -> DatasetSplit:
        """Load, validate, and split a dataset."""
        frame = load_dataset(data)
        validate_dataset(frame, self.target)
        if len(frame) < 2:
            raise DatasetError("At least two rows are required for train-test splitting.")

        self.dataset_ = frame
        self.split_ = split_dataset(
            frame=frame,
            target=self.target,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=self.stratify,
        )
        return self.split_

    def fit_preprocessor(self, data: Optional[DataSource] = None) -> PreprocessedSplit:
        """Prepare data and fit transformers on the training partition only.

        If *data* is omitted, the most recently prepared split is reused.
        """
        if data is not None:
            split = self.prepare_data(data)
        elif self.split_ is not None:
            split = self.split_
        else:
            raise DatasetError("No dataset has been prepared. Pass data first.")
        self.preprocessed_ = preprocess_split(split)
        return self.preprocessed_

    def fit_evaluate(self, data: DataSource) -> EvaluationResults:
        """Train all 15 built-in classifiers on one reproducible data split.

        Trains all classifiers and computes metrics and diagnostics on the held-out test set.
        """
        split = self.prepare_data(data)
        self.results_ = train_all_models(split, random_state=self.random_state)
        return self.results_
