"""Model pipeline construction and all-model training for SvLEval."""

from dataclasses import dataclass
from typing import Dict, Optional
import warnings

import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import Pipeline

from .exceptions import ModelTrainingError
from .models.classifiers import MODEL_NAMES, build_classifier_registry
from .preprocessing import build_preprocessor, detect_feature_types
from .splitting import DatasetSplit
from .evaluation import calculate_classification_metrics, build_diagnostics, build_leaderboard


class ToDenseTransformer(BaseEstimator, TransformerMixin):
    """Convert sparse matrices to dense arrays for estimators that require them."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.toarray() if sparse.issparse(X) else X


@dataclass(frozen=True)
class ModelRun:
    """Outcome of attempting to train one classifier."""

    name: str
    status: str
    estimator: Optional[Pipeline] = None
    error: Optional[str] = None
    warning_messages: tuple = ()
    metrics: Optional[dict] = None
    diagnostics: Optional[dict] = None


@dataclass(frozen=True)
class EvaluationResults:
    """Results from model training, evaluation and per-model diagnostics."""

    split: DatasetSplit
    model_runs: Dict[str, ModelRun]

    @property
    def models(self) -> Dict[str, Pipeline]:
        """Successfully fitted pipelines keyed by their display names."""
        return {
            name: run.estimator
            for name, run in self.model_runs.items()
            if run.status == "trained" and run.estimator is not None
        }

    @property
    def failures(self) -> Dict[str, str]:
        """Training errors keyed by model name."""
        return {
            name: run.error or "Unknown training error"
            for name, run in self.model_runs.items()
            if run.status == "failed"
        }

    @property
    def metrics(self) -> pd.DataFrame:
        """Per-model evaluation metrics, including failed model statuses."""
        rows = []
        for name, run in self.model_runs.items():
            row = {"model": name, "status": run.status, "error": run.error}
            if run.metrics:
                row.update(run.metrics)
            rows.append(row)
        return pd.DataFrame(rows)

    @property
    def leaderboard(self) -> pd.DataFrame:
        """Successful models ranked by macro F1, then accuracy."""
        rows = []
        for name, run in self.model_runs.items():
            if run.status == "trained" and run.metrics:
                rows.append({"model": name, "status": run.status, "error": None, **run.metrics})
        return build_leaderboard(rows)

    @property
    def diagnostics(self) -> Dict[str, dict]:
        """Per-model confusion matrices and class-level classification reports."""
        return {name: run.diagnostics for name, run in self.model_runs.items()
                if run.status == "trained" and run.diagnostics is not None}

    @property
    def summary(self) -> pd.DataFrame:
        """Compact training-status and primary-metric summary."""
        rows = []
        for name, run in self.model_runs.items():
            row = {"model": name, "status": run.status, "error": run.error,
                   "warning_count": len(run.warning_messages)}
            if run.metrics:
                row.update({key: run.metrics.get(key) for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro")})
            rows.append(row)
        return pd.DataFrame(rows)

    @property
    def best_model_name(self) -> Optional[str]:
        """Name of the top-ranked model, or None when no model was evaluated."""
        board = self.leaderboard
        return None if board.empty else str(board.iloc[0]["model"])

    @property
    def best_model(self) -> Optional[Pipeline]:
        """Fitted pipeline for the top-ranked model, or None when unavailable."""
        name = self.best_model_name
        return self.models.get(name) if name is not None else None

    @property
    def trained_count(self) -> int:
        return len(self.models)

    @property
    def failed_count(self) -> int:
        return len(self.failures)


def build_model_pipeline(preprocessor, estimator, requires_dense: bool) -> Pipeline:
    """Build an independent preprocessing + estimator pipeline."""
    steps = [("preprocessor", clone(preprocessor))]
    if requires_dense:
        steps.append(("to_dense", ToDenseTransformer()))
    steps.append(("classifier", clone(estimator)))
    return Pipeline(steps=steps)


def train_all_models(split: DatasetSplit, random_state: Optional[int] = 42) -> EvaluationResults:
    """Train all built-in classifiers on the exact same raw train/test split.

    Every model gets its own cloned preprocessing pipeline, fitted only on the
    training partition. A model failure is recorded and does not stop the run.
    """
    if not isinstance(split, DatasetSplit):
        raise ModelTrainingError("split must be a DatasetSplit returned by SvLEval.")
    if split.X_train.empty or split.X_test.empty:
        raise ModelTrainingError("Training and test partitions must both contain rows.")

    numeric_columns, categorical_columns = detect_feature_types(split.X_train)
    base_preprocessor = build_preprocessor(numeric_columns, categorical_columns)
    registry = build_classifier_registry(random_state=random_state)
    runs: Dict[str, ModelRun] = {}

    for name, (estimator, requires_dense) in registry.items():
        pipeline = build_model_pipeline(base_preprocessor, estimator, requires_dense)
        caught_warnings = []
        try:
            with warnings.catch_warnings(record=True) as model_warnings:
                warnings.simplefilter("always")
                pipeline.fit(split.X_train, split.y_train)
                caught_warnings = [str(item.message) for item in model_warnings]
            try:
                model_metrics = calculate_classification_metrics(
                    pipeline, split.X_test, split.y_test
                )
                model_diagnostics = build_diagnostics(
                    pipeline, split.X_test, split.y_test
                )
            except Exception as metric_exc:
                # Keep a successfully fitted estimator even if a diagnostic fails.
                model_metrics = {}
                model_diagnostics = {"evaluation_error": f"{type(metric_exc).__name__}: {metric_exc}"}
            runs[name] = ModelRun(
                name=name,
                status="trained",
                estimator=pipeline,
                warning_messages=tuple(caught_warnings),
                metrics=model_metrics,
                diagnostics=model_diagnostics,
            )
        except Exception as exc:
            runs[name] = ModelRun(
                name=name,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                warning_messages=tuple(caught_warnings),
            )

    return EvaluationResults(split=split, model_runs=runs)
