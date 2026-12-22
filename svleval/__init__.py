"""SvLEval: Supervised Learning Evaluator."""

from .evaluator import Evaluator
from .exceptions import (
    DatasetError,
    ModelTrainingError,
    PreprocessingError,
    SplitError,
    SvLEvalError,
    TargetError,
)
from .models import MODEL_NAMES
from .preprocessing import PreprocessedSplit, build_preprocessor, detect_feature_types
from .splitting import DatasetSplit
from .training import EvaluationResults, ModelRun

__version__ = "0.1.0"

__all__ = [
    "Evaluator", "DatasetSplit", "PreprocessedSplit", "EvaluationResults", "ModelRun",
    "MODEL_NAMES", "build_preprocessor", "detect_feature_types", "SvLEvalError",
    "DatasetError", "TargetError", "SplitError", "PreprocessingError", "ModelTrainingError",
]
