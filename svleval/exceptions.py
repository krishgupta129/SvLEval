"""Custom exception hierarchy for SvLEval."""


class SvLEvalError(Exception):
    """Base exception for all SvLEval errors."""


class DatasetError(SvLEvalError):
    """Raised when dataset input is invalid."""


class TargetError(DatasetError):
    """Raised when the target column is invalid."""


class SplitError(SvLEvalError):
    """Raised when train-test splitting fails."""


class PreprocessingError(SvLEvalError):
    """Raised when feature preprocessing cannot be completed."""


class ModelTrainingError(SvLEvalError):
    """Raised when model training cannot be started."""
