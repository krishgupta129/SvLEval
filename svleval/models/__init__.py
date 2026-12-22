"""Classification model registry for SvLEval."""

from .classifiers import MODEL_NAMES, build_classifier_registry

__all__ = ["MODEL_NAMES", "build_classifier_registry"]
