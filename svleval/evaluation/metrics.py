"""Classification metrics with safe binary and multiclass score handling."""
from typing import Any, Dict
import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    cohen_kappa_score, confusion_matrix, f1_score, log_loss,
    matthews_corrcoef, precision_score, recall_score, roc_auc_score,
)
from sklearn.preprocessing import label_binarize


def _get_scores(estimator, X):
    """Return probability or decision scores, preferring calibrated probabilities."""
    if hasattr(estimator, "predict_proba"):
        try:
            return np.asarray(estimator.predict_proba(X)), "probability"
        except Exception:
            pass
    if hasattr(estimator, "decision_function"):
        try:
            return np.asarray(estimator.decision_function(X)), "decision"
        except Exception:
            pass
    return None, None


def calculate_classification_metrics(estimator, X, y_true) -> Dict[str, Any]:
    """Calculate common metrics. Unsupported score-based metrics are None."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(estimator.predict(X))
    labels = np.unique(y_true)
    scores, score_kind = _get_scores(estimator, X)

    values: Dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "matthews_corrcoef": float(matthews_corrcoef(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "roc_auc": None,
        "pr_auc": None,
        "log_loss": None,
    }

    if scores is not None:
        try:
            if len(labels) == 2:
                positive_scores = scores[:, 1] if scores.ndim == 2 else scores
                binary_true = (y_true == labels[1]).astype(int)
                values["roc_auc"] = float(roc_auc_score(binary_true, positive_scores))
                values["pr_auc"] = float(average_precision_score(binary_true, positive_scores))
            elif scores.ndim == 2 and scores.shape[1] == len(labels):
                values["roc_auc"] = float(roc_auc_score(y_true, scores, labels=labels, multi_class="ovr", average="macro"))
                binary_true = label_binarize(y_true, classes=labels)
                values["pr_auc"] = float(average_precision_score(binary_true, scores, average="macro"))
        except (ValueError, TypeError, IndexError):
            pass

        if score_kind == "probability":
            try:
                values["log_loss"] = float(log_loss(y_true, scores, labels=labels))
            except (ValueError, TypeError):
                pass

    return values


def build_diagnostics(estimator, X, y_true) -> Dict[str, Any]:
    """Build per-model predictions, confusion matrix and class-level report."""
    y_pred = np.asarray(estimator.predict(X))
    labels = np.unique(np.concatenate([np.asarray(y_true), y_pred]))
    return {
        "labels": labels.tolist(),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0
        ),
        "y_true": np.asarray(y_true).tolist(),
        "y_pred": y_pred.tolist(),
    }
