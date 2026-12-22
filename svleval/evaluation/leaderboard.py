"""Stable comparative leaderboard construction."""
import pandas as pd


def build_leaderboard(metric_rows: list) -> pd.DataFrame:
    """Rank successful models by macro F1, then accuracy, descending."""
    columns = ["rank", "model", "accuracy", "precision_macro", "recall_macro", "f1_macro",
               "precision_weighted", "recall_weighted", "f1_weighted", "roc_auc", "pr_auc",
               "matthews_corrcoef", "cohen_kappa", "log_loss", "status", "error"]
    if not metric_rows:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(metric_rows)
    frame["_f1_sort"] = frame["f1_macro"].fillna(-1)
    frame["_accuracy_sort"] = frame["accuracy"].fillna(-1)
    frame = frame.sort_values(["_f1_sort", "_accuracy_sort", "model"], ascending=[False, False, True])
    frame.insert(0, "rank", range(1, len(frame) + 1))
    frame = frame.drop(columns=["_f1_sort", "_accuracy_sort"])
    return frame.reindex(columns=columns)
