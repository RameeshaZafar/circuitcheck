# src/metrics.py
# Evaluation metrics for CircuitCheck: overall accuracy, per-class precision/recall/F1,
# confusion matrix, and safety-critical missed-fault ("faulty marked Pass") rate.

from typing import Sequence
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
) -> dict:
    """Compute overall accuracy, per-class precision/recall/F1, and confusion matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class_df = pd.DataFrame({
        "class": labels,
        "precision": np.round(prec, 4),
        "recall": np.round(rec, 4),
        "f1": np.round(f1, 4),
        "support": support,
    })
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": acc,
        "per_class": per_class_df,
        "confusion_matrix": cm,
    }


def count_faulty_marked_pass(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    pass_label: str = "pass",
) -> dict:
    """
    Count how many truly faulty boards were wrongly predicted as 'pass',
    both as an exact count and as a percentage of all faulty samples.
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    is_faulty = y_true_arr != pass_label
    total_faulty = int(np.sum(is_faulty))
    missed_faults = int(np.sum(is_faulty & (y_pred_arr == pass_label)))
    missed_pct = (missed_faults / total_faulty * 100.0) if total_faulty > 0 else 0.0

    return {
        "missed_faults_count": missed_faults,
        "total_faulty": total_faulty,
        "missed_faults_pct": round(missed_pct, 2),
    }


def save_confusion_matrix_plot(
    cm: np.ndarray,
    labels: Sequence[str],
    title: str,
    save_path: str,
) -> None:
    """Save a labeled confusion matrix plot with title and axis labels (SOP-8.7)."""
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=35, values_format="d")
    ax.set_title(title)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()