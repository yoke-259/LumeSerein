"""Compute sentiment metrics using the same class order for all models."""

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from .constants import LABELS

CLASS_IDS = np.arange(len(LABELS))


def macro_f1(targets: np.ndarray, probabilities: np.ndarray) -> float:
    return float(f1_score(targets, probabilities.argmax(axis=1), labels=CLASS_IDS, average="macro", zero_division=0))


def classification_metrics(targets: np.ndarray, probabilities: np.ndarray) -> dict:
    predictions = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=CLASS_IDS, zero_division=0,
    )
    return {
        "macro_f1": float(f1.mean()),
        "accuracy": float(accuracy_score(targets, predictions)),
        "per_class": {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(LABELS)
        },
        "confusion_matrix": confusion_matrix(targets, predictions, labels=CLASS_IDS).tolist(),
    }
