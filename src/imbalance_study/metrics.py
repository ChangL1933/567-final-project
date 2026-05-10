from __future__ import annotations

import numpy as np


def binary_predictions(proba: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (proba >= threshold).astype(np.int64)


def precision_recall_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[float, float, float]:
    y_true = y_true.astype(np.int64)
    y_pred = y_pred.astype(np.int64)

    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))

    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return precision, recall, f1


def pr_auc_score(y_true: np.ndarray, proba: np.ndarray) -> float:
    order = np.argsort(-proba)
    y_sorted = y_true[order].astype(np.int64)

    positives = np.sum(y_sorted == 1)
    if positives == 0:
        return 0.0

    tp = 0.0
    fp = 0.0
    recall_points = [0.0]
    precision_points = [1.0]

    for label in y_sorted:
        if label == 1:
            tp += 1.0
        else:
            fp += 1.0
        recall_points.append(tp / positives)
        precision_points.append(tp / (tp + fp))

    recall = np.array(recall_points, dtype=np.float64)
    precision = np.array(precision_points, dtype=np.float64)
    return float(np.trapezoid(precision, recall))


def summarize_binary_metrics(
    y_true: np.ndarray,
    proba: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    preds = binary_predictions(proba, threshold=threshold)
    precision, recall, f1 = precision_recall_f1(y_true, preds)
    pr_auc = pr_auc_score(y_true, proba)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": pr_auc,
    }
