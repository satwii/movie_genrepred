from __future__ import annotations

import numpy as np


def _prf(tp, fp, fn):
    precision = np.divide(tp, tp + fp, out=np.zeros_like(np.asarray(tp, dtype=float)), where=(tp + fp) != 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(np.asarray(tp, dtype=float)), where=(tp + fn) != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(np.asarray(precision, dtype=float)), where=(precision + recall) != 0)
    return precision, recall, f1


def average_precision(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    scores = []
    for idx in range(y_true.shape[1]):
        truth = y_true[:, idx]
        positives = truth.sum()
        if positives == 0:
            continue
        order = np.argsort(-probabilities[:, idx])
        sorted_truth = truth[order]
        precision_at = np.cumsum(sorted_truth) / (np.arange(len(truth)) + 1)
        scores.append(float((precision_at * sorted_truth).sum() / positives))
    return float(np.mean(scores)) if scores else 0.0


def ranking_average_precision(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    values = []
    for truth, scores in zip(y_true, probabilities):
        relevant = np.flatnonzero(truth)
        if len(relevant) == 0:
            continue
        order = np.argsort(-scores)
        ranks = np.empty_like(order)
        ranks[order] = np.arange(len(order))
        contributions = []
        for idx in relevant:
            rank = ranks[idx]
            contributions.append(np.sum(truth[order[: rank + 1]]) / (rank + 1))
        values.append(float(np.mean(contributions)))
    return float(np.mean(values)) if values else 0.0


def precision_recall_at_k(y_true: np.ndarray, probabilities: np.ndarray, k: int = 3) -> tuple[float, float]:
    top = np.argpartition(-probabilities, kth=min(k - 1, probabilities.shape[1] - 1), axis=1)[:, :k]
    hits = np.take_along_axis(y_true, top, axis=1).sum(axis=1)
    precision = float(np.mean(hits / k))
    denominators = np.maximum(y_true.sum(axis=1), 1)
    recall = float(np.mean(hits / denominators))
    return precision, recall


def multilabel_metrics(y_true: np.ndarray, probabilities: np.ndarray, thresholds: np.ndarray | float = 0.5) -> dict:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_pred = (np.asarray(probabilities) >= np.asarray(thresholds)).astype(np.int32)
    tp = np.logical_and(y_true == 1, y_pred == 1).sum(axis=0)
    fp = np.logical_and(y_true == 0, y_pred == 1).sum(axis=0)
    fn = np.logical_and(y_true == 1, y_pred == 0).sum(axis=0)
    p_class, r_class, f_class = _prf(tp, fp, fn)
    p_micro, r_micro, f_micro = _prf(tp.sum(), fp.sum(), fn.sum())
    supports = y_true.sum(axis=0)
    weighted_f1 = float(np.average(f_class, weights=supports)) if supports.sum() else 0.0
    p3, r3 = precision_recall_at_k(y_true, probabilities, 3)
    return {
        "micro_precision": float(p_micro),
        "micro_recall": float(r_micro),
        "micro_f1": float(f_micro),
        "macro_precision": float(np.mean(p_class)),
        "macro_recall": float(np.mean(r_class)),
        "macro_f1": float(np.mean(f_class)),
        "weighted_f1": weighted_f1,
        "mean_average_precision": average_precision(y_true, probabilities),
        "hamming_loss": float(np.not_equal(y_true, y_pred).mean()),
        "label_ranking_average_precision": ranking_average_precision(y_true, probabilities),
        "precision_at_3": p3,
        "recall_at_3": r3,
        "per_class_precision": p_class.tolist(),
        "per_class_recall": r_class.tolist(),
        "per_class_f1": f_class.tolist(),
        "support": supports.astype(int).tolist(),
    }
