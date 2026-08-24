from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def binary_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = float(np.logical_and(y_true == 1, y_pred == 1).sum())
    fp = float(np.logical_and(y_true == 0, y_pred == 1).sum())
    fn = float(np.logical_and(y_true == 1, y_pred == 0).sum())
    return 0.0 if 2 * tp + fp + fn == 0 else (2 * tp) / (2 * tp + fp + fn)


def optimize_per_class_thresholds(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    grid: np.ndarray | None = None,
) -> np.ndarray:
    if y_true.shape != probabilities.shape:
        raise ValueError("Targets and probabilities must have identical shapes.")
    grid = np.asarray(grid if grid is not None else np.arange(0.10, 0.801, 0.05))
    thresholds = np.zeros(y_true.shape[1], dtype=np.float32)
    for label_idx in range(y_true.shape[1]):
        scores = [binary_f1(y_true[:, label_idx], probabilities[:, label_idx] >= threshold) for threshold in grid]
        thresholds[label_idx] = float(grid[int(np.argmax(scores))])
    return thresholds


def save_thresholds(path: str | Path, genres: list[str], thresholds: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {genre: round(float(threshold), 4) for genre, threshold in zip(genres, thresholds)}
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_thresholds(path: str | Path, genres: list[str]) -> np.ndarray:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return np.asarray([payload[genre] for genre in genres], dtype=np.float32)

