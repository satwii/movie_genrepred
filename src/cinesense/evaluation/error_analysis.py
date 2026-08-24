from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cinesense.evaluation.metrics import multilabel_metrics


def frequency_bands(y_train: np.ndarray) -> dict[str, np.ndarray]:
    counts = y_train.sum(axis=0)
    order = np.argsort(counts)
    bands = np.array_split(order, 3)
    return {"low": bands[0], "medium": bands[1], "high": bands[2]}


def band_report(y_true: np.ndarray, probabilities: np.ndarray, thresholds: np.ndarray, y_train: np.ndarray) -> dict:
    report = {}
    for name, indices in frequency_bands(y_train).items():
        report[name] = multilabel_metrics(y_true[:, indices], probabilities[:, indices], thresholds[indices])
    return report


def modality_disagreement(y_true, text_probs, image_probs, fusion_probs, thresholds):
    text = text_probs >= thresholds
    image = image_probs >= thresholds
    fusion = fusion_probs >= thresholds
    truth = y_true.astype(bool)
    text_exact = np.all(text == truth, axis=1)
    image_exact = np.all(image == truth, axis=1)
    fusion_exact = np.all(fusion == truth, axis=1)
    return {
        "text_only_correct": np.flatnonzero(text_exact & ~image_exact).tolist(),
        "image_only_correct": np.flatnonzero(image_exact & ~text_exact).tolist(),
        "fusion_corrects_both": np.flatnonzero(fusion_exact & ~text_exact & ~image_exact).tolist(),
        "fusion_damages_correct_text": np.flatnonzero(~fusion_exact & text_exact).tolist(),
        "fusion_damages_correct_image": np.flatnonzero(~fusion_exact & image_exact).tolist(),
    }
