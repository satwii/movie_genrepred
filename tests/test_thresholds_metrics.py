import numpy as np

from cinesense.evaluation.metrics import multilabel_metrics
from cinesense.training.thresholds import optimize_per_class_thresholds


def test_threshold_optimization_per_class():
    truth = np.array([[1, 0], [1, 0], [0, 1], [0, 1]])
    probabilities = np.array([[0.7, 0.1], [0.8, 0.2], [0.4, 0.3], [0.35, 0.35]])
    thresholds = optimize_per_class_thresholds(truth, probabilities, np.array([0.25, 0.5, 0.75]))
    assert thresholds.tolist() == [0.5, 0.25]


def test_metrics_perfect_predictions():
    truth = np.array([[1, 0], [0, 1]])
    metrics = multilabel_metrics(truth, truth.astype(float), 0.5)
    assert metrics["micro_f1"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["hamming_loss"] == 0.0
