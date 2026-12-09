# src/calibration.py
# Post-hoc temperature scaling calibration and Expected Calibration Error (ECE).

import numpy as np
from scipy.optimize import minimize


def probs_to_logits(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Convert softmax probabilities back to centered log-probabilities (logits)."""
    p = np.clip(probs, eps, 1.0)
    log_p = np.log(p)
    return log_p - np.mean(log_p, axis=1, keepdims=True)


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling T to probabilities and return calibrated probabilities."""
    logits = probs_to_logits(probs) / float(temperature)
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(logits)
    return exp_l / np.sum(exp_l, axis=1, keepdims=True)


def fit_temperature(val_probs: np.ndarray, val_y_true_ids: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on clean validation predictions by minimizing NLL."""
    logits = probs_to_logits(val_probs)
    y_idx = np.asarray(val_y_true_ids, dtype=np.int64)
    n = len(y_idx)

    def _nll(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        scaled = logits / t
        scaled = scaled - np.max(scaled, axis=1, keepdims=True)
        log_probs = scaled - np.log(np.sum(np.exp(scaled), axis=1, keepdims=True))
        return float(-np.mean(log_probs[np.arange(n), y_idx]))

    res = minimize(_nll, x0=np.array([0.0]), method="BFGS")
    return float(np.exp(res.x[0]))


def compute_ece(probs: np.ndarray, y_true_ids: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == np.asarray(y_true_ids)).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        if np.any(mask):
            bin_acc = np.mean(accuracies[mask])
            bin_conf = np.mean(confidences[mask])
            ece += (np.sum(mask) / n) * abs(bin_acc - bin_conf)
    return float(ece)