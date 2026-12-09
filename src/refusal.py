# src/refusal.py
# Combined out-of-distribution (PCA) and low-confidence refusal policy.

import numpy as np


def decide_refusal(
    pca_score: float,
    calibrated_probs: np.ndarray,
    class_names: list[str],
    pca_threshold: float = 31.0882,
    tau: float = 0.50,
) -> tuple[str, float, str]:
    """
    Apply CircuitCheck's two-stage refusal rule:
      1. Refuse if pca_score > pca_threshold (unfamiliar / non-PCB image).
      2. Refuse if max calibrated confidence < tau (ambiguous crop).
    Returns (label_or_REFUSE, confidence, reason).
    """
    probs = np.asarray(calibrated_probs, dtype=np.float64).ravel()
    best_idx = int(np.argmax(probs))
    confidence = float(probs[best_idx])
    pred_label = class_names[best_idx]

    if float(pca_score) > float(pca_threshold):
        return (
            "REFUSE",
            confidence,
            f"Unfamiliar image (PCA score {pca_score:.2f} > {pca_threshold:.2f})",
        )
    if confidence < float(tau):
        return (
            "REFUSE",
            confidence,
            f"Low confidence ({confidence:.2%} < {tau:.2%})",
        )
    return (pred_label, confidence, "Accepted")