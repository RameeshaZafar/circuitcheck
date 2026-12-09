# src/pca_check.py
# PCA-based out-of-distribution (unfamiliar photo) detector using 1,280-D CNN embeddings.

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import numpy as np


def fit_pca(train_feats: np.ndarray, n_components: int = 50, seed: int = 42):
    """Fit StandardScaler and PCA strictly on training PCB embeddings."""
    scaler = StandardScaler().fit(train_feats)  # TRAIN ONLY
    pca = PCA(n_components=n_components, random_state=seed)
    pca.fit(scaler.transform(train_feats))
    return scaler, pca


def unfamiliarity_score(feats: np.ndarray, scaler: StandardScaler, pca: PCA) -> np.ndarray:
    """Compute Euclidean PCA reconstruction error per image (high = unfamiliar)."""
    z = scaler.transform(feats)
    recon = pca.inverse_transform(pca.transform(z))
    return np.linalg.norm(z - recon, axis=1)


def choose_threshold(clean_val_scores: np.ndarray, percentile: float = 95.0) -> float:
    """Pick acceptance threshold on clean validation scores (95th percentile -> ~95% accepted)."""
    return float(np.percentile(clean_val_scores, percentile))