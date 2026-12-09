# Single-pass inference pipeline: 128x128 standardization -> MobileNetV2 (GAP features + probs)
# -> PCA unfamiliarity check -> Temperature scaling -> Confidence threshold refusal.

from pathlib import Path
import json
import joblib
import numpy as np
from PIL import Image
import tensorflow as tf

from src.calibration import apply_temperature
from src.pca_check import unfamiliarity_score
from src.refusal import decide_refusal

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def load_artifacts(models_dir: Path = MODELS_DIR):
    """Load config.json, PCA joblib bundle, and build single-pass dual-output Keras model."""
    with open(models_dir / "config.json") as f:
        config = json.load(f)

    pca_bundle = joblib.load(models_dir / "pca_refusal.joblib")
    base_cls_model = tf.keras.models.load_model(models_dir / "circuitcheck.keras", safe_mode=False)

    gap_output = base_cls_model.get_layer("global_avg_pool").output
    dual_model = tf.keras.Model(
        inputs=base_cls_model.input,
        outputs=[gap_output, base_cls_model.output],
        name="circuitcheck_dual_inference",
    )
    return config, pca_bundle, dual_model


_ARTIFACTS = None


def _get_artifacts():
    global _ARTIFACTS
    if _ARTIFACTS is None:
        _ARTIFACTS = load_artifacts()
    return _ARTIFACTS


def predict(image: Image.Image | str | Path) -> tuple[str, float, str]:
    """
    Run full CircuitCheck prediction + safety refusal check on a single image.
    Returns (label_or_REFUSE, confidence, reason).
    """
    config, pca_bundle, dual_model = _get_artifacts()
    crop_size = int(config.get("img_size", 128))
    net_size = int(config.get("model_input_size", 224))

    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            rgb = im.convert("RGB")
    else:
        rgb = image.convert("RGB")

    # Standardize to 128x128 crop scale, then resize to 224x224 for MobileNetV2
    # (Model graph includes internal Rescaling(1/127.5, offset=-1.0), i.e., MobileNetV2 preprocess_input)
    crop_128 = rgb.resize((crop_size, crop_size), Image.Resampling.BILINEAR)
    net_224 = crop_128.resize((net_size, net_size), Image.Resampling.BILINEAR)
    arr = np.expand_dims(np.asarray(net_224, dtype=np.float32), axis=0)

    # Single forward pass for both 1,280-D features and raw class probabilities
    feats, raw_probs = dual_model.predict(arr, verbose=0)

    pca_score = float(unfamiliarity_score(feats, pca_bundle["scaler"], pca_bundle["pca"])[0])
    cal_probs = apply_temperature(raw_probs, float(config["T"]))[0]

    return decide_refusal(
        pca_score=pca_score,
        calibrated_probs=cal_probs,
        class_names=config["class_names"],
        pca_threshold=float(config["pca_threshold"]),
        tau=float(config["tau"]),
    )
