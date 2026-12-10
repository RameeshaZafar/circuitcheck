# CircuitCheck Method, Calibration, Refusal Policy & Deployment

## 1. Introduction
CircuitCheck is a close-up printed circuit board (PCB) optical inspection prototype designed to classify close-up crops across six defect types (`missing_hole`, `mouse_bite`, `open_circuit`, `short`, `spur`, `spurious_copper`) and `pass` while refusing unfamiliar, degraded, or low-confidence inputs and routing them to a manual QA bench.

## 2. Single-Pass Inference (`src/predict.py`)
- Validates file size (`<= 10 MB`) and image dimensions (`32x32` to `4096x4096` px), standardizes crop scale to `128x128` (`img_size = 128`), and resizes to `224x224` (`model_input_size = 224`) for `MobileNetV2` (`models/circuitcheck.keras`).
- Extracts both 1,280-D feature embeddings and class probabilities in a single forward pass using a dual-output Keras graph (`[global_avg_pool.output, model.output]`).

## 3. Temperature Calibration (`src/calibration.py`)
- Temperature `T` was evaluated on clean validation probabilities across `[0.5, 0.8, 1.0, 1.5, 2.0]`.
- `T = 1.5` achieved the lowest validation NLL (`1.067723` vs. `1.087814` at `T = 1.0`) and lowest 10-bin validation ECE (`0.0349` vs. `0.0763` at `T = 1.0`), replacing the earlier `T = 1.0000` value where optimizer stopping had left ECE unchanged.

## 4. Two-Stage Refusal Rule (`src/refusal.py` & `models/config.json`)
- **Stage 1 (PCA Unfamiliarity Gate):** Computes reconstruction error after `StandardScaler` + `PCA(n_components=50, random_state=42)` (fitted on training features only) and refuses when `pca_score > 31.0882` (95th percentile on clean validation).
- **Stage 2 (Confidence Gate):** Applies temperature scaling with `T = 1.5` and refuses when top calibrated probability `< 0.5` (`tau = 0.500`, selected on validation for `82.35%` accuracy when answering at `45.48%` clean coverage).

## 5. Deployment (`app/app.py`, `.streamlit/config.toml`, `requirements.txt`)
- Loads frozen artifacts once at startup via `@st.cache_resource` without retraining.
- Resolves paths relative to `Path(__file__).resolve()` and adds `src` to `sys.path` so execution works cleanly from the repository root.
- Uses `tensorflow-cpu==2.21.0` in `requirements.txt` to stay within Streamlit Community Cloud's ~1 GB memory limit, paired with a light industrial theme in `.streamlit/config.toml` and `time.perf_counter()` response-time reporting.