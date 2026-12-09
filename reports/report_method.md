# Methodology, Calibration, Refusal Policy, and Deployment

## 1. Introduction & Problem Scope
CircuitCheck assists quality assurance inspection on close-up printed circuit board (PCB) crops by classifying surface defects or `pass` while refusing unfamiliar, degraded, or low-confidence inputs so uncertain cases route to a human QA technician.

## 2. Model & Training Pipeline
### 2.1 Transfer Learning Backbone & Augmentation
- **Backbone:** `MobileNetV2` initialized with `imagenet` weights (`include_top=False`), paired with `GlobalAveragePooling2D`, `Dropout(0.2)`, and a 7-class `softmax` output head (`missing_hole`, `mouse_bite`, `open_circuit`, `short`, `spur`, `spurious_copper`, and `pass`).
- **Resolution & Scaling:** Crops are standardized at `128x128` to preserve defect context and resized to `224x224` before `Rescaling(scale=1.0 / 127.5, offset=-1.0)`.
- **Training-Only Augmentation:** `RandomFlip("horizontal_and_vertical")` and `RandomRotation(0.05)` are placed inside the model graph so they only transform images during training (`training=True`) and never alter validation or test inputs.

### 2.2 Two-Stage Training & Fine-Tuning
- **Stage 1 (Head Warmup):** The `MobileNetV2` base is frozen (`base_model.trainable = False`) for 5 epochs with `Adam(learning_rate=1e-3)` so the new classification head adapts without distorting pretrained features.
- **Stage 2 (Top-Layer Fine-Tuning):** `base_model.trainable = True` with all layers except the last ~30 layers kept frozen, recompiled with a low learning rate `Adam(learning_rate=1e-5)` for 5–10 epochs to refine PCB-specific features gently without catastrophic forgetting.

### 2.3 Single-Pass Inference (`src/predict.py`)
- Input images are validated (`32x32` to `4096x4096` px, `< 10 MB`), standardized to `128x128`, and resized to `224x224` for `models/circuitcheck.keras`.
- A dual-output Keras graph (`[global_avg_pool.output, model.output]`) computes both the 1,280-D feature vector (`training=False`, augmentation inactive) and class probabilities in a single forward pass.

## 3. Temperature Scaling (`src/calibration.py`)
- Scalar temperature `T` was evaluated on clean validation predictions only.
- On clean validation, `T = 1.0000` yielded `ECE = 0.0763` (unchanged from `0.0763` before scaling); temperature scaling did not improve calibration.

## 4. Two-Stage Refusal Rule (`src/refusal.py` & `models/config.json`)
- **Stage 1 (PCA Unfamiliarity — `src/pca_check.py`):** `StandardScaler` and `PCA(n_components=50, random_state=42)` are fitted strictly on 1,280-D training crop embeddings (`train.csv`). For query embedding $x$, standardized features $z = \text{scaler}(x)$ are projected and reconstructed as $\hat{z} = \text{PCA}^{-1}(\text{PCA}(z))$ with Euclidean reconstruction error $\|z - \hat{z}\|_2$. Inputs with `pca_score > 31.0882` (95th percentile on clean validation) are refused before classification and routed to manual QA.
- **Stage 2 (Calibrated Confidence):** Inputs passing Stage 1 with maximum calibrated class probability `< 0.4540` (tuned on validation to maximize accuracy when answering while keeping clean coverage `>= 70%`) are also refused and sent to manual QA.

## 5. Robustness Testing & Deployment (`app/app.py`, `.streamlit/config.toml`, `requirements.txt`)
- Degraded `val` and `test` copies (`glare`, `blur`, `darkness`) plus non-PCB and unfamiliar board samples are evaluated to stress-test predictions under realistic imaging shifts.
- `app/app.py` loads frozen artifacts once via `@st.cache_resource` (no startup retraining) and resolves paths relative to the repository root.
- `requirements.txt` uses `tensorflow-cpu` to stay comfortably within Streamlit Community Cloud's ~1 GB memory limit.