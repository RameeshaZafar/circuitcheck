# 3. Methodology: Model & Training Pipeline

## 3.1 Transfer Learning Backbone & Augmentation
- **Backbone:** `MobileNetV2` initialized with `imagenet` weights (`include_top=False`), paired with `GlobalAveragePooling2D`, `Dropout(0.2)`, and a 7-class `softmax` output head.
- **Resolution & Scaling:** Crops are extracted at `128x128` to preserve defect context and resized to `224x224` before `Rescaling(scale=1.0 / 127.5, offset=-1.0)`.
- **Training-Only Augmentation:** `RandomFlip("horizontal_and_vertical")` and `RandomRotation(0.05)` are placed inside the model graph so they only transform images during training (`training=True`) and never alter validation or test inputs.

## 3.2 Two-Stage Training & Fine-Tuning
- **Stage 1 (Head Warmup):** The `MobileNetV2` base is frozen (`base_model.trainable = False`) for 5 epochs with `Adam(learning_rate=1e-3)` so the new classification head adapts without distorting pretrained features.
- **Stage 2 (Top-Layer Fine-Tuning):** `base_model.trainable = True` with all layers except the last ~30 layers kept frozen, recompiled with a low learning rate `Adam(learning_rate=1e-5)` for 5–10 epochs to refine PCB-specific features gently without catastrophic forgetting.

## 3.3 Robustness & Safety Fallback Design
- Degraded `val` and `test` copies (`glare`, `blur`, `darkness`) plus non-PCB and unfamiliar board samples are evaluated to stress-test predictions under realistic imaging shifts and route uncertain cases to manual QA inspection.