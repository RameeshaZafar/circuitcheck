\# 4. Evaluation \& Error Analysis



\## 4.1 Evaluation Metrics \& Rationale

Because CircuitCheck is a quality-assurance screening system for printed circuit boards, overall accuracy alone is not enough—a model can reach moderate accuracy while still passing defective boards into downstream assembly. Every model is evaluated on the held-out validation boards (`03, 08, 17`; 3,637 crops total, including 3,021 faulty crops) using five metrics implemented in `src/metrics.py`:



1\. \*\*Overall Accuracy:\*\* Measures the fraction of all validation crops predicted with the exact right class across all 7 categories (`missing\_hole`, `mouse\_bite`, `open\_circuit`, `pass`, `short`, `spur`, `spurious\_copper`).

2\. \*\*Per-Class Precision:\*\* Measures how often a predicted label for a specific class is actually correct, showing how noisy alerts are for that class.

3\. \*\*Per-Class Recall:\*\* Measures what fraction of actual instances of a class the model successfully finds.

4\. \*\*Per-Class F1-Score:\*\* Combines precision and recall into a single score per class so trade-offs between false alarms and missed detections are visible side by side.

5\. \*\*Confusion Matrix \& Faulty-Marked-Pass Rate:\*\* The $7 \\times 7$ confusion matrix shows exact class-to-class misclassifications, while `count\_faulty\_marked\_pass()` reports both the count and percentage of truly faulty crops (`y\_true != "pass"`) wrongly predicted as `"pass"`—our primary safety-critical error mode.



\## 4.2 Checkpoint 1 (Day 5) Validation Results



\### Model Summary

| Model | Input Setup | Val Accuracy | Faulty Marked `pass` |

| :--- | :--- | ---: | :--- |

| `DummyClassifier` (`most\_frequent`) | — | `0.1694` | — |

| `LogisticRegression` (`max\_iter=150`) | `32x32` flattened | `0.4927` | `400 / 3,021` (`13.24%`) |

| `MobileNetV2` (frozen base, 6 epochs) | `32x32` crops resized to `224x224` | `0.4427` | `514 / 3,021` (`17.01%`) |



\### Per-Class Validation Metrics — `LogisticRegression` (`32x32` flattened)

| Class | Precision | Recall | F1 | Support |

| :--- | ---: | ---: | ---: | ---: |

| `missing\_hole` | 0.7987 | 0.7663 | 0.7822 | 492 |

| `mouse\_bite` | 0.3391 | 0.3333 | 0.3362 | 525 |

| `open\_circuit` | 0.4407 | 0.4223 | 0.4313 | 528 |

| `pass` | 0.4460 | 0.5227 | 0.4813 | 616 |

| `short` | 0.5101 | 0.4990 | 0.5045 | 507 |

| `spur` | 0.5637 | 0.5787 | 0.5711 | 489 |

| `spurious\_copper` | 0.3759 | 0.3312 | 0.3522 | 480 |



\### Per-Class Validation Metrics — `MobileNetV2` CNN (Day 4, Frozen Base)

| Class | Precision | Recall | F1 | Support |

| :--- | ---: | ---: | ---: | ---: |

| `missing\_hole` | 0.8880 | 0.8699 | 0.8789 | 492 |

| `mouse\_bite` | 0.3318 | 0.1352 | 0.1922 | 525 |

| `open\_circuit` | 0.4022 | 0.2727 | 0.3251 | 528 |

| `pass` | 0.4473 | 0.6753 | 0.5382 | 616 |

| `short` | 0.4278 | 0.4675 | 0.4467 | 507 |

| `spur` | 0.3867 | 0.1431 | 0.2090 | 489 |

| `spurious\_copper` | 0.2658 | 0.5083 | 0.3491 | 480 |



\## 4.3 Error Analysis \& Next Steps

\- \*\*Why `MobileNetV2` trails `LogisticRegression` right now:\*\* Initial crops were extracted at `32x32` and stretched to `224x224`, which blurs fine board features and leaves `MobileNetV2` with a frozen base after only 6 epochs. `LogisticRegression` currently achieves higher overall validation accuracy (`0.4927` vs. `0.4427`) and fewer missed faults (`13.24%` vs. `17.01%`).

\- \*\*Class-level confusion (`reports/confusion\_matrix\_day5.png`):\*\* `missing\_hole` is detected reliably (`0.8789` F1 on CNN), whereas fine edge/trace classes such as `mouse\_bite` (`0.1352` recall) and `spur` (`0.1431` recall) suffer heavy confusion with neighboring classes and `pass` (for example, `163` `mouse\_bite` crops predicted as `pass`, and `224` `spur` crops predicted as `spurious\_copper`).

\- \*\*Validation set caveat:\*\* Validation covers only 3 boards (`03, 08, 17`), so metric estimates carry variance. Next steps test `128x128` context-preserving crops, fine-tuning with augmentation, PCA unfamiliar-image filtering, and confidence calibration.

# 4. Evaluation & Error Analysis

## 4.1 Evaluation Metrics & Rationale
Because CircuitCheck is a quality-assurance screening system for printed circuit boards, overall accuracy alone is not enough—a model can reach moderate accuracy while still passing defective boards into downstream assembly. Every model is evaluated on the held-out validation boards (`03, 08, 17`; 3,637 crops total, including 3,021 faulty crops) using five metrics implemented in `src/metrics.py`:

1. **Overall Accuracy:** Measures the fraction of all validation crops predicted with the exact right class across all 7 categories (`missing_hole`, `mouse_bite`, `open_circuit`, `pass`, `short`, `spur`, `spurious_copper`).
2. **Per-Class Precision:** Measures how often a predicted label for a specific class is actually correct, showing how noisy alerts are for that class.
3. **Per-Class Recall:** Measures what fraction of actual instances of a class the model successfully finds.
4. **Per-Class F1-Score:** Combines precision and recall into a single score per class so trade-offs between false alarms and missed detections are visible side by side.
5. **Confusion Matrix & Faulty-Marked-Pass Rate:** The $7 \times 7$ confusion matrix shows exact class-to-class misclassifications, while `count_faulty_marked_pass()` reports both the count and percentage of truly faulty crops (`y_true != "pass"`) wrongly predicted as `"pass"`—our primary safety-critical error mode.

## 4.2 Checkpoint 1 (Day 5) Validation Results

### Model Summary
| Model | Input Setup | Val Accuracy | Faulty Marked `pass` |
| :--- | :--- | ---: | :--- |
| `DummyClassifier` (`most_frequent`) | — | `0.1694` | — |
| `LogisticRegression` (`max_iter=150`) | `32x32` flattened | `0.4927` | `400 / 3,021` (`13.24%`) |
| `MobileNetV2` (frozen base, 6 epochs) | `32x32` crops resized to `224x224` | `0.4427` | `514 / 3,021` (`17.01%`) |

### Per-Class Validation Metrics — `LogisticRegression` (`32x32` flattened)
| Class | Precision | Recall | F1 | Support |
| :--- | ---: | ---: | ---: | ---: |
| `missing_hole` | 0.7987 | 0.7663 | 0.7822 | 492 |
| `mouse_bite` | 0.3391 | 0.3333 | 0.3362 | 525 |
| `open_circuit` | 0.4407 | 0.4223 | 0.4313 | 528 |
| `pass` | 0.4460 | 0.5227 | 0.4813 | 616 |
| `short` | 0.5101 | 0.4990 | 0.5045 | 507 |
| `spur` | 0.5637 | 0.5787 | 0.5711 | 489 |
| `spurious_copper` | 0.3759 | 0.3312 | 0.3522 | 480 |

### Per-Class Validation Metrics — `MobileNetV2` CNN (Day 4/5, Frozen Base)
| Class | Precision | Recall | F1 | Support |
| :--- | ---: | ---: | ---: | ---: |
| `missing_hole` | 0.8880 | 0.8699 | 0.8789 | 492 |
| `mouse_bite` | 0.3318 | 0.1352 | 0.1922 | 525 |
| `open_circuit` | 0.4022 | 0.2727 | 0.3251 | 528 |
| `pass` | 0.4473 | 0.6753 | 0.5382 | 616 |
| `short` | 0.4278 | 0.4675 | 0.4467 | 507 |
| `spur` | 0.3867 | 0.1431 | 0.2090 | 489 |
| `spurious_copper` | 0.2658 | 0.5083 | 0.3491 | 480 |

## 4.3 Day 6 Comparison (`128x128` Fine-Tuned CNN vs. Day 5 Benchmarks)

### Model Comparison Table
| Model | Val Accuracy | Faulty Marked `pass` |
| :--- | ---: | :--- |
| `LogisticRegression` (Day 5, `32x32` flattened) | `0.4927` | `400 / 3,021` (`13.24%`) |
| `MobileNetV2` (Day 4/5, `32x32` frozen base) | `0.4427` | `514 / 3,021` (`17.01%`) |
| `MobileNetV2` (Day 6, `128x128` fine-tuned) | `0.5856` | `190 / 3,021` (`6.29%`) |

### Per-Class Validation Metrics — `MobileNetV2` CNN (Day 6, `128x128` Fine-Tuned)
| Class | Precision | Recall | F1 | Support |
| :--- | ---: | ---: | ---: | ---: |
| `missing_hole` | 0.9590 | 0.9512 | 0.9551 | 492 |
| `mouse_bite` | 0.4545 | 0.2857 | 0.3509 | 525 |
| `open_circuit` | 0.5304 | 0.6932 | 0.6010 | 528 |
| `pass` | 0.6564 | 0.5893 | 0.6210 | 616 |
| `short` | 0.5798 | 0.7022 | 0.6351 | 507 |
| `spur` | 0.5000 | 0.2761 | 0.3557 | 489 |
| `spurious_copper` | 0.4220 | 0.6083 | 0.4983 | 480 |

## 4.4 Error Analysis & Next Steps
- **Impact of `128x128` context crops + fine-tuning:** Moving from `32x32` to `128x128` crops and unfreezing the top ~30 layers of `MobileNetV2` at `1e-5` raised validation accuracy from `0.4427` to `0.5856` (`+0.1429`) and reduced faulty crops predicted as `pass` from `514` (`17.01%`) to `190` (`6.29%`).
- **Remaining challenges:** `mouse_bite` (`0.2857` recall) and `spur` (`0.2761` recall) remain the hardest classes because fine edge/protrusion cues are still subtle even at `128x128`, and validation spans 3 boards (`03, 08, 17`). Next steps evaluate robustness on degraded `val`/`test` copies (`glare`, `blur`, `darkness`), PCA unfamiliar-image detection, and confidence calibration.

## 4.5 Day 7 Out-of-Distribution (PCA) Refusal Evaluation
Using StandardScaler + PCA(n_components=50) fitted strictly on training 1,280-D embeddings and calibrated at the 95th percentile of clean validation reconstruction error (threshold = 31.0882):

| Evaluation Subset | Refused | Total | Refusal Rate |
| :--- | ---: | ---: | ---: |
| Clean Val PCB (expected ~5% false refusal) | 182 | 3,637 | 5.00% |
| Non-PCB Photos (eval half, target $\ge 80\%$) | 20 | 20 | 100.00% |
| Unfamiliar Boards (eval half) | 5 | 5 | 100.00% |
| Degraded Val — Glare | 525 | 3,637 | 14.43% |
| Degraded Val — Blur | 3,033 | 3,637 | 83.39% |
| Degraded Val — Darkness | 1,012 | 3,637 | 27.83% |

- *Key Takeaway (reports/pca_scores_hist_day7.png):* All held-out non-PCB photos (100%) and unfamiliar board crops (100%) fall above the 31.09 reconstruction-error threshold and are refused prior to defect classification[cite: 9]. Heavy blur also triggers high refusal (83.39%), protecting downstream QA from out-of-focus captures.

## 4.6 Confidence Calibration & Combined Refusal Ablation (Day 8)
- **Expected Calibration Error (10 bins):** `0.0763` before temperature scaling and `0.0763` after temperature scaling ($T = 1.0000$), with reliability and accuracy-vs.-coverage curves saved in `reports/calibration_and_coverage_day8.png` and calibrated confidence threshold $\tau = 0.4540$ selected on clean validation ($\ge 70\%$ coverage target).

| Policy | Clean Coverage % | Acc When Answering % | Faulty Marked Pass % | Degraded Refusal % | Non-PCB Refusal % | Unfamiliar Board Refusal % |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| 1. Baseline (No refusal) | `100.00` | `58.56` | `190/3021 (6.29%)` | `0.00` | `0.0` | `0.0` |
| 2. PCA only (`score <= 31.0882`) | `95.00` | `57.51` | `179/3021 (5.93%)` | `41.88` | `100.0` | `100.0` |
| 3. Confidence only (`conf >= 0.4540`) | `74.62` | `68.35` | `109/3021 (3.61%)` | `28.96` | `20.0` | `40.0` |
| 4. Both (PCA + Confidence) | `70.17` | `67.32` | `100/3021 (3.31%)` | `60.24` | `100.0` | `100.0` |

- **Takeaway:** Confidence-only thresholding reaches `68.35%` accuracy when answering but misses `80.0%` of non-PCB photos and `60.0%` of unfamiliar boards; PCA-only catches `100.0%` of non-PCB and unfamiliar boards but leaves more ambiguous faulty crops (`5.93%` faulty-marked-Pass). Combining both gates achieves `100.0%` non-PCB and unfamiliar-board refusal, `60.24%` degraded refusal, `67.32%` accuracy when answering at `70.17%` coverage, and reduces faulty-marked-Pass to `3.31%` (`100/3021`).
