# CircuitCheck Evaluation Report

## 1. Frozen Configuration & Evaluation Protocol
- **Frozen configuration (`models/config.json`):** `T = 1.5`, `pca_threshold = 31.0882`, `tau = 0.5`, `class_names = ['missing_hole', 'mouse_bite', 'open_circuit', 'pass', 'short', 'spur', 'spurious_copper']`, `img_size = 128`, `model_input_size = 224`, `seed = 42`.
- **Frozen artifacts:** `models/circuitcheck.keras` and `models/pca_refusal.joblib`.
- **Single-run test discipline:** `reports/final_test_plan.md` was committed prior to running test inference. The final test set (`21,438` total rows across clean test, degraded sets, and `eval` OOD splits) was executed once with no post-hoc threshold tuning.

## 2. Validation Calibration, Threshold Tuning & Ablation (Validation Only)
Because `T = 1.5` and `tau = 0.500` were selected on the validation split (`n = 3,637`), validation metrics are optimistic relative to final test performance:
- **Validation NLL & ECE across temperature `T`:**
  - `T = 0.5`: Val NLL = `1.461019`, Val ECE (10-bin) = `0.2194`
  - `T = 0.8`: Val NLL = `1.152763`, Val ECE (10-bin) = `0.1270`
  - `T = 1.0`: Val NLL = `1.087814`, Val ECE (10-bin) = `0.0763`
  - `T = 1.5`: Val NLL = `1.067723`, Val ECE (10-bin) = `0.0349` (lowest validation NLL and ECE; earlier `T = 1.0000` result was due to optimizer stopping early)
  - `T = 2.0`: Val NLL = `1.109534`, Val ECE (10-bin) = `0.0905`
- **Validation candidate thresholds at `T = 1.5`:**
  - `tau = 0.400`: `61.95%` clean coverage, `71.95%` accuracy when answering
  - `tau = 0.454`: `52.10%` clean coverage, `77.68%` accuracy when answering
  - `tau = 0.500` (selected): `45.48%` clean coverage, `82.35%` accuracy when answering
  - `tau = 0.550`: `39.68%` clean coverage, `86.42%` accuracy when answering
  - `tau = 0.600`: `34.20%` clean coverage, `90.19%` accuracy when answering
- **4-Row Validation Ablation (Prior `T = 1.0, tau = 0.4540`, `n = 3,021` evaluated / `n = 3,637` val):**
  - Baseline (no refusal): `100.00%` clean coverage, `58.56%` accuracy when answering, `6.29%` (`190/3021`) faulty-marked-Pass, `0.00%` degraded refusal, `0.0%` non-PCB refusal, `0.0%` unfamiliar board refusal.
  - PCA only (`pca_score <= 31.0882`): `95.00%` clean coverage, `57.51%` accuracy when answering, `5.93%` (`179/3021`) faulty-marked-Pass, `41.88%` degraded refusal, `100.0%` non-PCB refusal, `100.0%` unfamiliar board refusal.
  - Confidence only (`conf >= 0.4540`): `74.62%` clean coverage, `68.35%` accuracy when answering, `3.61%` (`109/3021`) faulty-marked-Pass, `28.96%` degraded refusal, `20.0%` non-PCB refusal, `40.0%` unfamiliar board refusal.
  - Combined (PCA + Confidence): `70.17%` clean coverage, `67.32%` accuracy when answering, `3.31%` (`100/3021`) faulty-marked-Pass, `60.24%` degraded refusal, `100.0%` non-PCB refusal, `100.0%` unfamiliar board refusal.

## 3. Single-Run Final Test Results (`21,438` Raw Rows; `7,124.9s` Save; `10,423.3s` Total Runtime)
- **Raw predictions output:** `reports/final_test_raw_predictions.csv` (and `outputs/final_test_raw_predictions.csv`).
- **Non-refusal baselines on clean test (`n = 5,313`):**
  - CNN-alone accuracy (no refusal): `58.84%`
  - Logistic Regression baseline accuracy: `58.84%`
- **Full-system performance on clean test (`T = 1.5, tau = 0.5, pca_threshold = 31.0882`):**
  - Coverage: `44.27%` (`2,352 / 5,313`)
  - Accuracy when answering: `82.82%`
  - Faulty-marked-Pass %: `0.84%` (`37 / 4,404` faulty crops)

### Per-Class Recall on Clean Test (`n_ans = 2,352` Answered Crops; `n_total = 5,313`)
| Class Name | Answered Recall | Answered Count (`n_ans`) | Overall Recall | Total Count (`n_total`) |
| :--- | ---: | ---: | ---: | ---: |
| `missing_hole` | `98.58%` | `563` | `74.30%` | `747` |
| `mouse_bite` | `19.18%` | `146` | `3.60%` | `777` |
| `open_circuit` | `86.90%` | `397` | `48.12%` | `717` |
| `pass` | `85.24%` | `332` | `31.13%` | `909` |
| `short` | `85.26%` | `407` | `53.30%` | `651` |
| `spur` | `46.67%` | `180` | `10.65%` | `789` |
| `spurious_copper` | `93.58%` | `327` | `42.32%` | `723` |

### Confusion Matrix on Answered Clean Test Crops (`n = 2,352`; Rows = True, Cols = Pred)
Order: `['missing_hole', 'mouse_bite', 'open_circuit', 'pass', 'short', 'spur', 'spurious_copper']`
```text
[[555   0   1   6   1   0   0]
 [  0  28  36   7  27  14  34]
 [  0   1 345   8  24   0  19]
 [  5   0   5 283   5   2  32]
 [  1   0  45   9 347   2   3]
 [  0  18  33   7   6  84  32]
 [  0   0  17   0   3   1 306]]

### Refusal Rates on Degraded, Non-PCB, and Unfamiliar Test Subsets
* **Degraded & OOD refusal rates (`T = 1.5`, `tau = 0.500`, `pca_threshold = 31.0882`):**
  * `degraded_glare`: `72.89%` (`3,990 / 5,474`)
  * `degraded_blur`: `95.71%` (`5,085 / 5,313`)
  * `degraded_darkness`: `64.41%` (`3,422 / 5,313`)
  * `ood_non_pcb`: `100.00%` (`20 / 20`)
  * `ood_unfamiliar_boards`: `100.00%` (`5 / 5`)

## 4. Target Assessment Against Project Benchmarks
* **Met targets:**
  * **Faulty-marked-Pass (`<= 5%` target):** Met (`0.84%`, `37/4,404` on clean test; `3.31%` on prior validation).
  * **Out-of-distribution refusal (`non_pcb` & `unfamiliar_boards`):** `100.00%` (`20/20` and `5/5`) on test eval split.
* **Not met targets:**
  * **Accuracy when answering (`95%` target):** Not met (`82.82%` clean test accuracy when answering).
  * **Non-refusal accuracy (`90%` target):** Not met (`58.84%` CNN-alone / logistic regression non-refusal test accuracy).
  * **Degraded refusal (`80%` target):** Mixed / not met across all subsets (`72.89%` glare, `95.71%` blur, and `64.41%` darkness refusal rates).