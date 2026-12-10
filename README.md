
# CircuitCheck

## Project Overview

CircuitCheck is a Track B computer vision application designed to screen close-up printed circuit board (PCB) crops for manufacturing defects.

The system standardizes input crops to `128 × 128` pixels and resizes them to `224 × 224` pixels for `MobileNetV2` classification. It recognizes six defect classes:

- `missing_hole`
- `mouse_bite`
- `open_circuit`
- `short`
- `spur`
- `spurious_copper`

It also recognizes the `pass` class.

CircuitCheck combines temperature-scaled confidence gating (`T = 1.5`, `τ = 0.5`) with a 50-component PCA reconstruction-error check (`pca_threshold = 31.0882`).

Uncertain, degraded, or out-of-distribution (OOD) inputs are refused and routed to manual inspection with the following message:

**"Uncertain inspection, send to manual QA bench."**

## Setup and Run Steps

### 1. Clone the Repository and Install Dependencies

```bash
git clone https://github.com/RameeshaZafar/circuitcheck
cd circuitcheck
pip install -r requirements.txt
```

### 2. Run the Streamlit Application

From the repository root, execute:

```bash
streamlit run app/app.py
```

### 3. Explore Evaluation Notebooks

Open the notebooks in the `notebooks/` directory to inspect or reproduce the evaluation steps.

Random seed `42` is set where applicable.

## Demo Link

- **Live Streamlit App:** https://circuitcheck.streamlit.app/

## Results Summary

### 1. Validation Results

Validation was performed on `3,637` samples.

Temperature scaling with `T = 1.5` improved calibration results compared with `T = 1.0`.

| Metric | T = 1.0 | T = 1.5 |
|---|---:|---:|
| Validation NLL | 1.087814 | 1.067723 |
| 10-bin Validation ECE | 0.0763 | 0.0349 |

With `T = 1.5` and `τ = 0.5`, the system achieved:

- **Accuracy when answering:** `82.35%`
- **Clean validation coverage:** `45.48%`

### 2. Single-Run Final Test Results

The final evaluation used `21,438` raw prediction rows and was performed once without post-hoc threshold tuning.

The clean test set contained `5,313` samples.

**Baseline Results**

| Model | Clean Test Accuracy |
|---|---:|
| CNN-alone (without refusal) | 58.84% |
| Logistic Regression | 58.84% |

**Full-System Results**

| Metric | Result |
|---|---:|
| Clean test coverage | 44.27% |
| Answered samples | 2,352 / 5,313 |
| Accuracy when answering | 82.82% |
| Faulty crops incorrectly marked Pass | 0.84% (37 / 4,404) |

**Answered Recall by Class**

| Defect Class | Answered Recall |
|---|---:|
| `missing_hole` | 98.58% |
| `spurious_copper` | 93.58% |
| `open_circuit` | 86.90% |
| `short` | 85.26% |
| `pass` | 85.24% |
| `spur` | 46.67% |
| `mouse_bite` | 19.18% |

**Refusal Rates on Degraded and OOD Inputs**

| Test Subset | Refusal Rate | Refused / Total |
|---|---:|---:|
| `degraded_glare` | 72.89% | 3,990 / 5,474 |
| `degraded_blur` | 95.71% | 5,085 / 5,313 |
| `degraded_darkness` | 64.41% | 3,422 / 5,313 |
| `ood_non_pcb` | 100.00% | 20 / 20 |
| `ood_unfamiliar_boards` | 100.00% | 5 / 5 |

### 3. User Testing

Three outside testers independently tested the live Streamlit application without assistance.

- **Successful testers:** `3 / 3` (100%)
- **Completion time:** `15–21 seconds`
- **Average completion time:** `18.7 seconds`

All testers successfully uploaded an image, understood the application output, and identified the appropriate QA action.

## Limitations

- The model was trained on one close-up PCB defect dataset and a particular board appearance.
- Wider board views, including `600 × 600` images, and previously unseen board styles may result in refusal or unreliable predictions.
- Severe blur, glare, and darkness can trigger the refusal mechanism.
- Fine-grained edge defects, particularly `mouse_bite` and `spur`, have lower answered recall.
- Clean test coverage is `44.27%`, meaning that more than half of clean test samples are directed to manual inspection.

CircuitCheck is designed to support human quality assurance, not replace manual inspection. Final manufacturing decisions should remain under human supervision.

## AI-Use Statement

AI tools were used to assist with code structuring, evaluation scripting, and report drafting. All outputs and reported metrics were verified by the team.

A synthetic AI-generated PCB image measuring `1024 × 1024` pixels was used strictly as an application-level refusal test case. It was not included in the training, validation, or test datasets.

## Team

- **Rameesha Zafar** — Team Lead
- **Hudda Farooq** — `Hudafarooq233`
- **Hamna Shehzad** — `Mohsin Shehzad`
