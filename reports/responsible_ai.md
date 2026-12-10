# Responsible AI & Data Report

## 1. Data & Domain Limitations
- CircuitCheck was trained and evaluated on a single close-up PCB defect dataset representing one board family/appearance and cropped regions rather than full board assemblies or diverse industrial manufacturing lines.
- Because the model standardizes crops to `128x128` (`224x224` `MobileNetV2` input) and was calibrated/thresholded on validation (`T = 1.5`, `tau = 0.5`, `pca_threshold = 31.0882`), wider board shots, unseen board styles, or heavy lighting/blur shifts can cause refusal or errors.
- Honest target gap: On validation (`n = 3,637`), accuracy when answering was `82.35%` at `T = 1.5, tau = 0.500` (and `67.32%` at `T = 1.0, tau = 0.4540`), below the `95%` target; degraded validation refusal was `60.24%` vs. `80%` target; on final test (`n = 5,313`), CNN-alone and logistic regression non-refusal accuracy were `58.84%` (below `90%`), with `82.82%` accuracy when answering at `44.27%` coverage.

## 2. Asymmetry of Harm
- **Shipping a faulty board (`faulty_marked_pass`):** Passing a defective PCB can cause downstream assembly failures, rework costs, or field malfunctions. Tracking `faulty_marked_pass` explicitly keeps this high-severity failure visible (`0.84%`, or `37 / 4,404` faulty crops on clean test; `3.31%` on prior validation).
- **Refusing or escalating a crop (`REFUSE` / false fault):** Routing an image to manual QA or flagging a defect adds inspection/rework effort, but is much safer than silently approving an uncertain or defective board without human review.

## 3. Per-Fault-Class Performance (Final Test, Answered Clean Crops `n_ans = 2,352` / Total `n_total = 5,313`)
| Class Name | Answered Recall | Answered Count (`n_ans`) | Overall Recall | Total Count (`n_total`) |
| :--- | ---: | ---: | ---: | ---: |
| `missing_hole` | `98.58%` | `563` | `74.30%` | `747` |
| `spurious_copper` | `93.58%` | `327` | `42.32%` | `723` |
| `open_circuit` | `86.90%` | `397` | `48.12%` | `717` |
| `short` | `85.26%` | `407` | `53.30%` | `651` |
| `pass` | `85.24%` | `332` | `31.13%` | `909` |
| `spur` | `46.67%` | `180` | `10.65%` | `789` |
| `mouse_bite` | `19.18%` | `146` | `3.60%` | `777` |

- `missing_hole`, `spurious_copper`, `open_circuit`, `short`, and `pass` achieve `85.24%`–`98.58%` recall on answered clean crops, whereas `mouse_bite` (`19.18%` answered recall) and `spur` (`46.67%` answered recall) have much lower recall and require careful manual QA oversight.

## 4. Safeguards
- **Two-stage refusal gate:** Automatically outputs `"Uncertain inspection, send to manual QA bench."` when `pca_score > 31.0882` or calibrated top probability `< 0.500` (`T = 1.5`). On final test, refusal reached `100.00%` on `ood_non_pcb` (`20/20`) and `ood_unfamiliar_boards` (`5/5`), and `72.89%` (`glare`), `95.71%` (`blur`), and `64.41%` (`darkness`) on degraded sets.
- **Human-in-the-loop notice:** Displays `"This tool supports human QA and does not replace it."` on the interface.
- **Input validation:** Safely rejects empty, oversized, or corrupted files with clear error messages without crashing.