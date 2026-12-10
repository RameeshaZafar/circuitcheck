# CircuitCheck — Close-Up PCB Defect Inspection with Refusal Gates

## Demo link
- Live Streamlit App: `https://circuitcheck.streamlit.app/`

## Model Summary
CircuitCheck inspects close-up PCB crops (`128x128` crop standardization, `224x224` `MobileNetV2` input) across `missing_hole`, `mouse_bite`, `open_circuit`, `short`, `spur`, `spurious_copper`, and `pass`, using a frozen model (`models/circuitcheck.keras`), a 50-component PCA reconstruction-error detector (`models/pca_refusal.joblib`, `pca_threshold = 31.0882`), and temperature-scaled confidence gating (`T = 1.5`, `tau = 0.5`, `seed = 42`).

## Results Summary
- **Validation (tuned/evaluated on val, `n = 3,637`):** `T = 1.5` achieved `val NLL = 1.067723` and 10-bin `val ECE = 0.0349` (vs. `val NLL = 1.087814` and `val ECE = 0.0763` at `T = 1.0`); `T = 1.5, tau = 0.500` yielded `45.48%` clean coverage and `82.35%` accuracy when answering.
- **Single-Run Final Test (`21,438` raw rows):** CNN-alone accuracy `58.84%`, Logistic Regression baseline accuracy `58.84%`, full-system clean-test coverage `44.27%` (`2,352/5,313`), accuracy when answering `82.82%`, faulty-marked-Pass `0.84%` (`37/4,404`), and refusal rates of `72.89%` (`glare`), `95.71%` (`blur`), `64.41%` (`darkness`), `100.00%` (`ood_non_pcb`, `20/20`), and `100.00%` (`ood_unfamiliar_boards`, `5/5`).
- **User Testing:** `3/3` (`100.0%`) outside testers completed the live-app task independently in `15s`–`21s` (`18.7s` average).

## Limitations & Responsible Use
This tool supports human QA and does not replace it. It is trained on a single close-up PCB defect dataset/board family, misses certain target thresholds (`82.82%` clean test accuracy when answering vs. `95%` target; `58.84%` non-refusal accuracy vs. `90%` target; `64.41%`–`95.71%` degraded test refusal vs. `80%` degraded target on val), and routes uncertain inputs to the manual QA bench.

## AI Use
AI tools were used during development, evaluation, and deployment troubleshooting, and a synthetic AI-generated PCB image was used strictly as an app-level refusal test case (not training or evaluation data). See `reports/ai_use_log.md` for full entries.