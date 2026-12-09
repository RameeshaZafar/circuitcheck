# CircuitCheck — Close-Up PCB Defect Inspection with Refusal Gates

## Demo link
- Live Streamlit App: `<INSERT_STREAMLIT_CLOUD_URL>`

## Model Summary
CircuitCheck classifies close-up PCB crops (`128x128` crop standardization, `224x224` `MobileNetV2` input) into `missing_hole`, `mouse_bite`, `open_circuit`, `short`, `spur`, `spurious_copper`, or `pass`, and refuses uncertain inputs using a 50-component PCA reconstruction-error gate (`threshold = 31.0882`) and a calibrated confidence gate (`tau = 0.4540`, `T = 1.0`).

## Results Summary
- **Validation (tuned/evaluated on val):** `70.17%` clean coverage, `67.32%` accuracy when answering, `3.31%` (`100/3021`) faulty-marked-Pass, `60.24%` degraded refusal, `100.0%` non-PCB refusal, `100.0%` unfamiliar board refusal, and 10-bin ECE `0.0763` (temperature scaling did not improve calibration).
- **Final Test (single run):** `<INSERT_FINAL_TEST_SUMMARY_LINE>`.
- **User Testing:** `3/3` (`100.0%`) outside testers completed the task and correctly interpreted outputs (`15s`–`21s`).

## Limitations & Responsible Use
This tool supports human QA and does not replace it. It is trained on one close-up PCB defect dataset/board family, misses certain target thresholds (`67.32%` val accuracy when answering vs. `95%` target; `60.24%` val degraded refusal vs. `80%` target), and routes uncertain inputs to the manual QA bench.

## AI Use
AI tools were used during development and deployment troubleshooting, and a synthetic AI-generated PCB image was used solely as an app-level refusal test case (not training or evaluation data). Full details are recorded in `reports/ai_use_log.md`.