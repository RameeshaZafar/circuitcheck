# Decisions Log

## 2026-12-09 — Freeze Temperature and Confidence Threshold (`T = 1.5`, `tau = 0.500`) Prior to Single-Run Final Test

* **Decision:** Set `T = 1.5` and `tau = 0.500` in `models/config.json` (keeping `pca\\\_threshold = 31.0882`) and lock these values before executing the single-pass final test evaluation.
* **Evidence (Validation, n = 3,637):** Sweeping `T` over `\\\[0.5, 0.8, 1.0, 1.5, 2.0]` showed `T = 1.5` achieved the lowest validation NLL (`1.067723` vs. `1.087814` at `T = 1.0`) and lowest 10-bin ECE (`0.0349` vs. `0.0763`). Pairing `T = 1.5` with `tau = 0.500` yields `82.35%` validation accuracy when answering at `45.48%` clean coverage (compared to `67.32%` accuracy at `70.17%` coverage for `T = 1.0, tau = 0.4540`, or `90.19%` accuracy at `34.20%` coverage for `tau = 0.600`).
* **Trade-off \& Guardrail:** Accepts lower clean coverage than the `>= 70%` validation benchmark in exchange for much stronger calibration and answer accuracy on QA crops, with uncertain samples routed to manual QA. Values are frozen and will not be adjusted after seeing test results.

