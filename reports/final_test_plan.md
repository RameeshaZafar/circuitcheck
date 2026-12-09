# Final Test Plan (Single Run)

## Frozen Artifacts & Thresholds
- `models/config.json`: `T = 1.5`, `tau = 0.500`, `pca_threshold = 31.0882`, `img_size = 128`, `model_input_size = 224`, `seed = 42`
- `models/circuitcheck.keras` and `models/pca_refusal.joblib`
- **Lock-in rule:** Thresholds (`T = 1.5`, `tau = 0.500`, `pca_threshold = 31.0882`) are frozen prior to running final test inference. The test evaluation runs **once** and is reported as-is with no post-hoc threshold tuning.

## Selected Operating Pair Rationale
- Selected **`T = 1.5, tau = 0.500`** over `T = 1.0, tau = 0.4540` because validation NLL improves (`1.067723` vs. `1.087814`), 10-bin validation ECE improves (`0.0349` vs. `0.0763`), and validation accuracy when answering rises from `67.32%` to `82.35%` while maintaining `45.48%` clean coverage and routing uncertain crops to manual QA.

## Test Subsets
1. Clean test crops (`5,313` rows): `/content/drive/MyDrive/circuitcheck_splits_128/test.csv`
2. Degraded test sets (`5,313` blur rows in `/content/drive/MyDrive/pcb_degraded_128/blur/test_blur.csv`, `5,313` darkness rows in `/content/drive/MyDrive/pcb_degraded_128/darkness/test_darkness.csv`, and `1,837` matched glare test images under `/content/drive/MyDrive/pcb_degraded_128/glare/images`, confirmed with Hamna)
3. Eval half (`half == "eval"`, `25` rows: `20` `non_pcb` and `5` `unfamiliar_boards`) of `/content/drive/MyDrive/pcb_unfamiliar_ood/ood_tune_eval_split.csv`

## Required Metrics & Artifacts
- Save raw predictions CSV immediately (`reports/final_test_raw_predictions.csv` / `outputs/final_test_raw_predictions.csv`)
- CNN-alone accuracy (without refusal) and logistic regression baseline accuracy on clean test
- Full-system test coverage, accuracy when answering, and faulty-marked-Pass %
- Per-class recall and confusion matrix
- Refusal % on degraded (`glare`, `blur`, `darkness`), non-PCB (`eval`), and unfamiliar (`eval`) photos