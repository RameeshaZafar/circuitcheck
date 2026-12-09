# Day 1 Notes - Hamna Shehzad

## What a Dataset Licence Is
- A dataset licence is the permission rule that states how a dataset can be used, shared, modified, or published.

## Why We Check the Licence Before Using Data
- It tells us whether we are allowed to use the PCB images for university coursework and a public demo.
- Checking early avoids legal or academic issues and tells us if we need to switch to a backup dataset before training begins.

## 2.6 Out-of-Distribution (Non-PCB & Unfamiliar Board) Evaluation Split (Day 7)
- **Total OOD set (`50` images):** Stored on Google Drive under `/content/drive/MyDrive/pcb_unfamiliar_ood` and indexed in `ood_tune_eval_split.csv` with source notes and a deterministic 50/50 `tune` / `eval` split (`seed=42`) so evaluation never reuses tuning samples:
  - **`non_pcb` (`40` images):** `20` in `tune` and `20` in `eval` (everyday non-PCB reference images with documented sources).
  - **`unfamiliar_boards` (`10` images):** `5` in `tune` and `5` in `eval` (circuit board images outside the training board set with documented sources).
- **Degraded evaluation sets:** Paired with the Day 6 degraded validation splits (`val_glare.csv`, `val_blur.csv`, `val_darkness.csv`) in `/content/drive/MyDrive/pcb_degraded_128` to test PCA reconstruction error across lighting and blur shifts without modifying raw training/validation crops.