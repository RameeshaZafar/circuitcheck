\# Final Test Plan (Run Once)



\## Frozen Configuration \& Thresholds

\- Config file: models/config.json (T = 1.0, pca\_threshold = 31.0882, tau = 0.4540, img\_size = 128, seed = 42)

\- Model \& PCA artifacts: models/circuitcheck.keras, models/pca\_refusal.joblib

\- Rule: Thresholds are frozen prior to running test evaluation and will not be modified after viewing results.



\## Test Datasets

1\. Clean test crops CSV (held-out test split).

2\. Degraded test crops: glare, blur, and darkness copies of the test split (confirmed with Hamna).

3\. Out-of-distribution (eval half only): non-PCB photos and unfamiliar board photos (ood\_tune\_eval\_split.csv where half == "eval").



\## Required Metrics \& Outputs

\- Raw predictions saved to CSV immediately upon running predict.

\- Baseline accuracy with no refusal (CNN alone) and logistic regression baseline on the same test set.

\- Full-system test metrics: coverage, accuracy when answering, and faulty-marked-Pass %.

\- Per-class recall and confusion matrix.

\- Refusal % on degraded (glare, blur, darkness), non-PCB (eval), and unfamiliar (eval) photos.

