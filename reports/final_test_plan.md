\# Final Test Plan (Run Once)



\## Frozen Configuration \& Thresholds

\- Config file: `models/config.json` (`T = 1.0`, `pca\_threshold = 31.0882`, `tau = 0.4540`, `class\_names` in label order, `img\_size = 128`, `model\_input\_size = 224`, `seed = 42`)

\- Frozen model \& PCA artifacts: `models/circuitcheck.keras` and `models/pca\_refusal.joblib`

\- Governance rule: This final test is run once after freezing `models/config.json`; thresholds are not tuned or altered after inspecting test outputs.



\## Test Datasets

1\. Clean held-out test crops CSV (`<INSERT\_TEST\_CSV\_PATH>`).

2\. Degraded test crops: `glare`, `blur`, and `darkness` copies of the test crops (verified with Hamna prior to running).

3\. Out-of-distribution (`eval` half only): held-out `eval` non-PCB images and unfamiliar board images.



\## Metrics \& Outputs Recorded

\- Raw predictions saved to CSV (`<INSERT\_RAW\_TEST\_PREDICTIONS\_CSV\_PATH>`) prior to metric aggregation.

\- Baseline accuracy with no refusal (CNN alone) and logistic regression baseline accuracy on the same test set.

\- Full-system test performance: coverage, accuracy when answering, and faulty-marked-Pass %.

\- Per-class recall and confusion matrix.

\- Refusal % across degraded (`glare`, `blur`, `darkness`), non-PCB (`eval`), and unfamiliar (`eval`) test subsets.

