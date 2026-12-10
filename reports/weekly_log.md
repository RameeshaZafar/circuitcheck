\# CircuitCheck Weekly Log



\## Nov 28 – Nov 30, 2026 — Repository Setup \& Initial Logs

\- \*\*RameeshaZafar:\*\* Initialized repository (`Initial commit`), configured `.gitignore`, `requirements.txt`, and `README` skeleton, and created initial weekly, AI-use, and decisions logs (`Add initial weekly, AI-use, and decisions log files`).

\- \*\*Hudafarooq233:\*\* Added Day 1 Git notes (`Add Day 1 Git notes for Hudda`).

\- \*\*Mohsin Shehzad (Hamna):\*\* Set up Git and license documentation (`Add Git and licence notes for Hamna`).



\## Dec 5 – Dec 6, 2026 — Dataset Prep, EDA, Baselines \& Initial CNN

\- \*\*Mohsin Shehzad (Hamna):\*\* Added dataset README and EDA notebook (`Add dataset README and EDA notebook`) and data preparation script with board-grouped train/val/test splits (`Add data prep script and board-grouped train/val/test splits`).

\- \*\*Hudafarooq233:\*\* Added baseline evaluation notebook using Dummy Classifier and Logistic Regression (`Add Day 4 baseline notebook(Dummy Classifier and Logistic Regression)`).

\- \*\*RameeshaZafar:\*\* Built `MobileNetV2` model builder and Day 4 CNN training notebook (`Add MobileNetV2 model builder and Day 4 CNN training notebook`), exported CNN validation predictions, and added app flow sketch (`Export CNN validation predictions and add app flow sketch`).



\## Dec 8, 2026 — 128x128 Pipeline, Fine-Tuning \& D2 Data Summary

\- \*\*Mohsin Shehzad (Hamna):\*\* Added D2 data summary, updated data report draft, and set `128x128` crop parameter (`Add D2 data summary, update data report draft, and add 128x128 crop parameter`), renamed notes file to `.md` (`Rename Hamna notes file to md`), and confirmed `128x128` dataset, degradation helpers, and Day 6 data notes (`Add 128x128 dataset confirmation, degradation helpers, and Day 6 data notes`).

\- \*\*RameeshaZafar:\*\* Added `128x128` fine-tuned `MobileNetV2` training, augmentation, curves, and method draft (`Add 128x128 fine-tuned MobileNetV2 training, augmentation, curves, and method draft`).

\- \*\*Hudafarooq233:\*\* Added Day 5 evaluation metrics, missed-fault check, confusion matrix, and evaluation draft (`Add Day 5 evaluation metrices,missed-fault check, confusion matrix and evaluation draft`), plus Day 6 `128x128` fine-tuned CNN evaluation and comparison table (`Add Day 6 128x128 fine-tuned CNN evaluation and comparision table`).



\## Dec 9 – Dec 10, 2026 — Refusal Gates, Calibration, App, User Testing \& Single-Run Final Test

\- \*\*RameeshaZafar:\*\* Completed Day 7 PCA feature extraction, 95th-percentile threshold (`31.0882`), and refusal notebook; implemented calibration and refusal modules (`src/calibration.py`, `src/refusal.py`), packaged `models/circuitcheck.keras` and `models/pca\_refusal.joblib`, built single-pass `src/predict.py`, and pinned `requirements.txt` (`tensorflow-cpu==2.21.0`). Added `app/app.py` and `.streamlit/config.toml`, verified validation NLL/ECE across `T` (`T=1.5` optimal with `val NLL=1.067723`, `val ECE=0.0349`), froze `T=1.5` and `tau=0.5` in `models/config.json`, deployed the Streamlit app, and committed single-run final test raw predictions on Dec 10 (`Add single-run final test raw predictions`).

\- \*\*Hudafarooq233:\*\* Added Day 7 PCA refusal evaluation and histogram, Day 8 ECE/calibration-coverage plots and 4-row refusal ablation, updated `05\_evaluation\_hudda`, committed `reports/final\_test\_plan.md` prior to test execution, authored `reports/report\_evaluation.md` and `reports/error\_analysis.md`, and executed the single-run final test (`21,438` raw rows: `58.84%` CNN-alone and logistic regression test accuracy, `44.27%` clean coverage, `82.82%` accuracy when answering, `0.84%` faulty-marked-Pass, per-class recall/confusion matrix, and degraded/OOD refusal rates).

\- \*\*Mohsin Shehzad (Hamna):\*\* Recorded Day 7 OOD split counts, PCA notes, and updated data report (`Add Day 7 OOD split counts, PCA notes, and updated data report`), verified degraded test sets, ran live-app testing with 3 outside testers (`3/3` = `100.0%` success in `15s–21s`), and authored `reports/user\_testing.md` and `reports/responsible\_ai.md` (`Add completed 3-tester user testing report and Responsible AI report`).

