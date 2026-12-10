\# CircuitCheck AI Use Log



| Date | Contributor (GitHub / Team) | AI Tool or Synthetic Artifact | Purpose \& How Used | Human Verification, Limitations \& Data Boundaries |

| :--- | :--- | :--- | :--- | :--- |

| 2026-12-08 to 2026-12-09 | RameeshaZafar \& Team | Synthetic AI-generated PCB image (`1024x1024 px`) | Used as an out-of-distribution refusal test input during UI and app resilience testing to verify that non-real/unfamiliar images trigger manual QA routing even with high top-class confidence. | Strictly an app-level test case; never placed into train, validation, or final test datasets and never treated as real PCB inspection data. |

| 2026-12-09 to 2026-12-10 | RameeshaZafar | AI coding \& deployment assistant | Assisted with validation NLL/ECE temperature sweep (`T` in `\[0.5, 0.8, 1.0, 1.5, 2.0]`), `Path(\_\_file\_\_).resolve()` and `sys.path` resolution in `app/app.py`, `tensorflow-cpu==2.21.0` dependency sizing for Streamlit Community Cloud, and method/README structuring. | Verified every output against validation probability arrays, live app checks (`circuitcheck.streamlit.app`), and frozen `models/config.json` (`T=1.5, tau=0.5, pca\_threshold=31.0882`). |

| 2026-12-09 to 2026-12-10 | Hudafarooq233 | AI evaluation \& error-analysis assistant | Assisted with structuring single-run final test metric calculations, `reports/final\_test\_plan.md`, `reports/report\_evaluation.md`, and `reports/error\_analysis.md` from raw test outputs. | Executed once against frozen `models/config.json` with zero post-hoc threshold tuning; all reported metrics (`21,438` rows) come directly from the single test run. |

| 2026-12-09 to 2026-12-10 | Hamna Shehzad | AI documentation \& QA reporting assistant | Assisted with organizing `reports/user\_testing.md` (3 outside testers on live app only) and `reports/responsible\_ai.md` (data scope gaps, harm asymmetry, safeguards, and per-class test recall). | Reviewed for factual accuracy against outside-tester observations (no notebooks shown) and Hudda's final test recall table. |

