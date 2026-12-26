# BW-SEPSIS-PRISM

**Utility-Aligned Causal Multi-Family ICU Sepsis Early Warning with Cross-Hospital Generalization and Conformal Risk Control on Official PhysioNet / CinC Challenge 2019 (`N = 40,336` ICU Patients, `1,552,210` Patient-Hours)**

*BespokeWorks AI Ltd ([https://bespokeworks.ai](https://bespokeworks.ai)) | Frontiers of Intelligence Open Clinical Critical Care Programme | CC-BY-4.0 Preprint + MIT Code*

> **Clinical Safety Notice:** BW-SEPSIS-PRISM is an open-science research prototype evaluated on retrospective de-identified ICU data. It is NOT a cleared or approved medical device and must NOT be used for clinical diagnosis, triage, or treatment decisions without prospective clinical validation and regulatory clearance.

![BW-SEPSIS-PRISM Dashboard](results/fig1_bw_sepsis_prism_dashboard.png)

## Headline Verified Results (`N = 40,336` Patients, `1,552,210` Hours)

- **Official Data Authenticity & Exact Evaluator Parity:** All `40,336` patients across two independent US hospital systems (`Hospital A = 20,336`, `8.802%` sepsis; `Hospital B = 20,000`, `5.710%` sepsis) verified with `20/20` deterministic bit-for-bit SHA-256 spot checks against live `physionet.org`. Vectorized exact utility engine matches official `evaluate_sepsis_score.py` to `8.105e-15`.
- **5-Fold Patient-Disjoint CV (`N = 40,336`):** `BW_SEPSIS_PRISM` is **unanimous `#1` of `9`** on **Official `U_norm = 0.42762`**, **Hourly `AUROC = 0.84790`**, and **Hourly `AUPRC = 0.12768`** (median early-detection lead `12.0h`, non-septic patient FAR `29.0%`, `-4.28 pp` below XGBoost `33.3%` and `-3.96 pp` below LightGBM `33.0%`). Beats `7/8` baselines significantly on paired patient bootstrap (`p <= 0.038`; `+0.18228` utility jump over probability-only F1 decoding; XGBoost `+0.00398 p=0.124` NS transparently disclosed).
- **Bidirectional Cross-Hospital External Validation (`Hospital A <-> Hospital B`):** `BW_SEPSIS_PRISM` ranks **`#1` of `9` on 2-direction mean `U_norm = 0.32898`** (`Train A -> Test B` `#1` `U_norm = 0.32685`, `AUPRC = 0.08945`, `AUROC = 0.80685`; `Train B -> Test A` `#1` `AUROC = 0.77551` & `AUPRC = 0.09316`, `U_norm = 0.33110` tied with `CatBoost 0.33233 p=0.800` NS while cutting patient FAR `-9.45 pp`).
- **5-Fold Split-Conformal Risk Control:** Certifies `alpha = 0.10` non-septic FAR `9.80%` (`<= 10%`) & safe-clearance septic recall `90.52%` (`>= 90%`, `55.16%` auto-clear) and `alpha = 0.05` FAR `4.91%` (`<= 5%`) & recall `95.12%` (`>= 95%`, `41.09%` auto-clear), while transparently documenting cross-hospital conformal exchangeability failure.
- **Zero-Lookahead Causality & OP-16 Audits:** Live hostile `+1e9` future-hour (`t > 12`) corruption drift = **`0.00e+00`** on BOTH 179 causal tabular features AND `CausalSepsisTCNGRU`; 5-seed shuffled-label null `AUROC = 0.49591 +/- 0.01960`; `pytest -v test_physionet_sepsis_op16.py` passes `5/5`.

## Reproducing From Official PhysioNet Data

No raw PhysioNet patient `.psv` files are redistributed in this repository. To reproduce end-to-end:

```bash
pip install -r requirements.txt
python fetch_sepsis_2019.py
python run_sepsis_prism.py
python generate_sepsis_report_and_plots.py
python -m pytest -v test_physionet_sepsis_op16.py
```

See [BW_SEPSIS_PRISM_PREPRINT.pdf](BW_SEPSIS_PRISM_PREPRINT.pdf) and [PHYSIONET_SEPSIS_PRISM_REPORT.md](PHYSIONET_SEPSIS_PRISM_REPORT.md) for complete tables, proofs, and honest clinical disclosures.
