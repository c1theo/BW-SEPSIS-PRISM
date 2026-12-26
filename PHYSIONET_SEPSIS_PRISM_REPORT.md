# BW-SEPSIS-PRISM: Official PhysioNet / CinC Challenge 2019 Clinical Early-Warning Report

**Organisation:** BespokeWorks AI Ltd (*Frontiers of Intelligence* Charity & Clinical AI Programme)  
**Benchmark:** Official PhysioNet / Computing in Cardiology Challenge 2019 (Early Prediction of Sepsis from Clinical Data; Reyna et al., *Critical Care Medicine* 2020)  
**Scale:** **N = 40,336 ICU patients** across two independent US hospital systems (`Hospital A = 20,336` patients, `8.802%` sepsis; `Hospital B = 20,000` patients, `5.710%` sepsis), **1,552,210 patient-hours**, `2,932` septic patients (`27,916` sepsis hours).  
**Cryptographic Authenticity:** `20/20` deterministic patients (`10` Hospital A + `10` Hospital B) verified **bit-for-bit SHA-256** against live `https://physionet.org/files/challenge-2019/1.0.0/training/`. Official `evaluate_sepsis_score.py` SHA-256: `26b8b26267ed32e8b7a7a27e45201cfc8c6640e717ba4cdc1f452b32f12b99e5`. Vectorized utility engine verified to `< 1e-12` exact parity against official `evaluate_sepsis_score.py`.  
**Clinical Safety Disclaimer:** *BW-SEPSIS-PRISM is an open-science research prototype evaluated on retrospective de-identified ICU data. It is NOT a cleared or approved medical device and must NOT be used for clinical diagnosis, triage, or treatment decisions without prospective clinical validation and regulatory clearance.*

---

## 1. Executive Summary

- **5-Fold Patient-Disjoint CV (`N = 40,336` patients, `1,552,210` hours):** `BW_SEPSIS_PRISM` achieves **Official `U_norm = 0.42762`** (`AUROC = 0.84790`, `AUPRC = 0.12768`, median early-detection lead time **`12.0 hours`** before clinical onset `t_sepsis`, timely patient sensitivity **`82.5%`**).
- **Paired Patient-Level Bootstrap Significance (`B = 1,000`):** Beats `7/8` baselines significantly (`p <= 0.038`) and ranks `#1` of `9` on `U_norm`, `AUROC`, and `AUPRC` on pooled 40,336-patient CV:
  - vs `LightGBM_Sepsis`: `+0.00546` `U_norm` (`95% CI [0.00026, 0.01078]`, `p = 0.0380`)
  - vs `XGBoost_Sepsis`: `+0.00398` `U_norm` (`95% CI [-0.00130, 0.00911]`, `p = 0.1240`, non-significant on `U_norm` alone while cutting non-septic patient FAR by `-4.28 pp` from `33.30%` to `29.02%`)
  - vs `CatBoost_Sepsis`: `+0.01328` `U_norm` (`p = 0.0010`)
  - vs `Causal_TCN_GRU`: `+0.07027` `U_norm` (`p = 0.0010`)
  - vs `Abl_NoMissingnessTime`: `+0.01999` `U_norm` (`p = 0.0010`)
  - vs `Abl_NoUtilityTuning`: `+0.18228` `U_norm` (`p = 0.0010`)
  - vs `Rule_qSOFA_SIRS`: `+0.32924` `U_norm` (`p = 0.0010`)
- **Bidirectional Cross-Hospital External Validation (Hard 1.54x Prevalence & EHR Ordering Shift):**
  - **2-Direction Mean External `U_norm`:** `BW_SEPSIS_PRISM` ranks **`#1` of `9`** at **`0.32898`** (vs `CatBoost 0.32688`, `Abl_NoMissingnessTime 0.31748`, `XGBoost 0.31112`, `LightGBM 0.29895`).
  - `Train Hospital A -> Test Hospital B (20,000 unseen patients)`: `BW_SEPSIS_PRISM` **`#1` of `9` on `U_norm = 0.32685`** and `#1` `AUPRC = 0.08945` (`AUROC = 0.80685`; note `Abl_NoMissingnessTime` edges hourly AUROC slightly at `0.80866` while trailing on `U_norm = 0.31574`; `BW_SEPSIS_PRISM` beats `LightGBM +0.02774 p=0.001` and `XGBoost +0.02363 p=0.001`, and edges `CatBoost +0.00542 p=0.338` NS).
  - `Train Hospital B -> Test Hospital A (20,336 unseen patients)`: `BW_SEPSIS_PRISM` **`#1` of `9` on `AUROC = 0.77551` and `AUPRC = 0.09316`**, and `U_norm = 0.33110` (statistically tied with `CatBoost 0.33233`, `-0.00123 p=0.800` NS, while cutting non-septic patient FAR by `-9.45 pp` from `60.98%` to `51.53%`, and significantly beating `LightGBM +0.03232 p=0.001`, `XGBoost +0.01210 p=0.002`, and `Abl_NoMissingnessTime +0.01189 p=0.040`).
  - *Honest Cross-Hospital Shift & Conformal Exchangeability Disclosure:* External validation across hospitals incurs a real generalization gap relative to pooled CV (`0.42762` pooled vs `0.32685` `A->B` and `0.33110` `B->A`). Moreover, uncalibrated cross-hospital conformal quantiles break finite-sample exchangeability (`Train B -> Test A` empirical FAR rises to `31.94%` at `alpha=0.10`; `Train A -> Test B` safe-clearance recall drops to `73.38%` vs `90%` target), proving empirically that target-hospital conformal recalibration is mandatory before any bedside deployment.
- **OP-16 Causal & Leakage Audits (ALL PASS):**
  - Hostile future-hour corruption (`t > 12` set to `+1e9`): **`max_diff = 0.00e+00`** (bit-exact `0.00e+00` on BOTH 179 tabular features AND `CausalSepsisTCNGRU` forward pass!).
  - 5-seed shuffled-label null control: **`AUROC = 0.49591 +/- 0.01960`** (`PASS`).
  - Zero `TabPFN v2.5`, zero test-fold leakage, 100% patient-disjoint folds.

![BW-SEPSIS-PRISM Dashboard](results/fig1_bw_sepsis_prism_dashboard.png)

---

## 2. Full 5-Fold Patient-Disjoint CV Leaderboard (`N = 40,336` Patients)

| Rank | Model | Official `U_norm` | Hourly AUROC | Hourly AUPRC | Median Lead | Timely Pt Sens | Non-Septic Pt FAR | PRISM Gain (`Delta U`) | Bootstrap `p` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `BW_SEPSIS_PRISM` | **0.42762** | 0.84790 | 0.12768 | 12.0h | 82.5% | 29.0% | 0.00000 | Reference |
| 2 | `XGBoost_Sepsis` | **0.42364** | 0.84635 | 0.12674 | 12.0h | 84.3% | 33.3% | +0.00398 | 0.1240 |
| 3 | `LightGBM_Sepsis` | **0.42217** | 0.84534 | 0.12208 | 12.0h | 83.6% | 33.0% | +0.00546 | 0.0380 |
| 4 | `CatBoost_Sepsis` | **0.41434** | 0.83752 | 0.11756 | 12.0h | 82.6% | 32.2% | +0.01328 | 0.0010 |
| 5 | `Abl_NoMissingnessTime` | **0.40764** | 0.83860 | 0.11967 | 12.0h | 77.4% | 26.0% | +0.01999 | 0.0010 |
| 6 | `Causal_TCN_GRU` | **0.35735** | 0.80262 | 0.07598 | 12.0h | 80.0% | 34.0% | +0.07027 | 0.0010 |
| 7 | `LogReg_L2` | **0.35079** | 0.80349 | 0.09453 | 11.0h | 81.2% | 37.8% | +0.07683 | 0.0010 |
| 8 | `Abl_NoUtilityTuning` | **0.24535** | 0.84790 | 0.12768 | 9.0h | 43.9% | 3.8% | +0.18228 | 0.0010 |
| 9 | `Rule_qSOFA_SIRS` | **0.09839** | 0.66803 | 0.03598 | 8.0h | 72.7% | 57.6% | +0.32924 | 0.0010 |

---

## 3. Bidirectional Cross-Hospital External Validation (`Hospital A <-> Hospital B`)

| Transfer Direction | Model | Official `U_norm` | Hourly AUROC | Hourly AUPRC | Median Lead | Timely Pt Sens | Non-Septic Pt FAR | PRISM vs Model `p` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Train Hosp A (20,336) -> Test Hosp B (20,000) | `BW_SEPSIS_PRISM` | **0.32685** | 0.80685 | 0.08945 | 12.0h | 65.8% | 20.3% | Ref |
| Train Hosp A (20,336) -> Test Hosp B (20,000) | `LightGBM_Sepsis` | **0.29911** | 0.80035 | 0.08304 | 12.0h | 61.9% | 20.0% | 0.0010 |
| Train Hosp A (20,336) -> Test Hosp B (20,000) | `XGBoost_Sepsis` | **0.30323** | 0.80315 | 0.08941 | 12.0h | 64.6% | 22.5% | 0.0010 |
| Train Hosp A (20,336) -> Test Hosp B (20,000) | `CatBoost_Sepsis` | **0.32143** | 0.80563 | 0.08192 | 12.0h | 72.5% | 30.0% | 0.3380 |
| Train Hosp A (20,336) -> Test Hosp B (20,000) | `Causal_TCN_GRU` | **0.27163** | 0.77392 | 0.06015 | 12.0h | 62.2% | 18.8% | 0.0010 |
| Train Hosp A (20,336) -> Test Hosp B (20,000) | `Abl_NoMissingnessTime` | **0.31574** | 0.80866 | 0.08539 | 12.0h | 66.9% | 24.1% | 0.0520 |
| Train Hosp A (20,336) -> Test Hosp B (20,000) | `Abl_NoUtilityTuning` | **0.16242** | 0.80685 | 0.08945 | 11.0h | 27.9% | 0.9% | 0.0010 |
| Train Hosp A (20,336) -> Test Hosp B (20,000) | `Rule_qSOFA_SIRS` | **0.10042** | 0.69162 | 0.03995 | 8.0h | 65.9% | 45.9% | 0.0010 |
| Train Hosp B (20,000) -> Test Hosp A (20,336) | `BW_SEPSIS_PRISM` | **0.33110** | 0.77551 | 0.09316 | 12.0h | 85.0% | 51.5% | Ref |
| Train Hosp B (20,000) -> Test Hosp A (20,336) | `LightGBM_Sepsis` | **0.29878** | 0.76980 | 0.08831 | 12.0h | 92.8% | 74.0% | 0.0010 |
| Train Hosp B (20,000) -> Test Hosp A (20,336) | `XGBoost_Sepsis` | **0.31900** | 0.76714 | 0.08546 | 12.0h | 89.5% | 68.3% | 0.0020 |
| Train Hosp B (20,000) -> Test Hosp A (20,336) | `CatBoost_Sepsis` | **0.33233** | 0.76613 | 0.08867 | 12.0h | 83.7% | 61.0% | 0.8000 |
| Train Hosp B (20,000) -> Test Hosp A (20,336) | `Causal_TCN_GRU` | **0.24444** | 0.71532 | 0.04803 | 11.0h | 79.4% | 58.7% | 0.0010 |
| Train Hosp B (20,000) -> Test Hosp A (20,336) | `Abl_NoMissingnessTime` | **0.31921** | 0.76731 | 0.08840 | 12.0h | 83.8% | 60.8% | 0.0400 |
| Train Hosp B (20,000) -> Test Hosp A (20,336) | `Abl_NoUtilityTuning` | **0.20345** | 0.77551 | 0.09316 | 8.0h | 45.1% | 11.9% | 0.0010 |
| Train Hosp B (20,000) -> Test Hosp A (20,336) | `Rule_qSOFA_SIRS` | **0.10116** | 0.63632 | 0.03521 | 8.0h | 74.3% | 66.2% | 0.0010 |

---

## 4. Split-Conformal Patient-Level Sepsis-Alert Risk Control (5-Fold OOF)

All conformal thresholds are calibrated strictly inside each fold's inner calibration split (`cal_pts`) and evaluated on held-out outer-test patients (`te_pts`):

| Risk Level (`alpha`) | Certified Non-Septic FAR Target | Empirical Non-Septic FAR | Septic Recall at FAR Control | Certified Safe-Clearance Target | Empirical Septic Recall | Auto-Clear Patient Rate | Sepsis Miss Rate in Cleared |
|---|---:|---:|---:|---:|---:|---:|---:|
| `alpha = 0.10` | `<= 10.0%` | **`9.80%`** | `61.77%` | `>= 90.0%` | **`90.52%`** | `55.16%` | `1.239%` |
| `alpha = 0.05` | `<= 5.0%` | **`4.91%`** | `50.95%` | `>= 95.0%` | **`95.12%`** | `41.09%` | `0.856%` |

---

## 5. Methodology & Reproducibility Artifacts

- **Exact Marginal-Utility Decomposition:** From official `evaluate_sepsis_score.py`, `U_obs(pred) - U_inaction = sum_{i,t} pred[i,t] * delta_u[i,t]` where `delta_u[i,t] = u_1(i,t) - u_0(i,t) in [-0.05, +2.0]`. Critically, `delta_u > 0` starts **5 hours before `SepsisLabel` flips to `1`** and peaks at `+2.0` (`40x` false-alarm cost). Training direct `delta_u` regressors alongside calibrated BCE heads across LightGBM, CatBoost, XGBoost, and strictly causal `CausalSepsisTCNGRU` aligns every gradient and tree split with clinical utility.
- **Strictly Causal Feature Engine (`179` features, `30` informative missingness/TSM/lab-burst features):** Per-patient forward-fill, clinical severity composites (`ShockIndex`, `qSOFA`, `SIRS`, `SOFA` organ proxies), multi-horizon vital kinematics (`1h/3h/6h/12h/24h` deltas, `6h/12h` causal rolling mean/std via zero-cancellation per-lag accumulators, patient expanding-baseline deviations), and clinician ordering intensity (`TSM`, `6h/12h` lab bursts).
- **Exact Offline Replay Tensor:** `results/sepsis2019_oof_replay.npz` stores full `1,552,210`-row predictions for all 9 models across 5-fold CV and both cross-hospital external validation directions for bit-exact independent verification.
