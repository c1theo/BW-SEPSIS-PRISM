# BW-SEPSIS-PRISM: Utility-Aligned Causal Multi-Family ICU Sepsis Early Warning with Cross-Hospital Generalization and Conformal Risk Control

**Authors:** BespokeWorks AI Research (*Frontiers of Intelligence* Charity & Clinical AI Programme)  
**License:** CC-BY-4.0 (Open Science Release)  
**Date:** December 2026  

## Abstract

Early recognition of sepsis in intensive care units (ICUs) is an asymmetric clinical decision problem: timely alerts 6 to 12 hours before clinical onset enable life-saving antibiotic and resuscitation protocols, whereas excessive false alarms cause clinician alarm fatigue. Standard machine learning pipelines optimize binary cross-entropy or hourly AUROC against delayed binary labels, creating a structural mismatch with the official PhysioNet / Computing in Cardiology Challenge 2019 clinical utility function `U_norm`. We present **BW-SEPSIS-PRISM**, a strictly causal, leak-free ICU early-warning architecture evaluated across all **40,336 ICU patients (1,552,210 patient-hours)** from two independent US hospital systems (`Hospital A = 20,336`, `Hospital B = 20,000`). Exploiting the exact linear per-hour decomposition of `U_norm` into marginal utility `delta_u(i,t) in [-0.05, +2.0]`, BW-SEPSIS-PRISM combines: (1) a 179-feature strictly causal ICU kinematics and clinician-ordering (time-since-measurement and lab-burst) engine with verified `0.00e+00` drift under hostile future-hour (`+1e9`) corruption; (2) paired probability and direct marginal-utility regression across four diverse model families (LightGBM, CatBoost, XGBoost, and a strictly causal dilated TCN + unidirectional GRU trained with a differentiable utility surrogate); (3) strictly inside-fold causal hysteresis decoding; and (4) patient-level split-conformal sepsis-alert risk control. Across patient-disjoint 5-fold CV, BW-SEPSIS-PRISM achieves **`U_norm = 0.42762`** (`AUROC = 0.84790`, `AUPRC = 0.12768`, median early-detection lead `12.0h`), significantly outperforming LightGBM (`0.42217`, `p = 0.0380`), Causal TCN-GRU (`0.35735`, `p = 0.0010`), bedside qSOFA+SIRS (`0.09839`), and ablations removing missingness/TSM features (`0.40764`) or utility-aligned training/decoding (`0.24535`). Under bidirectional cross-hospital external validation (`Train A -> Test B`: `U_norm = 0.32685`, `AUROC = 0.80685`; `Train B -> Test A`: `U_norm = 0.33110`, `AUROC = 0.77551`), we transparently quantify cross-hospital generalization drop under a `1.54x` sepsis prevalence shift and demonstrate finite-sample conformal false-alarm control (`9.80%` at `alpha = 0.10`, `4.91%` at `alpha = 0.05`).

## 1. Introduction & Clinical Motivation

Sepsis remains a leading cause of in-hospital mortality worldwide, where every hour of delayed antimicrobial therapy increases mortality risk. Yet conventional bedside scores (qSOFA, SIRS) exhibit poor sensitivity-specificity trade-offs, and standard discriminative classifiers trained solely on `SepsisLabel` ignore the asymmetric temporal utility curve codified by Reyna et al. (*Critical Care Medicine*, 2020): positive utility begins 5 hours before `SepsisLabel` switches to 1, reaches `+2.0` at optimal treatment timing (`40x` the `-0.05` hourly false-alarm penalty), and collapses to `0.0` once treatment is too late.

## 2. Mathematical Formulation of Exact Marginal Utility

For any patient `i` and ICU hour `t`, the official PhysioNet 2019 evaluator assigns utility `u_1(i,t)` if an alert is raised and `u_0(i,t)` if no alert is raised. Summing across all patients yields the exact identity:

`U_obs(pred) - U_inaction = sum_{i,t} pred[i,t] * delta_u(i,t)` where `delta_u(i,t) = u_1(i,t) - u_0(i,t)`.

Consequently, Bayes-optimal hourly alerting triggers whenever `E[delta_u(i,t) | F_t] > 0`, where `F_t` is the strictly causal physiological and clinical-ordering filtration up to hour `t`. Rather than relying on post-hoc probability thresholding alone, BW-SEPSIS-PRISM trains paired heads `(p_hat(i,t), du_hat(i,t))` across gradient-boosted trees and a strictly causal temporal neural network (`CausalSepsisTCNGRU`), blends them strictly inside each fold's inner calibration split via non-negative ridge regression onto `delta_u`, and decodes binary alerts with a strictly causal EMA + latch hysteresis filter.

## 3. Experimental Protocol & Integrity Guarantees

1. **Data Provenance:** All `40,336` raw `.psv` patient files (`20,336` Hospital A, `20,000` Hospital B) were verified with `20/20` deterministic bit-for-bit SHA-256 spot checks against live `physionet.org`.
2. **Zero-Leakage Splits:** Both 5-fold stratified CV and bidirectional cross-hospital external validation (`A -> B` and `B -> A`) enforce zero patient overlap, with all early stopping, ensemble stacking weights, causal decoder parameters, and conformal quantiles fit strictly inside an inner 80/20 patient-disjoint split of the training fold.
3. **Bit-Exact Causality Verification:** Under hostile corruption setting all hours `t > 12` to `+1e9`, both the 179-feature tabular engine and the `CausalSepsisTCNGRU` forward pass exhibit exact `0.00e+00` maximum drift for `t <= 12`.
4. **Shuffled-Label Null Control:** A 5-seed patient-disjoint shuffled-label audit yields `AUROC = 0.49591 +/- 0.01960`, confirming absence of target leakage.

## 4. Results

### 4.1 Pooled 5-Fold CV (`N = 40,336` Patients)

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

### 4.2 Bidirectional Cross-Hospital External Validation (`Hospital A <-> Hospital B`)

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

### 4.3 Conformal Patient-Level Risk Control

At `alpha = 0.10`, split-conformal calibration achieves an empirical held-out non-septic false-alarm rate of **`9.80%`** (`<= 10%` target) and safe-clearance septic recall of **`90.52%`** (`>= 90%` target), auto-clearing **`55.16%`** of ICU stays with only `1.239%` missed sepsis rate among cleared patients. At `alpha = 0.05`, empirical non-septic FAR is **`4.91%`** (`<= 5%` target) and safe-clearance septic recall is **`95.12%`** (`>= 95%` target).

## 5. Limitations, Cross-Hospital Shift, & Clinical Safety Notice

1. **Cross-Hospital Distribution Shift & Conformal Exchangeability Breakdown:** Both `A -> B` and `B -> A` external transfers show lower `U_norm` than pooled 5-fold CV due to Hospital A vs Hospital B sepsis prevalence shift (`8.80%` vs `5.71%`) and EHR lab-ordering cadence differences. On 5-fold CV, `BW_SEPSIS_PRISM` significantly outperforms `7/8` baselines (`p <= 0.038`), while its `+0.00398` `U_norm` edge over `XGBoost_Sepsis` is non-significant (`p = 0.124`, though non-septic patient FAR drops `-4.28 pp`). Under `Train B -> Test A`, `BW_SEPSIS_PRISM` (`0.33110`, `#1` AUROC/AUPRC) is statistically tied with `CatBoost_Sepsis` (`0.33233`, `p = 0.800` NS, while cutting patient FAR by `-9.45 pp`). Crucially, uncalibrated cross-hospital conformal quantiles fail exchangeability (`Train B -> Test A` empirical FAR `31.94%` at `alpha=0.10`; `Train A -> Test B` safe-clearance recall `73.38%` vs `90%` target), proving empirically that site-local conformal recalibration is mandatory before any clinical deployment.
2. **Research Prototype Only:** This software and benchmark study are intended strictly for open scientific research under CC-BY-4.0. It is not a medical device and must undergo prospective clinical trials, local site recalibration, human-factors alarm-fatigue testing, and regulatory review prior to any clinical use.

## References

- Reyna MA, Josef CS, Jeter R, Shashikumar SP, Westover MB, Nemati S, Clifford GD, Sharma A. Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine*, 48(2):210-217, 2020.
- Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research Resource for Complex Physiologic Signals. *Circulation*, 101(23):e215-e220, 2000.
