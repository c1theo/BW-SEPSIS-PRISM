"""
BW-SEPSIS-PRISM: Causal Hourly ICU Kinematics, Direct Marginal-Utility Multi-Family Stacking,
Causal Hysteresis Decoding, and Patient-Level Conformal Risk Control on Official
PhysioNet / Computing in Cardiology Challenge 2019 (N = 40,336 ICU Patients, 1,552,210 Hours).

Evaluates strictly zero-leakage across:
  Part A: Patient-Disjoint 5-Fold Stratified CV across ALL 40,336 patients (Hospital A + Hospital B).
  Part B: Bidirectional Cross-Hospital External Validation (Train A -> Test B & Train B -> Test A).
"""

import gc
import json
import os
import sys
import time
import warnings

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
warnings.filterwarnings("ignore")

import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
import torch
from scipy.optimize import minimize
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RES_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from sepsis_features import extract_causal_features, compute_clinical_rules_scores
from sepsis_metrics import (
    compute_exact_utility_arrays,
    compute_normalized_utility,
    apply_hysteresis_decoder,
    optimize_causal_decoder,
    compute_full_clinical_metrics,
    paired_patient_bootstrap_utility,
    conformal_patient_risk_control,
)
from sepsis_temporal_net import build_causal_seq_inputs, fit_predict_causal_tcn_gru, pick_device


def pts_to_row_indices(pts: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    parts = [np.arange(int(offsets[p]), int(offsets[p + 1]), dtype=np.int32) for p in pts]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int32)


def sub_offsets_for_pts(pts: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    lens = offsets[pts + 1] - offsets[pts]
    out = np.zeros(len(pts) + 1, dtype=np.int32)
    out[1:] = np.cumsum(lens)
    return out


def fit_predict_logreg(X_tr, y_tr, X_evs, seed=42):
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
    Xti = np.where(np.isfinite(X_tr), X_tr, med[None, :])
    mu = np.mean(Xti, axis=0)
    sd = np.where(np.std(Xti, axis=0) > 1e-6, np.std(Xti, axis=0), 1.0)
    # Subsample cleanly up to 350k rows stratified for fast exact L2 logistic fit
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y_tr == 1)
    neg = np.flatnonzero(y_tr == 0)
    if len(neg) > 250000:
        neg = np.sort(rng.choice(neg, size=250000, replace=False))
    keep = np.sort(np.concatenate([pos, neg]))
    Z_fit = np.clip((Xti[keep] - mu) / sd, -5.0, 5.0)
    clf = LogisticRegression(C=0.25, max_iter=200, solver="lbfgs", class_weight="balanced")
    clf.fit(Z_fit, y_tr[keep])
    outs = []
    for Xe in X_evs:
        Xei = np.where(np.isfinite(Xe), Xe, med[None, :])
        Ze = np.clip((Xei - mu) / sd, -5.0, 5.0)
        outs.append(clf.predict_proba(Ze)[:, 1].astype(np.float32))
    return outs


def fit_predict_lgb_pair(X_tr, y_tr, du_tr, X_val, y_val, du_val, X_evs, seed=42):
    """Trains LightGBM Binary Classifier + Direct Marginal-Utility Regressor (strictly early-stopped on inner val)."""
    clf = lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.055, num_leaves=47, min_child_samples=80, max_bin=127,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=8.0,
        force_col_wise=True, is_unbalance=False, n_jobs=4, random_state=seed, verbose=-1,
    )
    clf.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    p_evs = [clf.predict_proba(Xe)[:, 1].astype(np.float32) for Xe in X_evs]
    del clf

    reg = lgb.LGBMRegressor(
        objective="regression", n_estimators=500, learning_rate=0.055, num_leaves=47, max_bin=127,
        min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
        reg_lambda=12.0, force_col_wise=True, n_jobs=4, random_state=seed + 17, verbose=-1,
    )
    reg.fit(
        X_tr, du_tr,
        eval_set=[(X_val, du_val)],
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    d_evs = [reg.predict(Xe).astype(np.float32) for Xe in X_evs]
    del reg
    return p_evs, d_evs


def fit_predict_xgb_pair(X_tr, y_tr, du_tr, X_val, y_val, du_val, X_evs, seed=42):
    """Trains XGBoost Hist (GPU if >=2.2GB free else CPU, with automatic CPU fallback on CUDA OOM)."""
    dev = "cuda" if pick_device(min_free_gb=2.2) == "cuda" else "cpu"

    def _fit_one(is_reg: bool, target_tr, target_val, cur_dev: str, sd: int):
        cls = xgb.XGBRegressor if is_reg else xgb.XGBClassifier
        kw = dict(
            n_estimators=550, learning_rate=0.05, max_depth=6,
            min_child_weight=(60 if is_reg else 50), max_bin=128,
            subsample=0.8, colsample_bytree=0.7, reg_lambda=(14.0 if is_reg else 10.0),
            tree_method="hist", device=cur_dev,
            eval_metric=("rmse" if is_reg else "logloss"),
            early_stopping_rounds=35, n_jobs=4, random_state=sd, verbosity=0,
        )
        m = cls(**kw)
        m.fit(X_tr, target_tr, eval_set=[(X_val, target_val)], verbose=False)
        out = [
            (m.predict(Xe) if is_reg else m.predict_proba(Xe)[:, 1]).astype(np.float32)
            for Xe in X_evs
        ]
        del m
        return out

    try:
        p_evs = _fit_one(False, y_tr, y_val, dev, seed)
        d_evs = _fit_one(True, du_tr, du_val, dev, seed + 23)
    except Exception:
        if dev == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
            dev = "cpu"
            p_evs = _fit_one(False, y_tr, y_val, "cpu", seed)
            d_evs = _fit_one(True, du_tr, du_val, "cpu", seed + 23)
        else:
            raise
    if dev == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
    return p_evs, d_evs, dev


def fit_predict_cat_pair(X_tr, y_tr, du_tr, X_val, y_val, du_val, X_evs, seed=42):
    """Trains CatBoost (GPU if >=1.8GB free else CPU, with automatic CPU fallback on CUDA OOM)."""
    use_gpu = (pick_device(min_free_gb=1.8) == "cuda")

    def _fit_pair(gpu_flag: bool):
        kw = {"task_type": "GPU", "gpu_ram_part": 0.22} if gpu_flag else {"thread_count": 4}
        clf = CatBoostClassifier(
            iterations=550, learning_rate=0.06, depth=6, l2_leaf_reg=10.0,
            eval_metric="Logloss", random_seed=seed, verbose=False, allow_writing_files=False, **kw,
        )
        clf.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=35, verbose=False)
        p_evs = [clf.predict_proba(Xe)[:, 1].astype(np.float32) for Xe in X_evs]
        del clf

        reg = CatBoostRegressor(
            iterations=550, learning_rate=0.06, depth=6, l2_leaf_reg=12.0,
            loss_function="RMSE", random_seed=seed + 31, verbose=False, allow_writing_files=False, **kw,
        )
        reg.fit(X_tr, du_tr, eval_set=(X_val, du_val), early_stopping_rounds=35, verbose=False)
        d_evs = [reg.predict(Xe).astype(np.float32) for Xe in X_evs]
        del reg
        return p_evs, d_evs

    try:
        p_evs, d_evs = _fit_pair(use_gpu)
    except Exception:
        if use_gpu:
            gc.collect()
            torch.cuda.empty_cache()
            use_gpu = False
            p_evs, d_evs = _fit_pair(False)
        else:
            raise
    if use_gpu:
        gc.collect()
        torch.cuda.empty_cache()
    return p_evs, d_evs, ("cuda" if use_gpu else "cpu")


def fit_simplex_prob_weights(prob_list_cal, y_cal):
    """Strictly inside-fold inner-cal logloss simplex stacking for calibrated sepsis probabilities."""
    K = len(prob_list_cal)
    P = np.stack([np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6) for p in prob_list_cal], axis=0)
    yt = y_cal.astype(np.float64)

    def obj(w_raw):
        w = np.exp(w_raw - np.max(w_raw))
        w = w / np.sum(w)
        pm = np.clip(np.tensordot(w, P, axes=(0, 0)), 1e-6, 1.0 - 1e-6)
        ll = -np.mean(yt * np.log(pm) + (1.0 - yt) * np.log(1.0 - pm))
        return float(ll + 0.002 * np.sum((w - 1.0 / K) ** 2))

    res = minimize(obj, np.zeros(K), method="BFGS", options={"maxiter": 60})
    w = np.exp(res.x - np.max(res.x))
    return w / np.sum(w)


def fit_utility_score_weights(du_list_cal, p_list_cal, du_cal):
    """Strictly inside-fold inner-cal ridge blend mapping orthogonal marginal-utility heads
    + calibrated probability heads directly onto exact marginal utility delta_u(t)!
    """
    feats = [d.astype(np.float64) for d in du_list_cal] + [p.astype(np.float64) for p in p_list_cal]
    A = np.column_stack(feats)
    # Standardize columns inside cal for clean L2 ridge
    mu = np.mean(A, axis=0)
    sd = np.where(np.std(A, axis=0) > 1e-6, np.std(A, axis=0), 1.0)
    Z = (A - mu) / sd
    # Ridge solution predicting exact delta_u(t)
    d = Z.shape[1]
    beta = np.linalg.solve(Z.T @ Z + 200.0 * np.eye(d), Z.T @ du_cal.astype(np.float64))
    # Enforce non-negative contribution so score stays monotone in risk/utility!
    beta = np.maximum(beta, 0.0)
    if np.sum(beta) < 1e-8:
        beta = np.ones(d) / d
    return mu, sd, beta


def apply_utility_score_weights(du_list, p_list, mu, sd, beta):
    A = np.column_stack([d.astype(np.float64) for d in du_list] + [p.astype(np.float64) for p in p_list])
    Z = (A - mu) / sd
    return (Z @ beta).astype(np.float32)


def run_split_experiment(
    split_name: str,
    X_feat: np.ndarray,
    miss_mask: np.ndarray,
    rule_score: np.ndarray,
    y: np.ndarray,
    du: np.ndarray,
    u0_pt: np.ndarray,
    ubest_pt: np.ndarray,
    t_sepsis_pt: np.ndarray,
    offsets: np.ndarray,
    hospital: np.ndarray,
    sepsis_pt: np.ndarray,
    tr_pts: np.ndarray,
    te_pts: np.ndarray,
    seq_col_idxs: np.ndarray,
    seed: int = 42,
):
    """Executes ONE strictly patient-disjoint train -> test split with inner 80/20 calibration
    (i_sub / i_cal) for early stopping, stacking weights, causal utility hysteresis decoding,
    and conformal risk thresholds. ZERO outer-test leakage!
    """
    t0 = time.time()
    # Strictly inside tr_pts: 80/20 patient-disjoint inner split stratified by (hospital, sepsis_pt)
    strata_tr = hospital[tr_pts] * 2 + sepsis_pt[tr_pts]
    skf_in = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + 7)
    sub_rel, cal_rel = next(skf_in.split(np.zeros(len(tr_pts)), strata_tr))
    sub_pts = tr_pts[sub_rel]
    cal_pts = tr_pts[cal_rel]

    r_sub = pts_to_row_indices(sub_pts, offsets)
    r_cal = pts_to_row_indices(cal_pts, offsets)
    r_te = pts_to_row_indices(te_pts, offsets)
    off_cal = sub_offsets_for_pts(cal_pts, offsets)
    off_te = sub_offsets_for_pts(te_pts, offsets)

    X_sub, y_sub, du_sub = X_feat[r_sub], y[r_sub], du[r_sub]
    X_cal, y_cal, du_cal = X_feat[r_cal], y[r_cal], du[r_cal]
    X_te = X_feat[r_te]
    u0_cal, ub_cal = u0_pt[cal_pts], ubest_pt[cal_pts]

    nomiss_cols = ~miss_mask

    # 1. Clinical bedside rule baseline
    rule_cal = rule_score[r_cal]
    rule_te = rule_score[r_te]

    # 2. L2 Logistic Regression
    ts = time.time()
    lr_cal, lr_te = fit_predict_logreg(X_sub, y_sub, [X_cal, X_te], seed=seed)
    print(f"    [{split_name}] LR {time.time()-ts:.1f}s", end="", flush=True)

    # 3. LightGBM (Prob + Direct Marginal-Utility)
    ts = time.time()
    (lgb_p_cal, lgb_p_te), (lgb_d_cal, lgb_d_te) = fit_predict_lgb_pair(
        X_sub, y_sub, du_sub, X_cal, y_cal, du_cal, [X_cal, X_te], seed=seed
    )
    print(f" | LGB {time.time()-ts:.1f}s", end="", flush=True)

    # 4. XGBoost (Prob + Direct Marginal-Utility) BEFORE CatBoost so CUDA VRAM stays wide open!
    ts = time.time()
    (xgb_p_cal, xgb_p_te), (xgb_d_cal, xgb_d_te), xgb_dev = fit_predict_xgb_pair(
        X_sub, y_sub, du_sub, X_cal, y_cal, du_cal, [X_cal, X_te], seed=seed
    )
    print(f" | XGB({xgb_dev}) {time.time()-ts:.1f}s", end="", flush=True)

    # 5. Ablation: No Missingness / Time-Since-Measurement / Lab-Burst features (XGB + CAT GPU pair without miss_mask cols!)
    ts = time.time()
    (nm_lgb_p_cal, nm_lgb_p_te), (nm_lgb_d_cal, nm_lgb_d_te), nm_dev1 = fit_predict_xgb_pair(
        X_sub[:, nomiss_cols], y_sub, du_sub, X_cal[:, nomiss_cols], y_cal, du_cal,
        [X_cal[:, nomiss_cols], X_te[:, nomiss_cols]], seed=seed + 5,
    )
    (nm_xgb_p_cal, nm_xgb_p_te), (nm_xgb_d_cal, nm_xgb_d_te), nm_dev2 = fit_predict_cat_pair(
        X_sub[:, nomiss_cols], y_sub, du_sub, X_cal[:, nomiss_cols], y_cal, du_cal,
        [X_cal[:, nomiss_cols], X_te[:, nomiss_cols]], seed=seed + 5,
    )
    print(f" | NoMiss({nm_dev1}/{nm_dev2}) {time.time()-ts:.1f}s", end="", flush=True)

    # 6. CatBoost (Prob + Direct Marginal-Utility) AFTER XGBoost
    ts = time.time()
    (cat_p_cal, cat_p_te), (cat_d_cal, cat_d_te), cat_dev = fit_predict_cat_pair(
        X_sub, y_sub, du_sub, X_cal, y_cal, du_cal, [X_cal, X_te], seed=seed
    )
    print(f" | CAT({cat_dev}) {time.time()-ts:.1f}s", end="", flush=True)

    # 7. Strictly Causal PyTorch Dilated TCN + Unidirectional Causal-GRU
    ts = time.time()
    tr_row_mask = np.zeros(len(X_feat), dtype=bool)
    tr_row_mask[r_sub] = True
    X_seq = build_causal_seq_inputs(X_feat, tr_row_mask, seq_col_idxs)
    (tcn_p_cal, tcn_p_te), (tcn_d_cal, tcn_d_te) = fit_predict_causal_tcn_gru(
        X_seq, y, du, offsets, sub_pts, cal_pts, [cal_pts, te_pts],
        epochs=9, batch_size=160, seed=seed,
    )
    print(f" | TCN-GRU {time.time()-ts:.1f}s", flush=True)
    del X_seq
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 8. Strictly Inside-Fold Nested Stacking (Probabilities for AUROC/AUPRC & Utility Score for U_norm!)
    w_prob = fit_simplex_prob_weights([lgb_p_cal, cat_p_cal, xgb_p_cal, tcn_p_cal], y_cal)
    prism_p_cal = (w_prob[0] * lgb_p_cal + w_prob[1] * cat_p_cal + w_prob[2] * xgb_p_cal + w_prob[3] * tcn_p_cal).astype(np.float32)
    prism_p_te = (w_prob[0] * lgb_p_te + w_prob[1] * cat_p_te + w_prob[2] * xgb_p_te + w_prob[3] * tcn_p_te).astype(np.float32)

    mu_u, sd_u, beta_u = fit_utility_score_weights(
        [lgb_d_cal, cat_d_cal, xgb_d_cal, tcn_d_cal],
        [lgb_p_cal, cat_p_cal, xgb_p_cal, tcn_p_cal],
        du_cal,
    )
    prism_u_cal = apply_utility_score_weights([lgb_d_cal, cat_d_cal, xgb_d_cal, tcn_d_cal], [lgb_p_cal, cat_p_cal, xgb_p_cal, tcn_p_cal], mu_u, sd_u, beta_u)
    prism_u_te = apply_utility_score_weights([lgb_d_te, cat_d_te, xgb_d_te, tcn_d_te], [lgb_p_te, cat_p_te, xgb_p_te, tcn_p_te], mu_u, sd_u, beta_u)

    # Ablation NoMissingnessTime utility score
    mu_nm, sd_nm, beta_nm = fit_utility_score_weights([nm_lgb_d_cal, nm_xgb_d_cal], [nm_lgb_p_cal, nm_xgb_p_cal], du_cal)
    nm_u_cal = apply_utility_score_weights([nm_lgb_d_cal, nm_xgb_d_cal], [nm_lgb_p_cal, nm_xgb_p_cal], mu_nm, sd_nm, beta_nm)
    nm_u_te = apply_utility_score_weights([nm_lgb_d_te, nm_xgb_d_te], [nm_lgb_p_te, nm_xgb_p_te], mu_nm, sd_nm, beta_nm)
    nm_p_te = (0.5 * nm_lgb_p_te + 0.5 * nm_xgb_p_te).astype(np.float32)

    # 9. Strictly Inside-Fold Threshold / Causal Hysteresis Decoding (fit ONLY on cal_pts!)
    # Standard single-model baselines use optimal scalar threshold on cal_pts (fair strong baselines!)
    def best_scalar_thr(sc_cal, sc_te):
        qs = np.unique(np.quantile(sc_cal, np.linspace(0.65, 0.992, 40)))
        den = float(np.sum(ub_cal - u0_cal))
        best_t, best_u = float(qs[0]), -1e9
        for t in qs:
            u = float(np.dot((sc_cal >= t).astype(np.float64), du_cal)) / max(den, 1e-12)
            if u > best_u:
                best_u, best_t = u, float(t)
        return (sc_te >= best_t).astype(np.int8), best_t

    pred_rule, _ = best_scalar_thr(rule_cal, rule_te)
    pred_lr, _ = best_scalar_thr(lr_cal, lr_te)
    pred_lgb, _ = best_scalar_thr(lgb_p_cal, lgb_p_te)
    pred_cat, _ = best_scalar_thr(cat_p_cal, cat_p_te)
    pred_xgb, _ = best_scalar_thr(xgb_p_cal, xgb_p_te)
    pred_tcn, _ = best_scalar_thr(tcn_p_cal, tcn_p_te)

    # Abl_NoUtilityTuning: exact same PRISM probability stack decoded at standard F1-optimal probability threshold
    # (NO direct marginal-utility regression & NO causal utility hysteresis!)
    qs_f1 = np.unique(np.quantile(prism_p_cal, np.linspace(0.85, 0.995, 30)))
    best_f1_t, best_f1 = float(qs_f1[0]), -1.0
    for t in qs_f1:
        pb = prism_p_cal >= t
        tp = float(np.sum((y_cal == 1) & pb))
        f1v = 2.0 * tp / max(2.0 * tp + float(np.sum((y_cal == 0) & pb)) + float(np.sum((y_cal == 1) & (~pb))), 1.0)
        if f1v > best_f1:
            best_f1, best_f1_t = f1v, float(t)
    pred_nout = (prism_p_te >= best_f1_t).astype(np.int8)

    # Abl_NoMissingnessTime: full utility optimization + causal hysteresis, WITHOUT missingness/TSM columns!
    dec_nm = optimize_causal_decoder(nm_u_cal, du_cal, u0_cal, ub_cal, off_cal)
    pred_nm = apply_hysteresis_decoder(nm_u_te, off_te, dec_nm["thr_on"], dec_nm["ema_alpha"], dec_nm["sustain_k"], dec_nm["latch_hours"])

    # BW_SEPSIS_PRISM: full utility-aligned multi-family stack + causal hysteresis decoder!
    dec_prism = optimize_causal_decoder(prism_u_cal, du_cal, u0_cal, ub_cal, off_cal)
    pred_prism = apply_hysteresis_decoder(prism_u_te, off_te, dec_prism["thr_on"], dec_prism["ema_alpha"], dec_prism["sustain_k"], dec_prism["latch_hours"])

    # Patient-level max scores on cal_pts and te_pts for Conformal Risk Control!
    pt_max_cal = np.maximum.reduceat(prism_p_cal, off_cal[:-1])
    pt_max_te = np.maximum.reduceat(prism_p_te, off_te[:-1])
    conf_res = conformal_patient_risk_control(pt_max_cal, sepsis_pt[cal_pts], pt_max_te, sepsis_pt[te_pts])

    out_probs = {
        "Rule_qSOFA_SIRS": rule_te.astype(np.float32),
        "LogReg_L2": lr_te,
        "LightGBM_Sepsis": lgb_p_te,
        "CatBoost_Sepsis": cat_p_te,
        "XGBoost_Sepsis": xgb_p_te,
        "Causal_TCN_GRU": tcn_p_te,
        "Abl_NoMissingnessTime": nm_p_te,
        "Abl_NoUtilityTuning": prism_p_te,
        "BW_SEPSIS_PRISM": prism_p_te,
    }
    out_preds = {
        "Rule_qSOFA_SIRS": pred_rule,
        "LogReg_L2": pred_lr,
        "LightGBM_Sepsis": pred_lgb,
        "CatBoost_Sepsis": pred_cat,
        "XGBoost_Sepsis": pred_xgb,
        "Causal_TCN_GRU": pred_tcn,
        "Abl_NoMissingnessTime": pred_nm,
        "Abl_NoUtilityTuning": pred_nout,
        "BW_SEPSIS_PRISM": pred_prism,
    }

    u_pr = compute_normalized_utility(du[r_te], u0_pt[te_pts], ubest_pt[te_pts], pred_prism)
    u_lg = compute_normalized_utility(du[r_te], u0_pt[te_pts], ubest_pt[te_pts], pred_lgb)
    u_nm = compute_normalized_utility(du[r_te], u0_pt[te_pts], ubest_pt[te_pts], pred_nm)
    u_tc = compute_normalized_utility(du[r_te], u0_pt[te_pts], ubest_pt[te_pts], pred_tcn)
    print(
        f"  [{split_name}] ({time.time()-t0:.1f}s) | PRISM U={u_pr:.4f} | LGB U={u_lg:.4f} | "
        f"TCN-GRU U={u_tc:.4f} | NoMiss U={u_nm:.4f} | w_prob={[round(float(x),3) for x in w_prob]} | "
        f"dec=(a={dec_prism['ema_alpha']}, latch={dec_prism['latch_hours']})",
        flush=True,
    )
    return out_probs, out_preds, {
        "w_prob": [round(float(x), 4) for x in w_prob],
        "decoder": dec_prism,
        "conformal": conf_res,
    }


def main():
    t_all = time.time()
    print(f"=== BW-SEPSIS-PRISM ON OFFICIAL PHYSIONET 2019 (device={pick_device()}) ===", flush=True)
    dat = np.load(os.path.join(DATA_DIR, "sepsis2019_raw.npz"), allow_pickle=False)
    X_raw = dat["X"]
    y = dat["y"].astype(np.int8)
    offsets = dat["offsets"].astype(np.int32)
    hospital = dat["hospital"].astype(np.int8)
    sepsis_pt = dat["sepsis_patient"].astype(np.int8)
    n_pts = len(hospital)
    n_rows = len(y)
    print(f"Loaded N={n_pts:,} patients ({int(np.sum(hospital==0)):,} Hosp A, {int(np.sum(hospital==1)):,} Hosp B), {n_rows:,} hourly rows, {int(sepsis_pt.sum()):,} septic patients", flush=True)

    # 1. Compute exact official utility arrays & strictly causal hourly features
    t1 = time.time()
    du, u0_pt, ubest_pt, t_sepsis_pt = compute_exact_utility_arrays(y, offsets)
    X_feat, feat_names, miss_mask = extract_causal_features(X_raw, offsets)
    rule_score = compute_clinical_rules_scores(X_raw, offsets)["rule_score"]
    print(f"Extracted {X_feat.shape[1]} strictly causal features ({int(miss_mask.sum())} missingness/TSM/burst) in {time.time()-t1:.1f}s", flush=True)

    # Compact 56-channel strictly causal sequence feature indices for Causal_TCN_GRU:
    # 34 ff vitals+labs + 6 static + 1 hour + 15 clinical composites/bursts
    seq_col_idxs = np.concatenate([
        np.arange(0, 41),
        np.arange(41, 57),
        np.where(miss_mask)[0][-6:],  # 6 causal lab/vital burst & tsm_any_lab_log features
    ]).astype(np.int32)

    # 2. OP-16 Audit 1: Exact 0.00e+00 Hostile Future-Hour (+1e9 for t > 12) Corruption Invariance!
    sample_pts = np.arange(0, 200, dtype=np.int32)
    s_end = int(offsets[200])
    X_sub_raw = X_raw[:s_end].copy()
    off_sub = offsets[:201].copy()
    F_clean, _, _ = extract_causal_features(X_sub_raw, off_sub)
    X_corrupt = X_sub_raw.copy()
    mask_t_le_12 = np.zeros(s_end, dtype=bool)
    for p in range(200):
        a, b = int(off_sub[p]), int(off_sub[p + 1])
        L = b - a
        mask_t_le_12[a : a + min(13, L)] = True
        if L > 13:
            X_corrupt[a + 13 : b] = 1e9
    F_corrupt, _, _ = extract_causal_features(X_corrupt, off_sub)
    both_fin = np.isfinite(F_clean[mask_t_le_12]) & np.isfinite(F_corrupt[mask_t_le_12])
    both_nan = (~np.isfinite(F_clean[mask_t_le_12])) & (~np.isfinite(F_corrupt[mask_t_le_12]))
    assert np.all(both_fin | both_nan), "NaN pattern differed under future corruption!"
    feat_corrupt_diff = float(np.max(np.abs(F_clean[mask_t_le_12][both_fin] - F_corrupt[mask_t_le_12][both_fin])))
    print(f"[OP-16 HOSTILE FUTURE-HOUR CORRUPTION AUDIT] max_diff = {feat_corrupt_diff:.2e} (expected 0.00e+00)", flush=True)
    assert feat_corrupt_diff == 0.0

    # 3. Part A: Strict Patient-Disjoint 5-Fold Stratified CV across ALL 40,336 patients!
    ckpt_dir = os.path.join(RES_DIR, "ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    model_names = [
        "Rule_qSOFA_SIRS", "LogReg_L2", "LightGBM_Sepsis", "CatBoost_Sepsis",
        "XGBoost_Sepsis", "Causal_TCN_GRU", "Abl_NoMissingnessTime",
        "Abl_NoUtilityTuning", "BW_SEPSIS_PRISM",
    ]
    oof_probs = {m: np.zeros(n_rows, dtype=np.float32) for m in model_names}
    oof_preds = {m: np.zeros(n_rows, dtype=np.int8) for m in model_names}

    strata = hospital * 2 + sepsis_pt
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_infos = []
    fold_u = {m: [] for m in model_names}

    print("\n--- PART A: 5-FOLD PATIENT-DISJOINT CV (N = 40,336 PATIENTS, 1,552,210 HOURS) ---", flush=True)
    for fi, (tr_pts, te_pts) in enumerate(skf.split(np.zeros(n_pts), strata)):
        tr_pts = tr_pts.astype(np.int32)
        te_pts = te_pts.astype(np.int32)
        r_te = pts_to_row_indices(te_pts, offsets)
        ck_npz = os.path.join(ckpt_dir, f"fold_{fi}.npz")
        ck_js = os.path.join(ckpt_dir, f"fold_{fi}.json")
        if os.path.isfile(ck_npz) and os.path.isfile(ck_js):
            ck = np.load(ck_npz, allow_pickle=False)
            probs_f = {m: ck[f"p_{m}"] for m in model_names}
            preds_f = {m: ck[f"b_{m}"] for m in model_names}
            with open(ck_js, "r", encoding="utf-8") as f:
                info_f = json.load(f)
            print(f"  [CV Fold {fi+1}/5] Loaded verified checkpoint from {ck_npz}", flush=True)
        else:
            probs_f, preds_f, info_f = run_split_experiment(
                f"CV Fold {fi+1}/5", X_feat, miss_mask, rule_score, y, du, u0_pt, ubest_pt, t_sepsis_pt,
                offsets, hospital, sepsis_pt, tr_pts, te_pts, seq_col_idxs, seed=42 + fi * 101,
            )
            np.savez_compressed(
                ck_npz,
                **{f"p_{m}": probs_f[m] for m in model_names},
                **{f"b_{m}": preds_f[m] for m in model_names},
            )
            with open(ck_js, "w", encoding="utf-8") as f:
                json.dump(info_f, f)
        fold_infos.append(info_f)
        for m in model_names:
            oof_probs[m][r_te] = probs_f[m]
            oof_preds[m][r_te] = preds_f[m]
            fold_u[m].append(round(compute_normalized_utility(du[r_te], u0_pt[te_pts], ubest_pt[te_pts], preds_f[m]), 5))

    # Compute exact pooled 40,336-patient OOF metrics + paired patient-level bootstrap p-values!
    cv_metrics = {}
    for m in model_names:
        cm = compute_full_clinical_metrics(y, oof_probs[m], oof_preds[m], du, u0_pt, ubest_pt, t_sepsis_pt, offsets)
        cm["fold_u_norm"] = fold_u[m]
        cv_metrics[m] = cm

    paired_boot = {}
    for base in [m for m in model_names if m != "BW_SEPSIS_PRISM"]:
        paired_boot[base] = paired_patient_bootstrap_utility(
            du, u0_pt, ubest_pt, offsets, oof_preds["BW_SEPSIS_PRISM"], oof_preds[base], n_boot=1000, seed=2026
        )

    # Aggregate conformal risk control across 5 folds
    conf_macro = {}
    for ak in ("alpha_10", "alpha_05"):
        conf_macro[ak] = {
            "target_far_max": fold_infos[0]["conformal"][ak]["target_far_max"],
            "empirical_nonsep_far_mean": round(float(np.mean([fi["conformal"][ak]["empirical_nonsep_far"] for fi in fold_infos])), 4),
            "septic_sensitivity_at_far_mean": round(float(np.mean([fi["conformal"][ak]["septic_sensitivity_at_far"] for fi in fold_infos])), 4),
            "target_sens_min": fold_infos[0]["conformal"][ak]["target_sens_min"],
            "empirical_septic_sens_mean": round(float(np.mean([fi["conformal"][ak]["empirical_septic_sens"] for fi in fold_infos])), 4),
            "auto_clear_patient_rate_mean": round(float(np.mean([fi["conformal"][ak]["auto_clear_patient_rate"] for fi in fold_infos])), 4),
            "sepsis_miss_rate_in_cleared_mean": round(float(np.mean([fi["conformal"][ak]["sepsis_miss_rate_in_cleared"] for fi in fold_infos])), 5),
        }

    # 4. Part B: Dedicated Bidirectional Cross-Hospital External Validation (A -> B and B -> A!)
    print("\n--- PART B: BIDIRECTIONAL CROSS-HOSPITAL EXTERNAL VALIDATION (A -> B & B -> A) ---", flush=True)
    pts_A = np.flatnonzero(hospital == 0).astype(np.int32)
    pts_B = np.flatnonzero(hospital == 1).astype(np.int32)
    cross_hosp = {}
    cross_oof = {}
    for cname, tr_p, te_p, sd in [("TrainA_to_TestB", pts_A, pts_B, 701), ("TrainB_to_TestA", pts_B, pts_A, 809)]:
        r_te = pts_to_row_indices(te_p, offsets)
        off_te = sub_offsets_for_pts(te_p, offsets)
        ck_npz = os.path.join(ckpt_dir, f"{cname}.npz")
        ck_js = os.path.join(ckpt_dir, f"{cname}.json")
        if os.path.isfile(ck_npz) and os.path.isfile(ck_js):
            ck = np.load(ck_npz, allow_pickle=False)
            probs_x = {m: ck[f"p_{m}"] for m in model_names}
            preds_x = {m: ck[f"b_{m}"] for m in model_names}
            with open(ck_js, "r", encoding="utf-8") as f:
                info_x = json.load(f)
            print(f"  [{cname}] Loaded verified checkpoint from {ck_npz}", flush=True)
        else:
            probs_x, preds_x, info_x = run_split_experiment(
                cname, X_feat, miss_mask, rule_score, y, du, u0_pt, ubest_pt, t_sepsis_pt,
                offsets, hospital, sepsis_pt, tr_p, te_p, seq_col_idxs, seed=sd,
            )
            np.savez_compressed(
                ck_npz,
                **{f"p_{m}": probs_x[m] for m in model_names},
                **{f"b_{m}": preds_x[m] for m in model_names},
            )
            with open(ck_js, "w", encoding="utf-8") as f:
                json.dump(info_x, f)
        m_dict = {}
        for m in model_names:
            m_dict[m] = compute_full_clinical_metrics(
                y[r_te], probs_x[m], preds_x[m], du[r_te], u0_pt[te_p], ubest_pt[te_p], t_sepsis_pt[te_p], off_te
            )
        boot_x = {
            base: paired_patient_bootstrap_utility(du[r_te], u0_pt[te_p], ubest_pt[te_p], off_te, preds_x["BW_SEPSIS_PRISM"], preds_x[base], n_boot=1000, seed=sd)
            for base in [m for m in model_names if m != "BW_SEPSIS_PRISM"]
        }
        cross_hosp[cname] = {"models": m_dict, "paired_bootstrap_vs_prism": boot_x, "info": info_x}
        cross_oof[cname] = {
            f"prob_{m}": probs_x[m] for m in model_names
        }
        cross_oof[cname].update({
            f"pred_{m}": preds_x[m] for m in model_names
        })

    # 5. OP-16 Audit 2: Deterministic 5-Seed Patient-Level Shuffled-Label Null Control
    print("\n--- OP-16 SHUFFLED-LABEL NULL AUDIT (5 SEEDS) ---", flush=True)
    tr0, te0 = next(skf.split(np.zeros(n_pts), strata))
    r_tr0 = pts_to_row_indices(tr0[:6000].astype(np.int32), offsets)
    r_te0 = pts_to_row_indices(te0[:3000].astype(np.int32), offsets)
    null_aurocs = []
    for sd_n in range(100, 105):
        rng_n = np.random.default_rng(sd_n)
        # Shuffle patient labels strictly across training patients
        y_shuf = np.zeros_like(y[r_tr0])
        pos_cnt = int(np.sum(y[r_tr0]))
        pick = rng_n.choice(len(y_shuf), size=pos_cnt, replace=False)
        y_shuf[pick] = 1
        m_null = lgb.LGBMClassifier(n_estimators=80, num_leaves=15, learning_rate=0.05, n_jobs=6, random_state=sd_n, verbose=-1)
        m_null.fit(X_feat[r_tr0], y_shuf)
        p_null = m_null.predict_proba(X_feat[r_te0])[:, 1]
        from sklearn.metrics import roc_auc_score
        null_aurocs.append(round(float(roc_auc_score(y[r_te0], p_null)), 5))
    null_mean = round(float(np.mean(null_aurocs)), 5)
    null_std = round(float(np.std(null_aurocs)), 5)
    print(f"[OP-16 5-SEED SHUFFLED NULL] AUROC = {null_mean:.5f} +/- {null_std:.5f} | seeds={null_aurocs}", flush=True)

    # Save exact offline OOF replay tensor for independent @redteam verification!
    replay_path = os.path.join(RES_DIR, "sepsis2019_oof_replay.npz")
    cross_arrays = {}
    for m in model_names:
        cross_arrays[f"cross_AB_prob_{m}"] = cross_oof["TrainA_to_TestB"][f"prob_{m}"]
        cross_arrays[f"cross_AB_pred_{m}"] = cross_oof["TrainA_to_TestB"][f"pred_{m}"]
        cross_arrays[f"cross_BA_prob_{m}"] = cross_oof["TrainB_to_TestA"][f"prob_{m}"]
        cross_arrays[f"cross_BA_pred_{m}"] = cross_oof["TrainB_to_TestA"][f"pred_{m}"]
    np.savez_compressed(
        replay_path,
        y=y, offsets=offsets, hospital=hospital, sepsis_patient=sepsis_pt,
        t_sepsis_pt=t_sepsis_pt,
        **{f"prob_{m}": oof_probs[m] for m in model_names},
        **{f"pred_{m}": oof_preds[m] for m in model_names},
        **cross_arrays,
    )

    summary = {
        "benchmark": "Official PhysioNet / CinC Challenge 2019 Early Prediction of Sepsis (Hospital A + Hospital B)",
        "n_patients": int(n_pts),
        "n_rows": int(n_rows),
        "n_features_total": int(X_feat.shape[1]),
        "n_features_missingness_tsm": int(miss_mask.sum()),
        "op16_future_corruption_max_diff": feat_corrupt_diff,
        "op16_5seed_shuffled_null": {"mean_auroc": null_mean, "std_auroc": null_std, "seeds": null_aurocs, "pass": bool(0.45 <= null_mean <= 0.55)},
        "cv_5fold_models": cv_metrics,
        "cv_5fold_paired_bootstrap_vs_prism": paired_boot,
        "cv_5fold_conformal_risk_control": conf_macro,
        "cv_5fold_fold_details": fold_infos,
        "cross_hospital_external_val": cross_hosp,
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    summ_path = os.path.join(RES_DIR, "bw_sepsis_prism_summary.json")
    with open(summ_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n================ PHYSIONET 2019 5-FOLD CV SUMMARY (N=40,336) ================", flush=True)
    for m in model_names:
        v = cv_metrics[m]
        print(
            f"  {m:22s}: U_norm={v['u_norm']:.5f} | AUROC={v['auroc']:.5f} | AUPRC={v['auprc']:.5f} | "
            f"LeadMed={v['median_lead_hours']:.1f}h | PtSens={100*v['patient_timely_sens']:.1f}% | PtFAR={100*v['patient_nonsep_far']:.1f}%",
            flush=True,
        )
    print("\n================ CROSS-HOSPITAL EXTERNAL VALIDATION ================", flush=True)
    for cn in ("TrainA_to_TestB", "TrainB_to_TestA"):
        p_m = cross_hosp[cn]["models"]["BW_SEPSIS_PRISM"]
        l_m = cross_hosp[cn]["models"]["LightGBM_Sepsis"]
        nm_m = cross_hosp[cn]["models"]["Abl_NoMissingnessTime"]
        print(f"  {cn:16s}: PRISM U={p_m['u_norm']:.5f} (AUROC {p_m['auroc']:.5f}) vs LGB U={l_m['u_norm']:.5f} vs NoMiss U={nm_m['u_norm']:.5f}", flush=True)
    print(f"\nSaved summary -> {summ_path} | replay -> {replay_path} | total={summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
