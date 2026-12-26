"""
Strictly Causal Per-Patient Hourly ICU Feature Engine for Official PhysioNet / CinC Challenge 2019
(N = 40,336 patients, 1,552,210 hourly rows).

Strict Causality Guarantee:
  Every feature at hour t of patient p is computed EXCLUSIVELY from rows [offsets[p] .. offsets[p] + t].
  Zero future-hour lookahead (0.00e+00 drift under hostile +1e9 corruption of t > t0) and
  zero cross-patient leakage!
"""

import numpy as np

RAW_COLS = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2",
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
    "Fibrinogen", "Platelets", "Age", "Gender", "Unit1", "Unit2",
    "HospAdmTime", "ICULOS",
]
COL_IDX = {c: i for i, c in enumerate(RAW_COLS)}

KEY_VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
KEY_LABS_TSM = [
    "Temp", "Lactate", "WBC", "Creatinine", "Bilirubin_total", "Platelets",
    "BUN", "Glucose", "pH", "FiO2", "Hgb", "Potassium",
]
ALL_LAB_IDXS = list(range(8, 34))


def _causal_ffill_and_tsm(X_raw: np.ndarray, offsets: np.ndarray, col_indices):
    """Exact strictly causal per-patient forward-fill, time-since-measurement (hours),
    and cumulative measurement count across all patients in O(N * C).
    """
    n_rows = len(X_raw)
    n_c = len(col_indices)
    ff = np.full((n_rows, n_c), np.nan, dtype=np.float32)
    tsm = np.full((n_rows, n_c), 999.0, dtype=np.float32)
    cnt = np.zeros((n_rows, n_c), dtype=np.float32)

    # Vectorized segmented forward-fill using row index tricks (zero patient crossover!)
    sub = X_raw[:, col_indices]
    valid = np.isfinite(sub)
    # Build patient_id array (n_rows,)
    n_pts = len(offsets) - 1
    pt_lens = np.diff(offsets)
    pt_id = np.repeat(np.arange(n_pts, dtype=np.int32), pt_lens)
    row_idx = np.arange(n_rows, dtype=np.int32)
    # Start offset for every row's patient
    pt_start = offsets[pt_id]

    for j in range(n_c):
        vj = valid[:, j]
        # Last valid global row index at or before i
        idx_cand = np.where(vj, row_idx, -1)
        last_idx = np.maximum.accumulate(idx_cand)
        # Valid only if last_idx >= pt_start (strictly within same patient!)
        in_pt = last_idx >= pt_start
        safe_idx = np.where(in_pt, last_idx, 0)
        ff[:, j] = np.where(in_pt, sub[safe_idx, j], np.nan)
        tsm[:, j] = np.where(in_pt, (row_idx - last_idx).astype(np.float32), 999.0)
        # Strictly causal per-patient cumulative count via global cumsum minus patient-start baseline!
        cs = np.cumsum(vj, dtype=np.int32)
        base = np.where(pt_start > 0, cs[np.maximum(pt_start - 1, 0)], 0)
        cnt[:, j] = (cs - base).astype(np.float32)

    return ff, tsm, cnt


def _causal_lag(arr: np.ndarray, offsets: np.ndarray, lag: int):
    """Exact strictly causal per-patient lag (NaN when t < lag inside patient)."""
    n_rows = len(arr)
    n_pts = len(offsets) - 1
    pt_id = np.repeat(np.arange(n_pts, dtype=np.int32), np.diff(offsets))
    row_idx = np.arange(n_rows, dtype=np.int32)
    pt_start = offsets[pt_id]
    src = row_idx - lag
    ok = src >= pt_start
    if arr.ndim == 1:
        return np.where(ok, arr[np.maximum(src, 0)], np.nan).astype(np.float32)
    return np.where(ok[:, None], arr[np.maximum(src, 0)], np.nan).astype(np.float32)


def _causal_rolling_stats(arr: np.ndarray, offsets: np.ndarray, win: int):
    """Exact strictly causal per-patient rolling mean and std over [max(0, t-win+1)..t].
    Uses direct per-lag accumulation (zero global prefix-sum across patients) so extreme values
    in any patient or future hour produce bit-exact 0.00e+00 cross-patient/future drift!
    """
    n_rows, n_c = arr.shape
    n_pts = len(offsets) - 1
    pt_id = np.repeat(np.arange(n_pts, dtype=np.int32), np.diff(offsets))
    row_idx = np.arange(n_rows, dtype=np.int32)
    pt_start = offsets[pt_id]

    arr64 = arr.astype(np.float64)
    c_w = np.zeros((n_rows, n_c), dtype=np.float64)
    s1_w = np.zeros((n_rows, n_c), dtype=np.float64)
    for lag in range(win):
        src = row_idx - lag
        in_pt = src >= pt_start
        vals = arr64[np.maximum(src, 0)]
        ok = in_pt[:, None] & np.isfinite(vals)
        c_w += ok
        s1_w += np.where(ok, vals, 0.0)
    mean_w = np.where(c_w > 0, s1_w / np.maximum(c_w, 1.0), np.nan)

    ss_w = np.zeros((n_rows, n_c), dtype=np.float64)
    m_safe = np.where(np.isfinite(mean_w), mean_w, 0.0)
    for lag in range(win):
        src = row_idx - lag
        in_pt = src >= pt_start
        vals = arr64[np.maximum(src, 0)]
        ok = in_pt[:, None] & np.isfinite(vals)
        diff = np.where(ok, vals - m_safe, 0.0)
        ss_w += diff * diff
    std_w = np.where(c_w > 1, np.sqrt(ss_w / np.maximum(c_w, 1.0)), np.nan)
    return mean_w.astype(np.float32), std_w.astype(np.float32)


def _causal_expanding_mean(arr: np.ndarray, offsets: np.ndarray):
    """Exact strictly causal per-patient expanding mean over [0..t] (patient baseline!).
    Computed strictly per patient slice so zero cross-patient float cancellation can occur!
    """
    n_rows, n_c = arr.shape
    n_pts = len(offsets) - 1
    out = np.full((n_rows, n_c), np.nan, dtype=np.float32)
    arr64 = arr.astype(np.float64)
    fin = np.isfinite(arr64)
    val0 = np.where(fin, arr64, 0.0)
    for p in range(n_pts):
        s0, s1 = int(offsets[p]), int(offsets[p + 1])
        c_e = np.cumsum(fin[s0:s1], axis=0, dtype=np.float64)
        s_e = np.cumsum(val0[s0:s1], axis=0, dtype=np.float64)
        out[s0:s1] = np.where(c_e > 0, s_e / np.maximum(c_e, 1.0), np.nan).astype(np.float32)
    return out


def compute_clinical_rules_scores(X_raw: np.ndarray, offsets: np.ndarray):
    """Canonical ICU bedside rule baselines (strictly causal):
      - qSOFA proxy (0..3)
      - SIRS score (0..4)
      - Combined qSOFA + SIRS + Lactate clinical rule score (continuous severity score in [0, 1])
    """
    ff_all, _, _ = _causal_ffill_and_tsm(X_raw, offsets, list(range(34)))
    hr = ff_all[:, COL_IDX["HR"]]
    temp = ff_all[:, COL_IDX["Temp"]]
    sbp = ff_all[:, COL_IDX["SBP"]]
    mp = ff_all[:, COL_IDX["MAP"]]
    resp = ff_all[:, COL_IDX["Resp"]]
    paco2 = ff_all[:, COL_IDX["PaCO2"]]
    wbc = ff_all[:, COL_IDX["WBC"]]
    lac = ff_all[:, COL_IDX["Lactate"]]
    creat = ff_all[:, COL_IDX["Creatinine"]]
    bili = ff_all[:, COL_IDX["Bilirubin_total"]]
    plt_c = ff_all[:, COL_IDX["Platelets"]]
    o2 = ff_all[:, COL_IDX["O2Sat"]]
    fio2 = ff_all[:, COL_IDX["FiO2"]]

    sirs = (
        ((temp > 38.0) | (temp < 36.0)).astype(np.float32)
        + (hr > 90.0).astype(np.float32)
        + ((resp > 20.0) | (paco2 < 32.0)).astype(np.float32)
        + ((wbc > 12.0) | (wbc < 4.0)).astype(np.float32)
    )
    qsofa = (
        (resp >= 22.0).astype(np.float32)
        + (sbp <= 100.0).astype(np.float32)
        + (mp < 70.0).astype(np.float32)
    )
    # Causal SOFA organ dysfunction score proxy (0..16)
    sofa_cardio = np.where(mp < 70.0, 1.0, 0.0).astype(np.float32)
    sofa_renal = (creat >= 1.2).astype(np.float32) + (creat >= 2.0).astype(np.float32) + (creat >= 3.5).astype(np.float32)
    sofa_liver = (bili >= 1.2).astype(np.float32) + (bili >= 2.0).astype(np.float32) + (bili >= 6.0).astype(np.float32)
    sofa_coag = (plt_c < 150.0).astype(np.float32) + (plt_c < 100.0).astype(np.float32) + (plt_c < 50.0).astype(np.float32)
    sf_ratio = np.where(np.isfinite(o2) & np.isfinite(fio2) & (fio2 > 0.1), o2 / np.clip(fio2, 0.21, 1.0), np.nan)
    sofa_resp = (sf_ratio < 315.0).astype(np.float32) + (sf_ratio < 235.0).astype(np.float32)
    sofa_tot = sofa_cardio + sofa_renal + sofa_liver + sofa_coag + sofa_resp

    # Continuous rule severity score normalized to [0, 1]
    lac_flag = np.where(np.isfinite(lac), np.clip((lac - 1.5) / 3.0, 0.0, 1.5), 0.0).astype(np.float32)
    rule_score = np.clip((0.35 * sirs / 4.0 + 0.35 * qsofa / 3.0 + 0.20 * sofa_tot / 10.0 + 0.10 * lac_flag), 0.0, 1.0)
    return {
        "sirs": sirs,
        "qsofa": qsofa,
        "sofa_tot": sofa_tot,
        "sofa_renal": sofa_renal,
        "sofa_liver": sofa_liver,
        "sofa_coag": sofa_coag,
        "sofa_resp": sofa_resp,
        "rule_score": rule_score,
    }


def extract_causal_features(X_raw: np.ndarray, offsets: np.ndarray):
    """Extracts the complete strictly causal hourly ICU feature matrix (float32) and
    returns (X_feat, feat_names, missingness_col_mask) so Abl_NoMissingnessTime can
    cleanly drop all missingness/TSM/ordering-burst columns on identical folds!
    """
    n_rows = len(X_raw)
    n_pts = len(offsets) - 1
    pt_id = np.repeat(np.arange(n_pts, dtype=np.int32), np.diff(offsets))
    row_idx = np.arange(n_rows, dtype=np.int32)
    pt_start = offsets[pt_id]

    # 1. Forward-filled physiological state (34 vitals+labs) + static demographics (6)
    ff34, _, _ = _causal_ffill_and_tsm(X_raw, offsets, list(range(34)))
    static6 = X_raw[:, 34:40].astype(np.float32)  # Age, Gender, Unit1, Unit2, HospAdmTime, ICULOS
    hr_in_icu = (row_idx - pt_start).astype(np.float32)

    feats = [ff34, static6, hr_in_icu[:, None]]
    names = [f"ff_{c}" for c in RAW_COLS[:34]] + list(RAW_COLS[34:40]) + ["causal_hour_idx"]
    is_miss = [False] * len(names)

    # 2. Clinical composites & organ dysfunction scores
    hr = ff34[:, COL_IDX["HR"]]
    o2 = ff34[:, COL_IDX["O2Sat"]]
    temp = ff34[:, COL_IDX["Temp"]]
    sbp = ff34[:, COL_IDX["SBP"]]
    mp = ff34[:, COL_IDX["MAP"]]
    dbp = ff34[:, COL_IDX["DBP"]]
    resp = ff34[:, COL_IDX["Resp"]]
    bun = ff34[:, COL_IDX["BUN"]]
    creat = ff34[:, COL_IDX["Creatinine"]]
    lac = ff34[:, COL_IDX["Lactate"]]
    wbc = ff34[:, COL_IDX["WBC"]]
    hgb = ff34[:, COL_IDX["Hgb"]]
    plt_c = ff34[:, COL_IDX["Platelets"]]
    fio2 = ff34[:, COL_IDX["FiO2"]]

    shock_idx = np.where(sbp > 20.0, hr / np.maximum(sbp, 20.0), np.nan).astype(np.float32)
    mod_shock = np.where(mp > 15.0, hr / np.maximum(mp, 15.0), np.nan).astype(np.float32)
    pulse_p = (sbp - dbp).astype(np.float32)
    hr_resp = (hr * resp).astype(np.float32)
    temp_dev = np.abs(temp - 37.0).astype(np.float32)
    bun_cr = np.where(creat > 0.1, bun / np.maximum(creat, 0.1), np.nan).astype(np.float32)
    o2_fio2 = np.where(fio2 > 0.1, o2 / np.clip(fio2, 0.21, 1.0), np.nan).astype(np.float32)
    wbc_dev = np.abs(wbc - 8.0).astype(np.float32)
    lac_hr = (lac * hr).astype(np.float32)
    rules = compute_clinical_rules_scores(X_raw, offsets)

    comp = np.column_stack([
        shock_idx, mod_shock, pulse_p, hr_resp, temp_dev, bun_cr, o2_fio2, wbc_dev, lac_hr,
        rules["sirs"], rules["qsofa"], rules["sofa_tot"], rules["sofa_renal"],
        rules["sofa_liver"], rules["sofa_coag"], rules["sofa_resp"],
    ]).astype(np.float32)
    comp_names = [
        "shock_index", "mod_shock_index", "pulse_pressure", "hr_x_resp", "temp_abs_dev",
        "bun_creatinine_ratio", "o2sat_fio2_ratio", "wbc_abs_dev", "lactate_x_hr",
        "sirs_score", "qsofa_score", "sofa_proxy_tot", "sofa_renal", "sofa_liver",
        "sofa_coag", "sofa_resp",
    ]
    feats.append(comp)
    names.extend(comp_names)
    is_miss.extend([False] * len(comp_names))

    # 3. Causal multi-horizon kinematics for 7 key vitals + ShockIndex (8 signals):
    #    - 1h, 3h, 6h, 12h, 24h deltas
    #    - 6h causal mean & std; 12h causal mean & std
    #    - Deviation from patient's own causal expanding baseline (0..t)
    v_idx = [COL_IDX[c] for c in KEY_VITALS]
    V_mat = np.column_stack([ff34[:, v_idx], shock_idx[:, None]]).astype(np.float32)
    v_names = KEY_VITALS + ["ShockIdx"]

    for lag in (1, 3, 6, 12, 24):
        lagged = _causal_lag(V_mat, offsets, lag)
        diff = (V_mat - lagged).astype(np.float32)
        feats.append(diff)
        names.extend([f"d{lag}h_{vn}" for vn in v_names])
        is_miss.extend([False] * len(v_names))

    for win in (6, 12):
        rm, rs = _causal_rolling_stats(V_mat, offsets, win)
        feats.extend([rm, rs])
        names.extend([f"mean{win}h_{vn}" for vn in v_names] + [f"std{win}h_{vn}" for vn in v_names])
        is_miss.extend([False] * (2 * len(v_names)))

    exp_m = _causal_expanding_mean(V_mat, offsets)
    dev_base = (V_mat - exp_m).astype(np.float32)
    feats.append(dev_base)
    names.extend([f"dev_base_{vn}" for vn in v_names])
    is_miss.extend([False] * len(v_names))

    # Also 12h & 24h deltas for key lab markers (WBC, Lactate, Creatinine, Platelets, Bilirubin_total, BUN)
    lab_d_cols = ["WBC", "Lactate", "Creatinine", "Platelets", "Bilirubin_total", "BUN"]
    L_mat = ff34[:, [COL_IDX[c] for c in lab_d_cols]]
    for lag in (12, 24):
        feats.append((L_mat - _causal_lag(L_mat, offsets, lag)).astype(np.float32))
        names.extend([f"d{lag}h_{lc}" for lc in lab_d_cols])
        is_miss.extend([False] * len(lab_d_cols))

    # 4. Informative Clinician Ordering / Missingness-Time-Since-Measurement (TSM) & Lab-Burst Intensity
    #    (Strictly causal! Entirely masked out in Abl_NoMissingnessTime to quantify exact lift!)
    tsm_idx = [COL_IDX[c] for c in KEY_LABS_TSM]
    _, tsm_mat, cnt_mat = _causal_ffill_and_tsm(X_raw, offsets, tsm_idx)
    tsm_log = np.log1p(np.minimum(tsm_mat, 168.0)).astype(np.float32)
    feats.extend([tsm_log, cnt_mat])
    names.extend([f"tsm_log_{c}" for c in KEY_LABS_TSM] + [f"cnt_{c}" for c in KEY_LABS_TSM])
    is_miss.extend([True] * (2 * len(KEY_LABS_TSM)))

    # Hourly lab-order intensity & 6h / 12h causal clinician lab-workup bursts!
    labs_obs_hr = np.sum(np.isfinite(X_raw[:, ALL_LAB_IDXS]), axis=1).astype(np.float32)
    vitals_obs_hr = np.sum(np.isfinite(X_raw[:, :7]), axis=1).astype(np.float32)
    cs_lo = np.cumsum(labs_obs_hr.astype(np.int64), dtype=np.int64)
    prev_p = pt_start - 1
    hp = prev_p >= 0
    sp_p = np.maximum(prev_p, 0)
    cum_labs = (cs_lo - np.where(hp, cs_lo[sp_p], 0.0)).astype(np.float32)

    w6_s = np.maximum(pt_start, row_idx - 5) - 1
    labs_6h = (cs_lo - np.where(w6_s >= 0, cs_lo[np.maximum(w6_s, 0)], 0.0)).astype(np.float32)
    w12_s = np.maximum(pt_start, row_idx - 11) - 1
    labs_12h = (cs_lo - np.where(w12_s >= 0, cs_lo[np.maximum(w12_s, 0)], 0.0)).astype(np.float32)

    # Hours since ANY lab was measured
    any_lab = labs_obs_hr > 0
    idx_al = np.where(any_lab, row_idx, -1)
    last_al = np.maximum.accumulate(idx_al)
    tsm_any_lab = np.where(last_al >= pt_start, (row_idx - last_al).astype(np.float32), 999.0)
    tsm_any_lab_log = np.log1p(np.minimum(tsm_any_lab, 168.0)).astype(np.float32)

    burst_mat = np.column_stack([labs_obs_hr, vitals_obs_hr, cum_labs, labs_6h, labs_12h, tsm_any_lab_log]).astype(np.float32)
    burst_names = ["labs_obs_hr", "vitals_obs_hr", "cum_labs_ordered", "labs_burst_6h", "labs_burst_12h", "tsm_any_lab_log"]
    feats.append(burst_mat)
    names.extend(burst_names)
    is_miss.extend([True] * len(burst_names))

    X_out = np.hstack(feats).astype(np.float32)
    miss_mask = np.asarray(is_miss, dtype=bool)
    return X_out, names, miss_mask
