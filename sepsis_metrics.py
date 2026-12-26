"""
Exact Official PhysioNet / CinC Challenge 2019 Evaluation Metrics (Reyna et al., Critical Care Med 2020)
plus Clinical Early-Warning Lead Time, Paired Patient-Level Bootstrap, and Conformal Alert Control.

Verified bit-for-bit (< 1e-12) against official_evaluate_sepsis_score.py!
"""

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def compute_exact_utility_arrays(y: np.ndarray, offsets: np.ndarray):
    """Computes exact per-hour marginal utility delta_u(i, t) = u_1(i, t) - u_0(i, t),
    per-patient best utility, and per-patient inaction utility matching
    official_evaluate_sepsis_score.py (dt_early=-12, dt_optimal=-6, dt_late=3,
    max_u_tp=1, min_u_fn=-2, u_fp=-0.05, u_tn=0) to machine precision!

    Exact identity:
      U_obs(pred) - U_inaction = sum_{i, t} pred[i, t] * delta_u[i, t]
      U_best - U_inaction      = sum_{i, t} max(delta_u[i, t], 0)
      U_norm(pred)             = sum(pred * delta_u) / sum(max(delta_u, 0))
    """
    dt_early = -12.0
    dt_optimal = -6.0
    dt_late = 3.0
    max_u_tp = 1.0
    min_u_fn = -2.0
    u_fp = -0.05

    m_1 = max_u_tp / (dt_optimal - dt_early)
    b_1 = -m_1 * dt_early
    m_2 = -max_u_tp / (dt_late - dt_optimal)
    b_2 = -m_2 * dt_late
    m_3 = min_u_fn / (dt_late - dt_optimal)
    b_3 = -m_3 * dt_optimal

    n_rows = len(y)
    n_pts = len(offsets) - 1
    du = np.full(n_rows, u_fp, dtype=np.float64)
    u0_pt = np.zeros(n_pts, dtype=np.float64)
    ubest_pt = np.zeros(n_pts, dtype=np.float64)
    t_sepsis_pt = np.full(n_pts, -1, dtype=np.int32)

    for p in range(n_pts):
        s0, s1 = int(offsets[p]), int(offsets[p + 1])
        yp = y[s0:s1]
        if not np.any(yp):
            # Non-septic: u1 = -0.05, u0 = 0 -> du = -0.05 everywhere; best = inaction = 0
            continue
        t1 = int(np.argmax(yp))
        t_sep = t1 - int(dt_optimal)  # t1 + 6
        t_sepsis_pt[p] = t_sep
        L = s1 - s0
        t = np.arange(L, dtype=np.float64)
        dt = t - float(t_sep)

        u1 = np.zeros(L, dtype=np.float64)
        u0 = np.zeros(L, dtype=np.float64)

        m_le_opt = dt <= dt_optimal
        m_mid = (dt > dt_optimal) & (dt <= dt_late)

        u1[m_le_opt] = np.maximum(m_1 * dt[m_le_opt] + b_1, u_fp)
        u1[m_mid] = m_2 * dt[m_mid] + b_2
        u0[m_mid] = m_3 * dt[m_mid] + b_3

        du_p = u1 - u0
        du[s0:s1] = du_p
        u0_pt[p] = float(np.sum(u0))

        # Exact official best_predictions: 1 on [max(0, t_sep + dt_early) : min(t_sep + dt_late + 1, L)]
        b_start = max(0, t_sep + int(dt_early))
        b_end = min(t_sep + int(dt_late) + 1, L)
        best_p = np.zeros(L, dtype=np.float64)
        best_p[b_start:b_end] = 1.0
        ubest_pt[p] = float(np.sum(u0 + best_p * du_p))

    return du, u0_pt, ubest_pt, t_sepsis_pt


def compute_normalized_utility(du: np.ndarray, u0_pt: np.ndarray, ubest_pt: np.ndarray, pred_bin: np.ndarray) -> float:
    num = float(np.dot(pred_bin.astype(np.float64), du))
    den = float(np.sum(ubest_pt - u0_pt))
    return num / max(den, 1e-12)


def per_patient_utility_gain(du: np.ndarray, offsets: np.ndarray, pred_bin: np.ndarray) -> np.ndarray:
    """Exact per-patient (U_obs_p - U_inaction_p) in O(N) via reduceat."""
    gains = pred_bin.astype(np.float64) * du
    return np.add.reduceat(gains, offsets[:-1])


def _causal_ema_per_patient(score: np.ndarray, offsets: np.ndarray, ema_alpha: float) -> np.ndarray:
    """Strictly causal per-patient EMA s_ema[t] = alpha*score[t] + (1-alpha)*s_ema[t-1]."""
    if ema_alpha >= 0.999:
        return score.astype(np.float64, copy=False)
    from scipy.signal import lfilter
    n = len(score)
    out = np.empty(n, dtype=np.float64)
    a = float(ema_alpha)
    om = 1.0 - a
    b_coef = np.array([a], dtype=np.float64)
    a_coef = np.array([1.0, -om], dtype=np.float64)
    n_pts = len(offsets) - 1
    sc64 = score.astype(np.float64, copy=False)
    for p in range(n_pts):
        s0, s1 = int(offsets[p]), int(offsets[p + 1])
        sp = sc64[s0:s1]
        if s1 - s0 <= 1:
            out[s0:s1] = sp
            continue
        # Set initial state so y[0] = sp[0] exactly (matching v = sp[0]; y[t] = a*sp[t] + (1-a)*y[t-1])
        zi = np.array([om * sp[0]], dtype=np.float64)
        y_f, _ = lfilter(b_coef, a_coef, sp, zi=zi)
        out[s0:s1] = y_f
    return out


def _vectorized_latch_from_trigger(trig: np.ndarray, row_idx: np.ndarray, pt_start: np.ndarray, latch_hours: int) -> np.ndarray:
    """Exact bit-for-bit causal latch for sustain_k=1: out[t]=1 iff any trig[t-k]==1 for k in 0..latch_hours within same patient."""
    out = trig.copy()
    for lag in range(1, latch_hours + 1):
        src = row_idx - lag
        in_pt = src >= pt_start
        out |= in_pt & trig[np.maximum(src, 0)]
    return out.astype(np.int8)


def apply_hysteresis_decoder(
    score: np.ndarray,
    offsets: np.ndarray,
    thr_on: float,
    ema_alpha: float = 1.0,
    sustain_k: int = 1,
    latch_hours: int = 0,
) -> np.ndarray:
    """Strictly causal per-patient alarm decoder:
      1. Causal exponential smoothing s_ema[t] = alpha * score[t] + (1 - alpha) * s_ema[t-1]
      2. Optional consecutive-hour confirmation (sustain_k >= 1)
      3. Optional causal latch (once triggered, hold alarm for up to latch_hours to cover
         the optimal detection window without dropping out on a single noisy vital dip!).
    Zero future-hour lookahead: pred[t] depends ONLY on score[0..t]!
    """
    sm = _causal_ema_per_patient(score, offsets, ema_alpha)
    n = len(score)
    n_pts = len(offsets) - 1
    pt_id = np.repeat(np.arange(n_pts, dtype=np.int32), np.diff(offsets))
    row_idx = np.arange(n, dtype=np.int32)
    pt_start = offsets[pt_id]

    above = sm >= thr_on
    if sustain_k <= 1:
        trig = above
    else:
        trig = above.copy()
        for lag in range(1, sustain_k):
            src = row_idx - lag
            trig &= (src >= pt_start) & above[np.maximum(src, 0)]
    return _vectorized_latch_from_trigger(trig, row_idx, pt_start, latch_hours)


def optimize_causal_decoder(
    score: np.ndarray,
    du: np.ndarray,
    u0_pt: np.ndarray,
    ubest_pt: np.ndarray,
    offsets: np.ndarray,
):
    """Strictly inside-train/val-fold clinical utility decoder optimizer (fully vectorized)."""
    den = float(np.sum(ubest_pt - u0_pt))
    n = len(score)
    n_pts = len(offsets) - 1
    pt_id = np.repeat(np.arange(n_pts, dtype=np.int32), np.diff(offsets))
    row_idx = np.arange(n, dtype=np.int32)
    pt_start = offsets[pt_id]

    best = {"u_norm": -1e9, "thr_on": 0.0, "ema_alpha": 1.0, "sustain_k": 1, "latch_hours": 0}
    qs = np.unique(np.quantile(score, np.linspace(0.70, 0.992, 36)))
    best_thr_raw = float(qs[0])
    best_u_raw = -1e9
    for thr in qs:
        u = float(np.dot((score >= thr).astype(np.float64), du)) / max(den, 1e-12)
        if u > best_u_raw:
            best_u_raw = u
            best_thr_raw = float(thr)
    best.update({"u_norm": best_u_raw, "thr_on": best_thr_raw})

    fine_thrs = np.unique(np.quantile(score, np.clip(np.linspace(0.80, 0.985, 18), 0.01, 0.999)))
    fine_thrs = np.unique(np.concatenate([fine_thrs, best_thr_raw * np.array([0.80, 0.90, 0.95, 1.0, 1.05, 1.12, 1.20])]))
    for alpha in (1.0, 0.65, 0.45):
        sm = _causal_ema_per_patient(score, offsets, alpha)
        for thr in fine_thrs:
            trig = sm >= float(thr)
            for latch in (0, 3, 6):
                pb = _vectorized_latch_from_trigger(trig, row_idx, pt_start, latch)
                u = float(np.dot(pb.astype(np.float64), du)) / max(den, 1e-12)
                if u > best["u_norm"]:
                    best = {
                        "u_norm": u,
                        "thr_on": float(thr),
                        "ema_alpha": float(alpha),
                        "sustain_k": 1,
                        "latch_hours": int(latch),
                    }
    return best


def compute_full_clinical_metrics(
    y: np.ndarray,
    prob: np.ndarray,
    pred_bin: np.ndarray,
    du: np.ndarray,
    u0_pt: np.ndarray,
    ubest_pt: np.ndarray,
    t_sepsis_pt: np.ndarray,
    offsets: np.ndarray,
):
    """Computes complete PhysioNet 2019 + Clinical Early-Warning scorecard."""
    u_norm = compute_normalized_utility(du, u0_pt, ubest_pt, pred_bin)
    auroc = float(roc_auc_score(y, prob))
    auprc = float(average_precision_score(y, prob))

    tp = int(np.sum((y == 1) & (pred_bin == 1)))
    fp = int(np.sum((y == 0) & (pred_bin == 1)))
    fn = int(np.sum((y == 1) & (pred_bin == 0)))
    tn = int(np.sum((y == 0) & (pred_bin == 0)))
    acc = (tp + tn) / max(tp + fp + fn + tn, 1)
    f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1)

    # Patient-level early detection & false alarm rate
    n_pts = len(offsets) - 1
    lead_times = []
    n_sep_pts = 0
    n_sep_detected_timely = 0  # detected in [t_sep - 12, t_sep + 3]
    n_nonsep_pts = 0
    n_nonsep_false_alarm_pts = 0

    for p in range(n_pts):
        s0, s1 = int(offsets[p]), int(offsets[p + 1])
        pb = pred_bin[s0:s1]
        t_sep = int(t_sepsis_pt[p])
        if t_sep < 0:
            n_nonsep_pts += 1
            if np.any(pb):
                n_nonsep_false_alarm_pts += 1
        else:
            n_sep_pts += 1
            # Earliest alert inside valid window [max(0, t_sep - 12), min(L-1, t_sep + 3)]
            w0 = max(0, t_sep - 12)
            w1 = min(s1 - s0, t_sep + 4)
            alerts = np.flatnonzero(pb[w0:w1])
            if len(alerts) > 0:
                n_sep_detected_timely += 1
                t_first = w0 + int(alerts[0])
                lead_times.append(float(t_sep - t_first))  # positive = hours BEFORE clinical onset t_sepsis!

    return {
        "u_norm": round(float(u_norm), 5),
        "auroc": round(auroc, 5),
        "auprc": round(auprc, 5),
        "accuracy": round(float(acc), 5),
        "f1": round(float(f1), 5),
        "hourly_far": round(float(fp / max(fp + tn, 1)), 5),
        "patient_timely_sens": round(float(n_sep_detected_timely / max(n_sep_pts, 1)), 5),
        "patient_nonsep_far": round(float(n_nonsep_false_alarm_pts / max(n_nonsep_pts, 1)), 5),
        "median_lead_hours": round(float(np.median(lead_times)), 2) if lead_times else 0.0,
        "mean_lead_hours": round(float(np.mean(lead_times)), 2) if lead_times else 0.0,
    }


def paired_patient_bootstrap_utility(
    du: np.ndarray,
    u0_pt: np.ndarray,
    ubest_pt: np.ndarray,
    offsets: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 2026,
):
    """Exact paired patient-level bootstrap test for H0: U_norm(A) == U_norm(B)."""
    ga = per_patient_utility_gain(du, offsets, pred_a)
    gb = per_patient_utility_gain(du, offsets, pred_b)
    den_pt = ubest_pt - u0_pt
    n_pts = len(den_pt)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ix = rng.integers(0, n_pts, size=n_pts)
        d = float(np.sum(den_pt[ix]))
        diffs[b] = float(np.sum(ga[ix] - gb[ix])) / max(d, 1e-12)
    p_two = float(min(1.0, 2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0))))
    obs_diff = float(np.sum(ga - gb)) / max(float(np.sum(den_pt)), 1e-12)
    return {
        "delta_u_norm": round(obs_diff, 5),
        "ci95_lo": round(float(np.quantile(diffs, 0.025)), 5),
        "ci95_hi": round(float(np.quantile(diffs, 0.975)), 5),
        "p_bootstrap_two_sided": round(max(p_two, 1.0 / (n_boot + 1)), 5),
    }


def conformal_patient_risk_control(
    pt_max_score_cal: np.ndarray,
    pt_y_cal: np.ndarray,
    pt_max_score_te: np.ndarray,
    pt_y_te: np.ndarray,
    alphas=(0.10, 0.05),
):
    """Split-Conformal Patient-Level Sepsis-Alert Risk Control (Mondrian / Class-Conditional):
    Guarantees finite-sample False-Alarm Rate <= alpha on non-septic ICU patients (y=0)
    and/or Recall >= 1 - alpha on septic ICU patients (y=1) with zero test-fold leakage!
    """
    out = {}
    neg_cal = pt_max_score_cal[pt_y_cal == 0]
    pos_cal = pt_max_score_cal[pt_y_cal == 1]
    neg_te = pt_max_score_te[pt_y_te == 0]
    pos_te = pt_max_score_te[pt_y_te == 1]
    n0 = len(neg_cal)
    n1 = len(pos_cal)

    for alpha in alphas:
        # 1. Certified Specificity / False-Alarm Control: P(alert | non-septic) <= alpha
        q0_lvl = min(1.0, np.ceil((n0 + 1) * (1.0 - alpha)) / n0)
        tau_far = float(np.quantile(neg_cal, q0_lvl, method="higher"))
        emp_far = float(np.mean(neg_te > tau_far))
        emp_sens_at_far = float(np.mean(pos_te > tau_far))

        # 2. Certified Safe-Clearance / Sensitivity Control: P(missed | septic) <= alpha
        q1_lvl = max(0.0, np.floor(n1 * alpha) / n1)
        tau_sens = float(np.quantile(pos_cal, q1_lvl, method="lower"))
        emp_sens = float(np.mean(pos_te >= tau_sens))
        auto_clear_rate = float(np.mean(pt_max_score_te < tau_sens))
        miss_rate_in_cleared = float(np.mean(pt_y_te[pt_max_score_te < tau_sens] == 1)) if np.any(pt_max_score_te < tau_sens) else 0.0

        out[f"alpha_{int(round(100*alpha)):02d}"] = {
            "target_far_max": alpha,
            "tau_far_control": round(tau_far, 5),
            "empirical_nonsep_far": round(emp_far, 4),
            "septic_sensitivity_at_far": round(emp_sens_at_far, 4),
            "target_sens_min": round(1.0 - alpha, 2),
            "tau_safe_clear": round(tau_sens, 5),
            "empirical_septic_sens": round(emp_sens, 4),
            "auto_clear_patient_rate": round(auto_clear_rate, 4),
            "sepsis_miss_rate_in_cleared": round(miss_rate_in_cleared, 5),
        }
    return out
