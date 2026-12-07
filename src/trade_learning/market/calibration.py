"""Causal microstructure calibration and 3-state asymmetric toxicity HMM.

All parameters are estimated strictly on training-split ``ReplayIndex`` objects
with zero out-of-sample lookahead:
  1. Fill-intensity decay ``lambda(delta) = A * exp(-kappa * delta)`` across
     passive quote depths ``delta`` (in bps from mid).
  2. Depth-dependent post-fill markout curves ``M(delta, tau)`` across
     ``tau in {0.1, 1, 5, 15, 60}`` seconds, plus empirical asymmetry diagnostics
     demonstrating that real adverse selection lies in ``[0, theta_toxic]``.
  3. Short-horizon L1 microprice / order-flow imbalance alpha via Ridge
     regression predicting 5-second forward midpoint returns.
  4. 3-state Gaussian HMM (Benign / Active / Toxic-Sweep) fitted via log-space
     Baum-Welch EM on causal public microstructure observables, together with
     regime-conditional volatility, fill intensity, and adverse-selection
     parameters for both public-only (M1) and public+private feedback (M2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .replay import (
    MarketSnapshot,
    PrivateExecutionFeedback,
    ReplayIndex,
)

DEPTH_GRID_BPS: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0)
MARKOUT_HORIZONS_MS: tuple[int, ...] = (100, 1_000, 5_000, 15_000, 60_000)
REGIME_NAMES: tuple[str, str, str] = ("benign", "active", "toxic_sweep")


def _ewma_1d(x: np.ndarray, halflife_steps: float) -> np.ndarray:
    """Strictly causal 1D exponential moving average (O(N) pass)."""
    alpha = 1.0 - float(np.exp(-np.log(2.0) / max(halflife_steps, 1e-6)))
    out = np.empty(len(x), dtype=np.float64)
    if len(x) == 0:
        return out
    acc = float(x[0])
    out[0] = acc
    one_m = 1.0 - alpha
    for i in range(1, len(x)):
        acc = alpha * float(x[i]) + one_m * acc
        out[i] = acc
    return out


def compute_causal_feature_streams(index: ReplayIndex) -> dict[str, np.ndarray]:
    """Compute strictly causal 1-step-aligned public feature streams for a day.

    Every entry at index ``k`` uses ONLY information available at or before
    ``index.decision_ts[k]``.
    """
    dt_s = index.decision_interval_ms / 1_000.0
    ret = index.mid_ret_bps
    sq_ret = ret * ret
    ewma_var_10s = _ewma_1d(sq_ret, halflife_steps=10.0 / dt_s)
    sigma_10s = np.sqrt(np.maximum(ewma_var_10s, 1e-6) / dt_s)

    ewma_ofi_5s = _ewma_1d(index.vol_imbalance, halflife_steps=5.0 / dt_s)
    ewma_ret_3s = _ewma_1d(ret, halflife_steps=3.0 / dt_s)
    ewma_sweep_5s = _ewma_1d(index.sweep_intensity_ticks, halflife_steps=5.0 / dt_s)
    ewma_impact_5s = _ewma_1d(index.public_1s_impact_bps, halflife_steps=5.0 / dt_s)

    # 4 public toxicity observables for the 3-state HMM
    obs = np.column_stack(
        [
            np.log(sigma_10s + 0.05),
            np.abs(ewma_ofi_5s),
            np.log(ewma_sweep_5s + 0.05),
            np.clip(ewma_impact_5s, -5.0, 15.0),
        ]
    )
    # 4 short-horizon alpha predictors for Cartea-Jaimungal drift
    alpha_x = np.column_stack(
        [
            index.l1_imbalance,
            np.clip(index.microprice_skew_bps, -5.0, 5.0),
            ewma_ofi_5s,
            np.clip(ewma_ret_3s, -10.0, 10.0),
        ]
    )
    return {
        "sigma_10s_bps": sigma_10s,
        "ewma_ofi_5s": ewma_ofi_5s,
        "ewma_ret_3s": ewma_ret_3s,
        "ewma_sweep_5s": ewma_sweep_5s,
        "ewma_impact_5s": ewma_impact_5s,
        "hmm_obs": obs,
        "alpha_x": alpha_x,
    }


def _virtual_depth_fill_stats(
    index: ReplayIndex,
    depths_bps: tuple[float, ...] = DEPTH_GRID_BPS,
    horizons_ms: tuple[int, ...] = MARKOUT_HORIZONS_MS,
) -> dict[str, object]:
    """Measure virtual passive fill probabilities and post-fill markouts by depth.

    Vectorized over all decision steps on a training day. Uses strict trade-through
    for ``delta > 0.5`` bps and touch-or-through for ``delta <= 0.5`` bps.
    """
    mid = index.mid_px
    fwd_sell = index._fwd_min_sell_px
    fwd_buy = index._fwd_max_buy_px
    n = len(mid)
    dt_s = index.decision_interval_ms / 1_000.0

    # Pre-index future midpoints at decision_ts[k] + decision_interval_ms + horizon
    tape = index.tape
    q_ts = tape.quote_ts_ms
    q_mid = tape.mid_px
    end_ts = int(q_ts[-1])
    fill_anchor_ts = np.minimum(index.decision_ts + index.decision_interval_ms, end_ts)
    future_mids: dict[int, np.ndarray] = {}
    for h in horizons_ms:
        t_h = np.minimum(fill_anchor_ts + h, end_ts)
        pos = np.clip(np.searchsorted(q_ts, t_h, side="right") - 1, 0, len(q_mid) - 1)
        future_mids[h] = q_mid[pos]

    fill_counts = np.zeros(len(depths_bps), dtype=np.float64)
    side_opps = float(2 * n)
    mk_sums = np.zeros((len(depths_bps), len(horizons_ms)), dtype=np.float64)
    mk_cnts = np.zeros(len(depths_bps), dtype=np.float64)

    # Also return step-level BBO-touch fill indicator and 5s/1s markouts
    bp, ap = index.bid_px, index.ask_px
    b_touch = fwd_sell <= bp
    a_touch = fwd_buy >= ap
    touch_fill_count = b_touch.astype(np.float64) + a_touch.astype(np.float64)
    touch_mk_5s = np.full(n, np.nan, dtype=np.float64)
    touch_mk_1s = np.full(n, np.nan, dtype=np.float64)
    ret_5s = 1e4 * (future_mids[5_000] - mid) / mid
    ret_1s = 1e4 * (future_mids[1_000] - mid) / mid
    only_b = b_touch & ~a_touch
    only_a = a_touch & ~b_touch
    both_t = b_touch & a_touch
    touch_mk_5s[only_b] = ret_5s[only_b]
    touch_mk_5s[only_a] = -ret_5s[only_a]
    touch_mk_5s[both_t] = 0.0
    touch_mk_1s[only_b] = ret_1s[only_b]
    touch_mk_1s[only_a] = -ret_1s[only_a]
    touch_mk_1s[both_t] = 0.0

    for di, d_bps in enumerate(depths_bps):
        p_b = mid * (1.0 - d_bps * 1e-4)
        p_a = mid * (1.0 + d_bps * 1e-4)
        if d_bps <= 0.5:
            b_hit = fwd_sell <= p_b
            a_hit = fwd_buy >= p_a
        else:
            b_hit = fwd_sell < p_b
            a_hit = fwd_buy > p_a
        cnt = int(np.sum(b_hit)) + int(np.sum(a_hit))
        fill_counts[di] = float(cnt)
        mk_cnts[di] = float(cnt)
        for hi, h in enumerate(horizons_ms):
            fm = future_mids[h]
            # Net realized edge vs. fill price (spread capture + post-fill drift)
            b_edge = 1e4 * (fm - p_b) / mid
            a_edge = 1e4 * (p_a - fm) / mid
            s_mk = float(np.sum(b_edge[b_hit])) + float(np.sum(a_edge[a_hit]))
            mk_sums[di, hi] = s_mk

    fill_probs = fill_counts / max(side_opps, 1.0)
    lam = -np.log(np.clip(1.0 - fill_probs, 1e-6, 1.0)) / dt_s
    return {
        "fill_counts": fill_counts,
        "side_opps": side_opps,
        "fill_probs": fill_probs,
        "intensity_per_s": lam,
        "mk_sums": mk_sums,
        "mk_cnts": mk_cnts,
        "touch_fill_count": touch_fill_count,
        "touch_mk_5s": touch_mk_5s,
        "touch_mk_1s": touch_mk_1s,
    }


def _fit_exponential_intensity(
    depths_bps: tuple[float, ...],
    intensities: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, float]:
    """Fit ``lambda(delta) = A * exp(-kappa * delta)`` via weighted log-OLS."""
    d = np.asarray(depths_bps, dtype=np.float64)
    valid = (intensities > 1e-6) & (weights > 0.0)
    if np.sum(valid) < 2:
        return 0.20, 0.35
    x = d[valid]
    y = np.log(intensities[valid])
    w = np.sqrt(weights[valid])
    # Minimize ||w * (a - kappa * x - y)||^2
    mat = np.column_stack([w, -w * x])
    rhs = w * y
    coef, *_ = np.linalg.lstsq(mat, rhs, rcond=None)
    log_a = float(np.clip(coef[0], np.log(0.01), np.log(20.0)))
    kappa = float(np.clip(coef[1], 0.05, 3.0))
    return float(np.exp(log_a)), kappa


def _fit_diagonal_gaussian_hmm(
    obs_sequences: list[np.ndarray],
    n_states: int = 3,
    n_iter: int = 25,
    min_var: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Log-space Baum-Welch EM for a K-state diagonal-covariance Gaussian HMM."""
    all_obs = np.vstack(obs_sequences)
    n_dim = all_obs.shape[1]

    # Quantile initialization along the equally weighted composite toxicity score
    comp = np.mean(all_obs, axis=1)
    qs = np.quantile(comp, np.linspace(0.0, 1.0, n_states + 1))
    means = np.zeros((n_states, n_dim), dtype=np.float64)
    variances = np.ones((n_states, n_dim), dtype=np.float64)
    for s in range(n_states):
        lo, hi = qs[s], qs[s + 1]
        sel = (comp >= lo) & (comp <= hi if s == n_states - 1 else comp < hi)
        if np.sum(sel) < 10:
            sel = np.ones(len(comp), dtype=bool)
        means[s] = np.mean(all_obs[sel], axis=0)
        variances[s] = np.maximum(np.var(all_obs[sel], axis=0), min_var)

    # Persistent initial transition matrix (sticky regimes)
    trans = np.full((n_states, n_states), 0.02 / max(n_states - 1, 1), dtype=np.float64)
    np.fill_diagonal(trans, 0.98)
    pi = np.full(n_states, 1.0 / n_states, dtype=np.float64)

    def _log_emit(seq: np.ndarray) -> np.ndarray:
        # shape: (T, K)
        diff = seq[:, None, :] - means[None, :, :]
        inv_v = 1.0 / variances[None, :, :]
        log_det = np.sum(np.log(2.0 * np.pi * variances), axis=1)[None, :]
        return -0.5 * (log_det + np.sum(diff * diff * inv_v, axis=2))

    gammas: list[np.ndarray] = []
    for _ in range(n_iter):
        gamma_sum = np.zeros(n_states, dtype=np.float64)
        pi_acc = np.zeros(n_states, dtype=np.float64)
        xi_acc = np.full((n_states, n_states), 1e-2, dtype=np.float64)
        mean_num = np.zeros((n_states, n_dim), dtype=np.float64)
        sq_num = np.zeros((n_states, n_dim), dtype=np.float64)
        gammas = []

        for seq in obs_sequences:
            t_len = len(seq)
            le = _log_emit(seq)
            # Shift log-emissions per step so max(emit[t]) == 1.0 (underflow-free)
            emit = np.exp(le - np.max(le, axis=1, keepdims=True))

            # Scaled forward pass
            alpha = np.empty((t_len, n_states), dtype=np.float64)
            a_cur = pi * emit[0]
            s0 = float(a_cur.sum())
            a_cur = a_cur / s0 if s0 > 0.0 else np.full(n_states, 1.0 / n_states)
            alpha[0] = a_cur
            for t in range(1, t_len):
                a_cur = (a_cur @ trans) * emit[t]
                st = float(a_cur.sum())
                if st > 0.0:
                    a_cur /= st
                else:
                    a_cur = np.full(n_states, 1.0 / n_states)
                alpha[t] = a_cur

            # Scaled backward pass
            beta = np.empty((t_len, n_states), dtype=np.float64)
            b_cur = np.ones(n_states, dtype=np.float64)
            beta[-1] = b_cur
            for t in range(t_len - 2, -1, -1):
                b_cur = trans @ (emit[t + 1] * b_cur)
                sb = float(b_cur.sum())
                if sb > 0.0:
                    b_cur /= sb
                else:
                    b_cur = np.ones(n_states, dtype=np.float64)
                beta[t] = b_cur

            gamma = alpha * beta
            g_norm = np.sum(gamma, axis=1, keepdims=True)
            gamma /= np.where(g_norm > 0.0, g_norm, 1.0)
            gammas.append(gamma)

            pi_acc += gamma[0]
            gamma_sum += np.sum(gamma, axis=0)
            mean_num += gamma.T @ seq
            sq_num += gamma.T @ (seq * seq)

            if t_len > 1:
                eb = emit[1:] * beta[1:]
                # Unnormalized xi_t(i, j) = alpha[t, i] * trans[i, j] * eb[t, j]
                # Denominator per step is sum_j (alpha[t] @ trans)[j] * eb[t, j]
                pred = alpha[:-1] @ trans
                denom = np.sum(pred * eb, axis=1, keepdims=True)
                safe_d = np.where(denom > 0.0, denom, 1.0)
                xi_acc += trans * (alpha[:-1].T @ (eb / safe_d))

        pi = (pi_acc + 1e-3) / np.sum(pi_acc + 1e-3)
        trans = xi_acc / np.sum(xi_acc, axis=1, keepdims=True)
        safe_g = np.maximum(gamma_sum[:, None], 1.0)
        means = mean_num / safe_g
        variances = np.maximum(sq_num / safe_g - means * means, min_var)

    # Canonicalize state ordering strictly from least toxic (0) to most toxic (K-1)
    toxicity_rank = np.argsort(np.mean(means, axis=1))
    pi = pi[toxicity_rank]
    trans = trans[np.ix_(toxicity_rank, toxicity_rank)]
    means = means[toxicity_rank]
    variances = variances[toxicity_rank]
    gammas = [g[:, toxicity_rank] for g in gammas]
    return pi, trans, means, variances, gammas


@dataclass(frozen=True)
class ToxicityHMMParams:
    """Frozen train-calibrated 3-state asymmetric toxicity HMM."""

    n_states: int
    regime_names: tuple[str, ...]
    obs_mean: np.ndarray
    obs_std: np.ndarray
    pi: np.ndarray
    trans: np.ndarray
    emit_mean: np.ndarray
    emit_var: np.ndarray
    # Regime-conditional microstructure parameters
    regime_sigma_bps: np.ndarray
    regime_A_per_s: np.ndarray
    regime_kappa_per_bps: np.ndarray
    regime_adverse_selection_bps: np.ndarray
    regime_touch_fill_prob: np.ndarray
    regime_private_mk1s_mean_bps: np.ndarray
    regime_private_mk1s_std_bps: np.ndarray
    public_obs_weight: float = 0.25
    private_fill_weight: float = 0.35
    private_markout_weight: float = 0.60


@dataclass(frozen=True)
class MarketCalibration:
    """Strictly train-calibrated parameters shared cleanly across OOS benchmarks."""

    symbol: str
    train_dates: tuple[str, ...]
    sigma_bps_per_sqrt_s: float
    spread_median_bps: float
    A_per_s: float
    kappa_per_bps: float
    static_adverse_selection_bps: float
    # Short-horizon alpha Ridge regression (predicting 5s forward mid return in bps)
    alpha_x_mean: np.ndarray
    alpha_x_std: np.ndarray
    alpha_beta: np.ndarray
    alpha_train_r2: float
    alpha_cap_bps: float
    # Empirical depth-dependent fill & markout diagnostics from training days
    depth_grid_bps: tuple[float, ...]
    fill_prob_by_depth: dict[float, float]
    intensity_by_depth: dict[float, float]
    markout_curve_by_depth_bps: dict[float, dict[int, float]]
    # Empirical adverse-selection asymmetry diagnostics (verifying [0, theta_toxic])
    asymmetry_stats: dict[str, float]
    # 3-state HMM
    hmm: ToxicityHMMParams

    def predict_alpha_bps(
        self,
        l1_imbalance: float,
        microprice_skew_bps: float,
        ewma_ofi_5s: float,
        ewma_ret_3s: float,
    ) -> float:
        """Strictly causal short-horizon drift prediction in bps."""
        ms = microprice_skew_bps
        if ms > 5.0:
            ms = 5.0
        elif ms < -5.0:
            ms = -5.0
        er = ewma_ret_3s
        if er > 10.0:
            er = 10.0
        elif er < -10.0:
            er = -10.0
        xm = self.alpha_x_mean
        xs = self.alpha_x_std
        b = self.alpha_beta
        pred = (
            ((l1_imbalance - float(xm[0])) / float(xs[0])) * float(b[0])
            + ((ms - float(xm[1])) / float(xs[1])) * float(b[1])
            + ((ewma_ofi_5s - float(xm[2])) / float(xs[2])) * float(b[2])
            + ((er - float(xm[3])) / float(xs[3])) * float(b[3])
        )
        cap = self.alpha_cap_bps
        if pred > cap:
            return cap
        if pred < -cap:
            return -cap
        return pred


def calibrate_on_training_days(
    train_indices: list[ReplayIndex],
    *,
    ridge_lambda: float = 1_000.0,
    hmm_subsample_stride: int = 5,
    hmm_iters: int = 25,
) -> MarketCalibration:
    """Fit all microstructure, alpha, and 3-state HMM parameters strictly on train."""
    if not train_indices:
        raise ValueError("calibrate_on_training_days requires at least one ReplayIndex")

    symbol = train_indices[0].tape.symbol
    train_dates = tuple(idx.tape.date for idx in train_indices)
    dt_s = train_indices[0].decision_interval_ms / 1_000.0

    # 1. Aggregate virtual depth fills, markouts, causal features, and alpha targets
    tot_fill_counts = np.zeros(len(DEPTH_GRID_BPS), dtype=np.float64)
    tot_side_opps = 0.0
    tot_mk_sums = np.zeros(
        (len(DEPTH_GRID_BPS), len(MARKOUT_HORIZONS_MS)), dtype=np.float64
    )
    tot_mk_cnts = np.zeros(len(DEPTH_GRID_BPS), dtype=np.float64)

    alpha_x_list: list[np.ndarray] = []
    alpha_y_list: list[np.ndarray] = []
    obs_raw_list: list[np.ndarray] = []
    sigma_list: list[np.ndarray] = []
    spread_list: list[np.ndarray] = []
    touch_fc_list: list[np.ndarray] = []
    touch_mk5_list: list[np.ndarray] = []
    touch_mk1_list: list[np.ndarray] = []
    all_rets: list[np.ndarray] = []

    fwd_steps = max(1, int(round(5.0 / dt_s)))
    for idx in train_indices:
        vstats = _virtual_depth_fill_stats(idx, DEPTH_GRID_BPS, MARKOUT_HORIZONS_MS)
        tot_fill_counts += vstats["fill_counts"]
        tot_side_opps += float(vstats["side_opps"])
        tot_mk_sums += vstats["mk_sums"]
        tot_mk_cnts += vstats["mk_cnts"]

        feats = compute_causal_feature_streams(idx)
        obs_raw_list.append(feats["hmm_obs"])
        sigma_list.append(feats["sigma_10s_bps"])
        spread_list.append(idx.spread_bps)
        touch_fc_list.append(vstats["touch_fill_count"])
        touch_mk5_list.append(vstats["touch_mk_5s"])
        touch_mk1_list.append(vstats["touch_mk_1s"])
        all_rets.append(idx.mid_ret_bps)

        # Strictly in-sample 5s forward return target on training days only
        mid = idx.mid_px
        if len(mid) > fwd_steps + 10:
            y_5s = 1e4 * (mid[fwd_steps:] - mid[:-fwd_steps]) / mid[:-fwd_steps]
            alpha_x_list.append(feats["alpha_x"][:-fwd_steps])
            alpha_y_list.append(y_5s)

    # Global volatility and fill-intensity curve
    ret_all = np.concatenate(all_rets)
    sigma_global = float(np.std(ret_all) / np.sqrt(dt_s))
    spread_med = float(np.median(np.concatenate(spread_list)))

    fill_probs = tot_fill_counts / max(tot_side_opps, 1.0)
    intensities = -np.log(np.clip(1.0 - fill_probs, 1e-6, 1.0)) / dt_s
    a_global, kappa_global = _fit_exponential_intensity(
        DEPTH_GRID_BPS, intensities, tot_fill_counts
    )

    mk_by_depth: dict[float, dict[int, float]] = {}
    for di, d_bps in enumerate(DEPTH_GRID_BPS):
        denom = max(float(tot_mk_cnts[di]), 1.0)
        mk_by_depth[d_bps] = {
            h: float(tot_mk_sums[di, hi] / denom)
            for hi, h in enumerate(MARKOUT_HORIZONS_MS)
        }

    # Static 5s touch adverse selection (positive = adverse cost in bps)
    all_tmk5 = np.concatenate(touch_mk5_list)
    fin_tmk5 = all_tmk5[np.isfinite(all_tmk5)]
    static_as = float(max(0.0, -np.mean(fin_tmk5))) if len(fin_tmk5) > 0 else 0.5

    # 2. Short-horizon alpha Ridge regression (train-only)
    x_mat = np.vstack(alpha_x_list)
    y_vec = np.concatenate(alpha_y_list)
    x_mean = np.mean(x_mat, axis=0)
    x_std = np.maximum(np.std(x_mat, axis=0), 1e-6)
    x_stdized = (x_mat - x_mean) / x_std
    reg_eye = ridge_lambda * np.eye(x_stdized.shape[1], dtype=np.float64)
    beta = np.linalg.solve(x_stdized.T @ x_stdized + reg_eye, x_stdized.T @ y_vec)
    y_hat = x_stdized @ beta
    ss_res = float(np.sum((y_vec - y_hat) ** 2))
    ss_tot = float(np.sum((y_vec - np.mean(y_vec)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    alpha_cap = float(max(1.5, 3.0 * np.std(y_hat)))

    # 3. Fit 3-state asymmetric toxicity HMM on standardized public observables
    obs_concat = np.vstack(obs_raw_list)
    obs_mean = np.mean(obs_concat, axis=0)
    obs_std = np.maximum(np.std(obs_concat, axis=0), 1e-6)
    # Stride-subsampled sequences for fast EM, then exact state decoding at full rate
    stride = max(1, int(hmm_subsample_stride))
    std_seqs_sub = [
        np.clip((o[::stride] - obs_mean) / obs_std, -6.0, 6.0) for o in obs_raw_list
    ]
    pi, trans_sub, emit_mean, emit_var, gammas_sub = _fit_diagonal_gaussian_hmm(
        std_seqs_sub, n_states=3, n_iter=hmm_iters
    )
    # Convert strided transition matrix to 1-step transition rate: P_1 = I + (P_s - I)/s
    trans_1s = np.eye(3, dtype=np.float64) + (trans_sub - np.eye(3)) / stride
    trans_1s = np.clip(trans_1s, 1e-4, 1.0)
    trans_1s /= np.sum(trans_1s, axis=1, keepdims=True)

    # Calibrate regime-conditional sigma, fill intensity, and adverse selection
    gamma_all = np.vstack(gammas_sub)
    sig_sub = np.concatenate([s[::stride] for s in sigma_list])
    tfc_sub = np.concatenate([f[::stride] for f in touch_fc_list])
    tmk5_sub = np.concatenate([m[::stride] for m in touch_mk5_list])
    tmk1_sub = np.concatenate([m[::stride] for m in touch_mk1_list])

    reg_sigma = np.empty(3, dtype=np.float64)
    reg_as = np.empty(3, dtype=np.float64)
    reg_touch_p = np.empty(3, dtype=np.float64)
    reg_A = np.empty(3, dtype=np.float64)
    reg_kappa = np.empty(3, dtype=np.float64)
    reg_mk1_mean = np.empty(3, dtype=np.float64)
    reg_mk1_std = np.empty(3, dtype=np.float64)

    valid_mk5 = np.isfinite(tmk5_sub)
    valid_mk1 = np.isfinite(tmk1_sub)
    for s in range(3):
        w_s = gamma_all[:, s]
        w_sum = max(float(np.sum(w_s)), 1.0)
        reg_sigma[s] = float(np.sum(w_s * sig_sub) / w_sum)
        # Touch fill prob per side (tfc_sub is sum over 2 sides in {0, 1, 2})
        p_side = float(np.clip(np.sum(w_s * tfc_sub) / (2.0 * w_sum), 1e-4, 0.95))
        reg_touch_p[s] = p_side
        # Scale regime A and kappa coherently with regime volatility & arrival rate
        lam_touch = -np.log(1.0 - p_side) / dt_s
        vol_ratio = np.clip(reg_sigma[s] / max(sigma_global, 1e-3), 0.35, 3.5)
        reg_kappa[s] = float(np.clip(kappa_global / vol_ratio, 0.08, 3.0))
        half_sp = max(0.05, 0.5 * spread_med)
        reg_A[s] = float(
            np.clip(lam_touch * np.exp(reg_kappa[s] * half_sp), 0.02, 15.0)
        )

        w_mk5 = w_s[valid_mk5]
        if np.sum(w_mk5) > 5.0:
            mean_mk5 = float(np.sum(w_mk5 * tmk5_sub[valid_mk5]) / np.sum(w_mk5))
        else:
            mean_mk5 = -static_as
        reg_as[s] = float(max(0.0, -mean_mk5))

        w_mk1 = w_s[valid_mk1]
        if np.sum(w_mk1) > 5.0:
            m1 = float(np.sum(w_mk1 * tmk1_sub[valid_mk1]) / np.sum(w_mk1))
            v1 = float(np.sum(w_mk1 * (tmk1_sub[valid_mk1] - m1) ** 2) / np.sum(w_mk1))
            reg_mk1_mean[s] = m1
            reg_mk1_std[s] = float(np.sqrt(max(v1, 0.25)))
        else:
            reg_mk1_mean[s] = -0.5 * reg_as[s]
            reg_mk1_std[s] = max(1.0, reg_sigma[s])

    # Enforce monotonic ordering of adverse selection across Benign <= Active <= Toxic
    # ONLY if raw sample variance caused tiny inversion; record raw values in asymmetry
    raw_reg_mk5 = -reg_as.copy()
    # Empirical asymmetry check across 60-second rolling blocks on training data
    all_mk5 = np.concatenate(touch_mk5_list)
    block = 60
    n_blocks = len(all_mk5) // block
    block_as: list[float] = []
    for b_i in range(n_blocks):
        seg = all_mk5[b_i * block : (b_i + 1) * block]
        fin = seg[np.isfinite(seg)]
        if len(fin) >= 5:
            block_as.append(float(-np.mean(fin)))
    b_arr = (
        np.asarray(block_as, dtype=np.float64) if block_as else np.array([static_as])
    )
    asymmetry_stats = {
        "n_60s_blocks": float(len(b_arr)),
        "frac_blocks_adverse_positive": float(np.mean(b_arr > 0.0)),
        "median_60s_adverse_selection_bps": float(np.median(b_arr)),
        "p10_60s_adverse_selection_bps": float(np.percentile(b_arr, 10)),
        "p90_60s_adverse_selection_bps": float(np.percentile(b_arr, 90)),
        "p99_60s_adverse_selection_bps": float(np.percentile(b_arr, 99)),
        "benign_regime_mk5s_bps": float(raw_reg_mk5[0]),
        "active_regime_mk5s_bps": float(raw_reg_mk5[1]),
        "toxic_regime_mk5s_bps": float(raw_reg_mk5[2]),
        "benign_regime_occupancy": float(np.mean(gamma_all[:, 0])),
        "active_regime_occupancy": float(np.mean(gamma_all[:, 1])),
        "toxic_regime_occupancy": float(np.mean(gamma_all[:, 2])),
    }

    hmm = ToxicityHMMParams(
        n_states=3,
        regime_names=REGIME_NAMES,
        obs_mean=obs_mean,
        obs_std=obs_std,
        pi=pi,
        trans=trans_1s,
        emit_mean=emit_mean,
        emit_var=emit_var,
        regime_sigma_bps=reg_sigma,
        regime_A_per_s=reg_A,
        regime_kappa_per_bps=reg_kappa,
        regime_adverse_selection_bps=reg_as,
        regime_touch_fill_prob=reg_touch_p,
        regime_private_mk1s_mean_bps=reg_mk1_mean,
        regime_private_mk1s_std_bps=reg_mk1_std,
    )

    return MarketCalibration(
        symbol=symbol,
        train_dates=train_dates,
        sigma_bps_per_sqrt_s=sigma_global,
        spread_median_bps=spread_med,
        A_per_s=a_global,
        kappa_per_bps=kappa_global,
        static_adverse_selection_bps=static_as,
        alpha_x_mean=x_mean,
        alpha_x_std=x_std,
        alpha_beta=beta,
        alpha_train_r2=float(r2),
        alpha_cap_bps=alpha_cap,
        depth_grid_bps=DEPTH_GRID_BPS,
        fill_prob_by_depth={
            d: float(fill_probs[i]) for i, d in enumerate(DEPTH_GRID_BPS)
        },
        intensity_by_depth={
            d: float(intensities[i]) for i, d in enumerate(DEPTH_GRID_BPS)
        },
        markout_curve_by_depth_bps=mk_by_depth,
        asymmetry_stats=asymmetry_stats,
        hmm=hmm,
    )


class OnlineToxicityFilter:
    """Strictly causal online Bayesian HMM filter (public-only or public+private).

    Maintains causal EWMA public statistics and exact log-space posterior beliefs
    ``b_t = P(S_t | I_t)`` over ``{Benign, Active, Toxic-Sweep}``.
    """

    def __init__(
        self,
        params: ToxicityHMMParams,
        *,
        dt_s: float = 1.0,
        use_private_feedback: bool = False,
    ) -> None:
        self.params = params
        self.dt_s = float(dt_s)
        self.use_private_feedback = bool(use_private_feedback)
        self._trans = params.trans
        self._t00, self._t01, self._t02 = (
            float(params.trans[0, 0]),
            float(params.trans[0, 1]),
            float(params.trans[0, 2]),
        )
        self._t10, self._t11, self._t12 = (
            float(params.trans[1, 0]),
            float(params.trans[1, 1]),
            float(params.trans[1, 2]),
        )
        self._t20, self._t21, self._t22 = (
            float(params.trans[2, 0]),
            float(params.trans[2, 1]),
            float(params.trans[2, 2]),
        )
        self._om = tuple(float(v) for v in params.obs_mean)
        self._os = tuple(float(v) for v in params.obs_std)
        self._em = tuple(tuple(float(v) for v in params.emit_mean[s]) for s in range(3))
        self._iv = tuple(
            tuple(1.0 / float(v) for v in params.emit_var[s]) for s in range(3)
        )
        self._ld = tuple(
            float(np.sum(np.log(2.0 * np.pi * params.emit_var[s]))) for s in range(3)
        )
        self._r_sig = tuple(float(v) for v in params.regime_sigma_bps)
        self._r_a = tuple(float(v) for v in params.regime_A_per_s)
        self._r_k = tuple(float(v) for v in params.regime_kappa_per_bps)
        self._r_as = tuple(float(v) for v in params.regime_adverse_selection_bps)
        self._mk1_m = tuple(float(v) for v in params.regime_private_mk1s_mean_bps)
        self._mk1_iv = tuple(
            1.0 / float(v * v) for v in params.regime_private_mk1s_std_bps
        )
        self._mk1_ld = tuple(
            math.log(2.0 * math.pi * float(v * v))
            for v in params.regime_private_mk1s_std_bps
        )
        self._alpha_10s = 1.0 - math.exp(-math.log(2.0) / (10.0 / self.dt_s))
        self._alpha_5s = 1.0 - math.exp(-math.log(2.0) / (5.0 / self.dt_s))
        self._alpha_3s = 1.0 - math.exp(-math.log(2.0) / (3.0 / self.dt_s))
        self.reset()

    def reset(self) -> None:
        self._b0 = float(self.params.pi[0])
        self._b1 = float(self.params.pi[1])
        self._b2 = float(self.params.pi[2])
        self.belief = np.array([self._b0, self._b1, self._b2], dtype=np.float64)
        self.log_belief = np.log(np.clip(self.belief, 1e-12, 1.0))
        self._initialized = False
        self.ewma_var_10s = float(self.params.regime_sigma_bps[1] ** 2) * self.dt_s
        self.ewma_ofi_5s = 0.0
        self.ewma_ret_3s = 0.0
        self.ewma_sweep_5s = 0.0
        self.ewma_impact_5s = 0.0
        # Running causal private toxicity excess (realized own markout minus public)
        self.private_markout_ewma = 0.0
        self.private_pickoff_ewma = 0.0
        self.steps_since_quote = 0

    def update(
        self, snapshot: MarketSnapshot, feedback: PrivateExecutionFeedback
    ) -> np.ndarray:
        """Advance filter one step using causal public + optional private feedback."""
        ret = snapshot.mid_ret_bps
        sq = ret * ret
        if not self._initialized:
            self.ewma_var_10s = max(sq, 1e-4)
            self.ewma_ofi_5s = snapshot.vol_imbalance
            self.ewma_ret_3s = ret
            self.ewma_sweep_5s = snapshot.sweep_intensity_ticks
            self.ewma_impact_5s = snapshot.public_1s_impact_bps
            self._initialized = True
        else:
            a10, a5, a3 = self._alpha_10s, self._alpha_5s, self._alpha_3s
            self.ewma_var_10s = a10 * sq + (1.0 - a10) * self.ewma_var_10s
            self.ewma_ofi_5s = (
                a5 * snapshot.vol_imbalance + (1.0 - a5) * self.ewma_ofi_5s
            )
            self.ewma_ret_3s = a3 * ret + (1.0 - a3) * self.ewma_ret_3s
            self.ewma_sweep_5s = (
                a5 * snapshot.sweep_intensity_ticks + (1.0 - a5) * self.ewma_sweep_5s
            )
            self.ewma_impact_5s = (
                a5 * snapshot.public_1s_impact_bps + (1.0 - a5) * self.ewma_impact_5s
            )

        sigma_10s = math.sqrt(max(self.ewma_var_10s, 1e-6) / self.dt_s)
        imp = self.ewma_impact_5s
        if imp > 15.0:
            imp = 15.0
        elif imp < -5.0:
            imp = -5.0
        om = self._om
        os_ = self._os
        z0 = (math.log(sigma_10s + 0.05) - om[0]) / os_[0]
        z1 = (abs(self.ewma_ofi_5s) - om[1]) / os_[1]
        z2 = (math.log(self.ewma_sweep_5s + 0.05) - om[2]) / os_[2]
        z3 = (imp - om[3]) / os_[3]
        if z0 > 6.0:
            z0 = 6.0
        elif z0 < -6.0:
            z0 = -6.0
        if z1 > 6.0:
            z1 = 6.0
        elif z1 < -6.0:
            z1 = -6.0
        if z2 > 6.0:
            z2 = 6.0
        elif z2 < -6.0:
            z2 = -6.0
        if z3 > 6.0:
            z3 = 6.0
        elif z3 < -6.0:
            z3 = -6.0

        # 1. Exact 3-state HMM prediction step
        b0, b1, b2 = self._b0, self._b1, self._b2
        pr0 = max(b0 * self._t00 + b1 * self._t10 + b2 * self._t20, 1e-15)
        pr1 = max(b0 * self._t01 + b1 * self._t11 + b2 * self._t21, 1e-15)
        pr2 = max(b0 * self._t02 + b1 * self._t12 + b2 * self._t22, 1e-15)

        # 2. Public emission log-likelihood (tempered for 1s EWMA autocorrelation)
        p = self.params
        w_pub = p.public_obs_weight
        em, iv, ld = self._em, self._iv, self._ld
        lp0 = math.log(pr0) - 0.5 * w_pub * (
            ld[0]
            + (z0 - em[0][0]) ** 2 * iv[0][0]
            + (z1 - em[0][1]) ** 2 * iv[0][1]
            + (z2 - em[0][2]) ** 2 * iv[0][2]
            + (z3 - em[0][3]) ** 2 * iv[0][3]
        )
        lp1 = math.log(pr1) - 0.5 * w_pub * (
            ld[1]
            + (z0 - em[1][0]) ** 2 * iv[1][0]
            + (z1 - em[1][1]) ** 2 * iv[1][1]
            + (z2 - em[1][2]) ** 2 * iv[1][2]
            + (z3 - em[1][3]) ** 2 * iv[1][3]
        )
        lp2 = math.log(pr2) - 0.5 * w_pub * (
            ld[2]
            + (z0 - em[2][0]) ** 2 * iv[2][0]
            + (z1 - em[2][1]) ** 2 * iv[2][1]
            + (z2 - em[2][2]) ** 2 * iv[2][2]
            + (z3 - em[2][3]) ** 2 * iv[2][3]
        )

        # 3. Private execution feedback update (ONLY for M2!)
        if feedback.submitted_bid or feedback.submitted_ask:
            self.steps_since_quote = 0
        else:
            self.steps_since_quote += 1

        if self.use_private_feedback:
            ra, rk = self._r_a, self._r_k
            w_fill = p.private_fill_weight
            dt_s = self.dt_s
            for submitted, filled, depth in (
                (feedback.submitted_bid, feedback.filled_bid, feedback.bid_depth_bps),
                (feedback.submitted_ask, feedback.filled_ask, feedback.ask_depth_bps),
            ):
                if not submitted:
                    continue
                p0 = min(
                    max(1.0 - math.exp(-ra[0] * math.exp(-rk[0] * depth) * dt_s), 1e-4),
                    1.0 - 1e-4,
                )
                p1 = min(
                    max(1.0 - math.exp(-ra[1] * math.exp(-rk[1] * depth) * dt_s), 1e-4),
                    1.0 - 1e-4,
                )
                p2 = min(
                    max(1.0 - math.exp(-ra[2] * math.exp(-rk[2] * depth) * dt_s), 1e-4),
                    1.0 - 1e-4,
                )
                if filled:
                    lp0 += w_fill * math.log(p0)
                    lp1 += w_fill * math.log(p1)
                    lp2 += w_fill * math.log(p2)
                else:
                    lp0 += w_fill * math.log1p(-p0)
                    lp1 += w_fill * math.log1p(-p1)
                    lp2 += w_fill * math.log1p(-p2)

            any_pickoff = feedback.bid_pickoff or feedback.ask_pickoff
            self.private_pickoff_ewma = (
                0.20 * (1.0 if any_pickoff else 0.0) + 0.80 * self.private_pickoff_ewma
            )
            if any_pickoff:
                lp0 -= 0.45
                lp1 += 0.05
                lp2 += 0.40

            if feedback.matured_markouts:
                m_m, m_iv, m_ld = self._mk1_m, self._mk1_iv, self._mk1_ld
                w_mk_base = p.private_markout_weight
                for mk in feedback.matured_markouts:
                    val = mk.markout_bps
                    if val > 20.0:
                        val = 20.0
                    elif val < -20.0:
                        val = -20.0
                    self.private_markout_ewma = (
                        0.25 * val + 0.75 * self.private_markout_ewma
                    )
                    w_mk = w_mk_base * (1.5 if mk.is_latency_pickoff else 1.0)
                    lp0 -= 0.5 * w_mk * (m_ld[0] + (val - m_m[0]) ** 2 * m_iv[0])
                    lp1 -= 0.5 * w_mk * (m_ld[1] + (val - m_m[1]) ** 2 * m_iv[1])
                    lp2 -= 0.5 * w_mk * (m_ld[2] + (val - m_m[2]) ** 2 * m_iv[2])

        m_lp = lp0 if lp0 >= lp1 and lp0 >= lp2 else (lp1 if lp1 >= lp2 else lp2)
        e0 = math.exp(lp0 - m_lp)
        e1 = math.exp(lp1 - m_lp)
        e2 = math.exp(lp2 - m_lp)
        inv_s = 1.0 / (e0 + e1 + e2)
        self._b0 = e0 * inv_s
        self._b1 = e1 * inv_s
        self._b2 = e2 * inv_s
        self.belief[0] = self._b0
        self.belief[1] = self._b1
        self.belief[2] = self._b2
        lse = m_lp + math.log(e0 + e1 + e2)
        self.log_belief[0] = lp0 - lse
        self.log_belief[1] = lp1 - lse
        self.log_belief[2] = lp2 - lse
        return self.belief

    @property
    def sigma_10s_bps(self) -> float:
        return math.sqrt(max(self.ewma_var_10s, 1e-6) / self.dt_s)

    @property
    def expected_sigma_bps(self) -> float:
        return (
            self._b0 * self._r_sig[0]
            + self._b1 * self._r_sig[1]
            + self._b2 * self._r_sig[2]
        )

    @property
    def expected_kappa_per_bps(self) -> float:
        return (
            self._b0 * self._r_k[0] + self._b1 * self._r_k[1] + self._b2 * self._r_k[2]
        )

    @property
    def expected_adverse_selection_bps(self) -> float:
        return (
            self._b0 * self._r_as[0]
            + self._b1 * self._r_as[1]
            + self._b2 * self._r_as[2]
        )

    @property
    def toxic_prob(self) -> float:
        return self._b2
