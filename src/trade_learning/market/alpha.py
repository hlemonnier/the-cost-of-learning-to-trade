"""Strictly causal microstructure alpha suite: cross-asset lead-lag, OFI, and Hawkes.

Implements institutional-grade, zero-lookahead short-horizon alpha signals aligned
strictly to decision timestamps ``t_k``:
  1. Multi-horizon Cont-Kukanov-Stoikov (2014) L1 Order Flow Imbalance (OFI)
     computed directly from tick-by-tick BBO quote updates across ``(1s, 3s, 10s)``.
  2. Multi-horizon signed aggressor trade volume imbalance and causal mid-returns
     across ``(1s, 3s, 10s)``.
  3. Exact bivariate marked Hawkes self-excitation intensity
     ``(lambda_buy, lambda_sell)`` on millisecond trade arrivals with exponential
     decay kernels (fast ``1s`` sweep bursts and medium ``5s`` flow clustering),
     normalized using frozen training-split trade size scales.
  4. Strictly causal cross-asset lead-lag alignment (``BTCUSDT -> ETHUSDT/SOLUSDT``)
     enforcing ``btc_ts <= target_ts`` at every decision step (zeroing values prior
     to the first BTC quote so sub-second boundary leakage is impossible).
  5. Train-only Ridge regression fitting with frozen normalization, ablation
     sub-models, and standalone predictive Information Coefficient (IC) evaluation
     with daily-clustered Newey-West HAC t-statistics across 1s, 5s, and 15s
     forward horizons.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import t as student_t

from .calibration import MarketCalibration, compute_causal_feature_streams
from .data import DayTape
from .metrics import newey_west_mean_var
from .replay import ReplayIndex

ALPHA_HORIZONS_MS: tuple[int, ...] = (1_000, 3_000, 10_000)
IC_EVAL_HORIZONS_MS: tuple[int, ...] = (1_000, 5_000, 15_000)

OWN_FEATURE_NAMES: tuple[str, ...] = (
    "own_l1_imbal",
    "own_micro_skew_bps",
    "own_ofi_1s",
    "own_ofi_3s",
    "own_ofi_10s",
    "own_trade_imb_1s",
    "own_trade_imb_3s",
    "own_trade_imb_10s",
    "own_hawkes_imb_1s",
    "own_hawkes_imb_5s",
    "own_ret_1s_bps",
    "own_ret_3s_bps",
    "own_ret_10s_bps",
)

BTC_LEADLAG_FEATURE_NAMES: tuple[str, ...] = (
    "btc_ret_1s_bps",
    "btc_ret_3s_bps",
    "btc_ret_10s_bps",
    "btc_ofi_1s",
    "btc_ofi_3s",
    "btc_ofi_10s",
    "btc_trade_imb_1s",
    "btc_trade_imb_3s",
    "btc_trade_imb_10s",
    "btc_l1_imbal",
    "btc_hawkes_imb_1s",
)


def compute_cks_ofi(
    tape: DayTape,
    decision_ts: np.ndarray,
    horizons_ms: tuple[int, ...] = ALPHA_HORIZONS_MS,
) -> dict[int, np.ndarray]:
    """Strictly causal normalized Cont-Kukanov-Stoikov L1 OFI over ``(t_k - H, t_k]``.

    Every element at index ``k`` uses exclusively quotes with
    ``tape.quote_ts_ms <= decision_ts[k]``.
    """
    q_ts = tape.quote_ts_ms
    bp = tape.bid_px
    bq = tape.bid_qty
    ap = tape.ask_px
    aq = tape.ask_qty
    nq = len(q_ts)

    e_b = np.zeros(nq, dtype=np.float64)
    e_a = np.zeros(nq, dtype=np.float64)
    if nq > 1:
        e_b[1:] = np.where(bp[1:] >= bp[:-1], bq[1:], 0.0) - np.where(
            bp[1:] <= bp[:-1], bq[:-1], 0.0
        )
        e_a[1:] = np.where(ap[1:] <= ap[:-1], aq[1:], 0.0) - np.where(
            ap[1:] >= ap[:-1], aq[:-1], 0.0
        )
    ofi_ev = e_b - e_a
    abs_ev = np.abs(e_b) + np.abs(e_a)

    cs_ofi = np.zeros(nq + 1, dtype=np.float64)
    cs_abs = np.zeros(nq + 1, dtype=np.float64)
    if nq > 0:
        np.cumsum(ofi_ev, out=cs_ofi[1:])
        np.cumsum(abs_ev, out=cs_abs[1:])

    end_idx = np.searchsorted(q_ts, decision_ts, side="right")
    out: dict[int, np.ndarray] = {}
    for h in horizons_ms:
        start_idx = np.searchsorted(q_ts, decision_ts - int(h), side="right")
        num = cs_ofi[end_idx] - cs_ofi[start_idx]
        den = cs_abs[end_idx] - cs_abs[start_idx]
        safe_den = np.where(den > 1e-12, den, 1.0)
        out[int(h)] = np.where(den > 1e-12, np.clip(num / safe_den, -1.0, 1.0), 0.0)
    return out


def compute_trade_imbalance_horizons(
    tape: DayTape,
    decision_ts: np.ndarray,
    horizons_ms: tuple[int, ...] = ALPHA_HORIZONS_MS,
) -> dict[int, np.ndarray]:
    """Strictly causal signed trade volume imbalance over ``(t_k - H, t_k]``.

    Uses exclusively trades with ``tape.trade_ts_ms <= decision_ts[k]``.
    """
    t_ts = tape.trade_ts_ms
    t_qty = tape.trade_qty
    t_side = tape.trade_side
    nt = len(t_ts)

    cs_buy = np.zeros(nt + 1, dtype=np.float64)
    cs_sell = np.zeros(nt + 1, dtype=np.float64)
    if nt > 0:
        np.cumsum(np.where(t_side == 1, t_qty, 0.0), out=cs_buy[1:])
        np.cumsum(np.where(t_side == -1, t_qty, 0.0), out=cs_sell[1:])

    end_idx = np.searchsorted(t_ts, decision_ts, side="right")
    out: dict[int, np.ndarray] = {}
    for h in horizons_ms:
        start_idx = np.searchsorted(t_ts, decision_ts - int(h), side="right")
        b_vol = cs_buy[end_idx] - cs_buy[start_idx]
        s_vol = cs_sell[end_idx] - cs_sell[start_idx]
        tot = b_vol + s_vol
        safe_tot = np.where(tot > 1e-12, tot, 1.0)
        out[int(h)] = np.where(tot > 1e-12, (b_vol - s_vol) / safe_tot, 0.0)
    return out


def compute_mid_return_horizons(
    tape: DayTape,
    decision_ts: np.ndarray,
    horizons_ms: tuple[int, ...] = ALPHA_HORIZONS_MS,
    *,
    clip_bps: float = 40.0,
) -> dict[int, np.ndarray]:
    """Strictly causal midpoint returns in bps over ``[t_k - H, t_k]``.

    Enforces ``quote_ts_ms <= decision_ts[k]``; returns ``0.0`` whenever no quote
    exists at or before ``decision_ts[k]`` or ``decision_ts[k] - H``.
    """
    q_ts = tape.quote_ts_ms
    mid = tape.mid_px
    end_pos = np.searchsorted(q_ts, decision_ts, side="right") - 1
    end_valid = end_pos >= 0
    end_safe = np.clip(end_pos, 0, len(mid) - 1)
    mid_now = mid[end_safe]

    out: dict[int, np.ndarray] = {}
    for h in horizons_ms:
        prev_pos = np.searchsorted(q_ts, decision_ts - int(h), side="right") - 1
        valid = end_valid & (prev_pos >= 0)
        prev_safe = np.clip(prev_pos, 0, len(mid) - 1)
        mid_prev = mid[prev_safe]
        raw = np.where(valid, 1e4 * (mid_now - mid_prev) / np.maximum(mid_prev, 1e-12), 0.0)
        out[int(h)] = np.clip(raw, -clip_bps, clip_bps)
    return out


def compute_hawkes_intensity(
    tape: DayTape,
    decision_ts: np.ndarray,
    *,
    tau_ms: float = 1_000.0,
    qty_scale: float = 1.0,
    prior_count: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact strictly causal bivariate exponential Hawkes intensity at ``decision_ts``.

    Maintains recursive buy and sell self-excitation intensities:
      ``lambda_s(t) = sum_{t_j <= t, side_j == s} log(1 + q_j / qty_scale) * exp(-(t - t_j)/tau_ms)``
    where ``qty_scale`` MUST be frozen on training data (never estimated from OOS).

    Returns ``(lambda_buy, lambda_sell, hawkes_imbalance, hawkes_burst)``.
    """
    if tau_ms <= 0.0:
        raise ValueError("tau_ms must be > 0")
    scale = max(float(qty_scale), 1e-12)
    prior = max(float(prior_count), 1e-6)
    inv_tau = 1.0 / float(tau_ms)

    n_dec = len(decision_ts)
    lam_b = np.zeros(n_dec, dtype=np.float64)
    lam_s = np.zeros(n_dec, dtype=np.float64)
    if n_dec == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty, empty

    t_ts = tape.trade_ts_ms
    nt = len(t_ts)
    if nt == 0:
        imbal = np.zeros(n_dec, dtype=np.float64)
        burst = np.zeros(n_dec, dtype=np.float64)
        return lam_b, lam_s, imbal, burst

    t_ts_l: list[int] = t_ts.tolist()
    t_side_l: list[int] = tape.trade_side.tolist()
    marks_l: list[float] = np.log1p(tape.trade_qty / scale).tolist()
    dec_l: list[int] = decision_ts.tolist()

    lb = 0.0
    ls = 0.0
    last_t = min(dec_l[0], t_ts_l[0])
    j = 0
    exp_fn = math.exp

    for k in range(n_dec):
        tk = dec_l[k]
        while j < nt and t_ts_l[j] <= tk:
            tj = t_ts_l[j]
            dt = tj - last_t
            if dt > 0:
                if dt * inv_tau > 40.0:
                    lb = 0.0
                    ls = 0.0
                else:
                    dec = exp_fn(-dt * inv_tau)
                    lb *= dec
                    ls *= dec
                last_t = tj
            if t_side_l[j] > 0:
                lb += marks_l[j]
            else:
                ls += marks_l[j]
            j += 1
        dt = tk - last_t
        if dt > 0:
            if dt * inv_tau > 40.0:
                lb = 0.0
                ls = 0.0
            else:
                dec = exp_fn(-dt * inv_tau)
                lb *= dec
                ls *= dec
            last_t = tk
        lam_b[k] = lb
        lam_s[k] = ls

    tot = lam_b + lam_s
    imbal = (lam_b - lam_s) / (tot + prior)
    burst = np.log1p(tot)
    return lam_b, lam_s, imbal, burst


def compute_cross_asset_btc_features(
    btc_tape: DayTape,
    target_decision_ts: np.ndarray,
    *,
    btc_qty_scale: float,
    horizons_ms: tuple[int, ...] = ALPHA_HORIZONS_MS,
) -> dict[str, np.ndarray]:
    """Strictly causal cross-asset BTC features aligned by ``btc_ts <= target_ts``.

    Every timestamp prior to ``btc_tape.quote_ts_ms[0]`` is explicitly zeroed so
    no future BTC quote can ever leak across tape start boundaries.
    """
    n_dec = len(target_decision_ts)
    q_ts = btc_tape.quote_ts_ms
    raw_pos = np.searchsorted(q_ts, target_decision_ts, side="right") - 1
    valid = raw_pos >= 0
    safe_pos = np.clip(raw_pos, 0, len(q_ts) - 1)

    bq = btc_tape.bid_qty[safe_pos]
    aq = btc_tape.ask_qty[safe_pos]
    denom = bq + aq
    l1_imb = np.where(
        valid & (denom > 0.0),
        (bq - aq) / np.where(denom > 0.0, denom, 1.0),
        0.0,
    )

    rets = compute_mid_return_horizons(
        btc_tape, target_decision_ts, horizons_ms, clip_bps=50.0
    )
    ofis = compute_cks_ofi(btc_tape, target_decision_ts, horizons_ms)
    tr_imbs = compute_trade_imbalance_horizons(btc_tape, target_decision_ts, horizons_ms)
    _, _, h_imb_1s, h_burst_1s = compute_hawkes_intensity(
        btc_tape, target_decision_ts, tau_ms=1_000.0, qty_scale=btc_qty_scale
    )

    # Guard against boundary where n_dec == 0
    if n_dec == 0:
        z = np.zeros(0, dtype=np.float64)
        return {
            "btc_ret_1s_bps": z,
            "btc_ret_3s_bps": z,
            "btc_ret_10s_bps": z,
            "btc_ofi_1s": z,
            "btc_ofi_3s": z,
            "btc_ofi_10s": z,
            "btc_trade_imb_1s": z,
            "btc_trade_imb_3s": z,
            "btc_trade_imb_10s": z,
            "btc_l1_imbal": z,
            "btc_hawkes_imb_1s": z,
            "btc_hawkes_burst_1s": z,
        }

    return {
        "btc_ret_1s_bps": rets[horizons_ms[0]],
        "btc_ret_3s_bps": rets[horizons_ms[1]],
        "btc_ret_10s_bps": rets[horizons_ms[2]],
        "btc_ofi_1s": ofis[horizons_ms[0]],
        "btc_ofi_3s": ofis[horizons_ms[1]],
        "btc_ofi_10s": ofis[horizons_ms[2]],
        "btc_trade_imb_1s": tr_imbs[horizons_ms[0]],
        "btc_trade_imb_3s": tr_imbs[horizons_ms[1]],
        "btc_trade_imb_10s": tr_imbs[horizons_ms[2]],
        "btc_l1_imbal": l1_imb,
        "btc_hawkes_imb_1s": h_imb_1s,
        "btc_hawkes_burst_1s": h_burst_1s,
    }


@dataclass(frozen=True)
class AlphaFeatureBundle:
    """Strictly causal per-step microstructure feature arrays for one day."""

    symbol: str
    date: str
    decision_ts: np.ndarray
    feature_names: tuple[str, ...]
    feature_matrix: np.ndarray
    own_hawkes_buy_1s: np.ndarray
    own_hawkes_sell_1s: np.ndarray
    own_hawkes_imb_1s: np.ndarray
    own_hawkes_burst_1s: np.ndarray
    own_hawkes_imb_5s: np.ndarray
    own_hawkes_burst_5s: np.ndarray
    btc_hawkes_imb_1s: np.ndarray
    btc_hawkes_burst_1s: np.ndarray
    legacy_alpha_x: np.ndarray


def build_causal_alpha_features(
    index: ReplayIndex,
    *,
    own_qty_scale: float,
    btc_tape: DayTape | None = None,
    btc_qty_scale: float = 1.0,
    include_cross_asset_btc: bool = False,
    horizons_ms: tuple[int, ...] = ALPHA_HORIZONS_MS,
) -> AlphaFeatureBundle:
    """Build strictly causal own-asset (+ optional BTC lead-lag) features."""
    ts = index.decision_ts
    tape = index.tape

    own_ofi = compute_cks_ofi(tape, ts, horizons_ms)
    own_tr_imb = compute_trade_imbalance_horizons(tape, ts, horizons_ms)
    own_ret = compute_mid_return_horizons(tape, ts, horizons_ms, clip_bps=40.0)
    lb1, ls1, h_imb_1s, h_burst_1s = compute_hawkes_intensity(
        tape, ts, tau_ms=1_000.0, qty_scale=own_qty_scale
    )
    _, _, h_imb_5s, h_burst_5s = compute_hawkes_intensity(
        tape, ts, tau_ms=5_000.0, qty_scale=own_qty_scale
    )

    own_cols = [
        index.l1_imbalance,
        np.clip(index.microprice_skew_bps, -5.0, 5.0),
        own_ofi[horizons_ms[0]],
        own_ofi[horizons_ms[1]],
        own_ofi[horizons_ms[2]],
        own_tr_imb[horizons_ms[0]],
        own_tr_imb[horizons_ms[1]],
        own_tr_imb[horizons_ms[2]],
        h_imb_1s,
        h_imb_5s,
        own_ret[horizons_ms[0]],
        own_ret[horizons_ms[1]],
        own_ret[horizons_ms[2]],
    ]

    legacy_feats = compute_causal_feature_streams(index)["alpha_x"]

    if include_cross_asset_btc:
        if btc_tape is None:
            raise ValueError(
                f"btc_tape is required when include_cross_asset_btc=True ({tape.symbol})"
            )
        btc_f = compute_cross_asset_btc_features(
            btc_tape, ts, btc_qty_scale=btc_qty_scale, horizons_ms=horizons_ms
        )
        btc_cols = [btc_f[name] for name in BTC_LEADLAG_FEATURE_NAMES]
        mat = np.column_stack(own_cols + btc_cols)
        names = OWN_FEATURE_NAMES + BTC_LEADLAG_FEATURE_NAMES
        btc_h_imb = btc_f["btc_hawkes_imb_1s"]
        btc_h_burst = btc_f["btc_hawkes_burst_1s"]
    else:
        mat = np.column_stack(own_cols)
        names = OWN_FEATURE_NAMES
        btc_h_imb = np.zeros(len(ts), dtype=np.float64)
        btc_h_burst = np.zeros(len(ts), dtype=np.float64)

    return AlphaFeatureBundle(
        symbol=tape.symbol,
        date=tape.date,
        decision_ts=ts,
        feature_names=names,
        feature_matrix=mat,
        own_hawkes_buy_1s=lb1,
        own_hawkes_sell_1s=ls1,
        own_hawkes_imb_1s=h_imb_1s,
        own_hawkes_burst_1s=h_burst_1s,
        own_hawkes_imb_5s=h_imb_5s,
        own_hawkes_burst_5s=h_burst_5s,
        btc_hawkes_imb_1s=btc_h_imb,
        btc_hawkes_burst_1s=btc_h_burst,
        legacy_alpha_x=legacy_feats,
    )


@dataclass(frozen=True)
class LinearAlphaHead:
    """Frozen train-fitted standardized Ridge linear predictor."""

    name: str
    feature_indices: tuple[int, ...]
    feature_names: tuple[str, ...]
    x_mean: np.ndarray
    x_std: np.ndarray
    beta: np.ndarray
    pred_train_std_bps: float
    alpha_cap_bps: float
    train_r2: float

    def predict_matrix(self, feature_matrix: np.ndarray) -> np.ndarray:
        """Predict strictly causal alpha in bps from a full feature matrix."""
        sub = feature_matrix[:, self.feature_indices]
        z = (sub - self.x_mean) / self.x_std
        pred = z @ self.beta
        return np.clip(pred, -self.alpha_cap_bps, self.alpha_cap_bps)


@dataclass(frozen=True)
class DayAlphaSignals:
    """Precomputed strictly causal per-step signals fed to M3 and M4 strategies."""

    symbol: str
    date: str
    decision_ts: np.ndarray
    alpha_bps: np.ndarray
    alpha_z: np.ndarray
    own_alpha_bps: np.ndarray
    btc_lead_bps: np.ndarray
    extra_alpha_bps: np.ndarray
    hawkes_imb_1s: np.ndarray
    hawkes_imb_5s: np.ndarray
    hawkes_burst_z: np.ndarray
    btc_burst_z: np.ndarray
    directional_sweep_score: np.ndarray


@dataclass(frozen=True)
class MicrostructureAlphaModel:
    """Strictly train-fitted causal microstructure alpha & Hawkes burst model."""

    symbol: str
    train_dates: tuple[str, ...]
    use_cross_asset_btc: bool
    horizons_ms: tuple[int, ...]
    target_horizon_s: float
    ridge_lambda: float
    own_qty_scale: float
    btc_qty_scale: float
    own_burst_mean: float
    own_burst_std: float
    btc_burst_mean: float
    btc_burst_std: float
    feature_names: tuple[str, ...]
    combined_head: LinearAlphaHead
    own_only_head: LinearAlphaHead
    btc_only_head: LinearAlphaHead | None
    legacy_head: LinearAlphaHead

    def build_features(
        self, index: ReplayIndex, *, btc_tape: DayTape | None = None
    ) -> AlphaFeatureBundle:
        """Build this model's causal features with its frozen Train scales."""
        return build_causal_alpha_features(
            index,
            own_qty_scale=self.own_qty_scale,
            btc_tape=btc_tape if self.use_cross_asset_btc else None,
            btc_qty_scale=self.btc_qty_scale,
            include_cross_asset_btc=self.use_cross_asset_btc,
            horizons_ms=self.horizons_ms,
        )

    def build_day_signals(
        self,
        index: ReplayIndex,
        *,
        btc_tape: DayTape | None = None,
        base_calibration: MarketCalibration | None = None,
        bundle: AlphaFeatureBundle | None = None,
    ) -> DayAlphaSignals:
        """Compute strictly causal alpha and Hawkes burst signals for one day.

        Pass the ``bundle`` from ``build_features`` to avoid computing it twice.
        """
        if bundle is None:
            bundle = self.build_features(index, btc_tape=btc_tape)
        alpha_bps = self.combined_head.predict_matrix(bundle.feature_matrix)
        alpha_z = alpha_bps / max(self.combined_head.pred_train_std_bps, 1e-6)
        own_alpha_bps = self.own_only_head.predict_matrix(bundle.feature_matrix)
        if self.btc_only_head is not None:
            btc_lead_bps = self.btc_only_head.predict_matrix(bundle.feature_matrix)
        else:
            btc_lead_bps = np.zeros(len(index.decision_ts), dtype=np.float64)

        if base_calibration is not None:
            lx = bundle.legacy_alpha_x
            leg_z = (lx - base_calibration.alpha_x_mean) / base_calibration.alpha_x_std
            leg_pred = np.clip(
                leg_z @ base_calibration.alpha_beta,
                -base_calibration.alpha_cap_bps,
                base_calibration.alpha_cap_bps,
            )
            extra_alpha_bps = alpha_bps - leg_pred
        else:
            extra_alpha_bps = alpha_bps - self.legacy_head.predict_matrix(
                bundle.legacy_alpha_x
            )

        own_burst_z = np.clip(
            (bundle.own_hawkes_burst_1s - self.own_burst_mean) / self.own_burst_std,
            -4.0,
            8.0,
        )
        if self.use_cross_asset_btc:
            btc_burst_z = np.clip(
                (bundle.btc_hawkes_burst_1s - self.btc_burst_mean) / self.btc_burst_std,
                -4.0,
                8.0,
            )
        else:
            btc_burst_z = np.zeros(len(index.decision_ts), dtype=np.float64)

        # Bounded causal directional sweep score in [-1, 1]:
        # +1 = acute buy sweep (ask exposed), -1 = acute sell sweep (bid exposed)
        raw_dir = (
            0.40 * np.tanh(0.65 * alpha_z)
            + 0.30 * bundle.own_hawkes_imb_1s
            + 0.15 * index.l1_imbalance
            + 0.15
            * (
                bundle.btc_hawkes_imb_1s
                if self.use_cross_asset_btc
                else bundle.own_hawkes_imb_5s
            )
        )
        dir_sweep = np.clip(raw_dir, -1.0, 1.0)

        return DayAlphaSignals(
            symbol=index.tape.symbol,
            date=index.tape.date,
            decision_ts=index.decision_ts,
            alpha_bps=alpha_bps,
            alpha_z=alpha_z,
            own_alpha_bps=own_alpha_bps,
            btc_lead_bps=btc_lead_bps,
            extra_alpha_bps=extra_alpha_bps,
            hawkes_imb_1s=bundle.own_hawkes_imb_1s,
            hawkes_imb_5s=bundle.own_hawkes_imb_5s,
            hawkes_burst_z=own_burst_z,
            btc_burst_z=btc_burst_z,
            directional_sweep_score=dir_sweep,
        )


def _fit_ridge_head(
    name: str,
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    feature_indices: tuple[int, ...],
    feature_names: tuple[str, ...],
    ridge_lambda: float,
) -> LinearAlphaHead:
    sub = x_mat[:, feature_indices]
    x_mean = np.mean(sub, axis=0)
    x_std = np.maximum(np.std(sub, axis=0), 1e-6)
    x_z = (sub - x_mean) / x_std
    reg = float(ridge_lambda) * np.eye(x_z.shape[1], dtype=np.float64)
    beta = np.linalg.solve(x_z.T @ x_z + reg, x_z.T @ y_vec)
    y_hat = x_z @ beta
    ss_res = float(np.sum((y_vec - y_hat) ** 2))
    ss_tot = float(np.sum((y_vec - np.mean(y_vec)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    pred_std = float(max(np.std(y_hat), 1e-4))
    alpha_cap = float(max(2.0, 5.0 * pred_std))
    return LinearAlphaHead(
        name=name,
        feature_indices=feature_indices,
        feature_names=feature_names,
        x_mean=x_mean,
        x_std=x_std,
        beta=beta,
        pred_train_std_bps=pred_std,
        alpha_cap_bps=alpha_cap,
        train_r2=r2,
    )


def fit_microstructure_alpha_model(
    train_indices: list[ReplayIndex],
    *,
    btc_train_tapes: list[DayTape] | None = None,
    target_horizon_s: float = 5.0,
    ridge_lambda: float = 2_000.0,
    horizons_ms: tuple[int, ...] = ALPHA_HORIZONS_MS,
) -> MicrostructureAlphaModel:
    """Fit cross-asset lead-lag + multi-horizon OFI + Hawkes alpha strictly on Train."""
    if not train_indices:
        raise ValueError("fit_microstructure_alpha_model requires >= 1 train index")

    symbol = train_indices[0].tape.symbol
    train_dates = tuple(idx.tape.date for idx in train_indices)
    dt_s = train_indices[0].decision_interval_ms / 1_000.0
    fwd_steps = max(1, int(round(target_horizon_s / dt_s)))

    use_btc = btc_train_tapes is not None and symbol.upper() != "BTCUSDT"
    if use_btc:
        assert btc_train_tapes is not None
        if len(btc_train_tapes) != len(train_indices):
            raise ValueError("btc_train_tapes must match length of train_indices")
        for idx, b_tape in zip(train_indices, btc_train_tapes):
            if b_tape.date != idx.tape.date:
                raise ValueError(
                    f"Date mismatch between {idx.tape.symbol} ({idx.tape.date}) "
                    f"and BTC tape ({b_tape.date})"
                )

    # Freeze trade-size medians strictly on Train days (zero OOS leakage)
    own_qtys = [
        idx.tape.trade_qty for idx in train_indices if len(idx.tape.trade_qty) > 0
    ]
    own_qty_scale = float(np.median(np.concatenate(own_qtys))) if own_qtys else 1.0
    own_qty_scale = max(own_qty_scale, 1e-8)

    if use_btc:
        assert btc_train_tapes is not None
        btc_qtys = [t.trade_qty for t in btc_train_tapes if len(t.trade_qty) > 0]
        btc_qty_scale = float(np.median(np.concatenate(btc_qtys))) if btc_qtys else 1.0
        btc_qty_scale = max(btc_qty_scale, 1e-8)
    else:
        btc_qty_scale = 1.0

    x_list: list[np.ndarray] = []
    leg_x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    own_burst_list: list[np.ndarray] = []
    btc_burst_list: list[np.ndarray] = []
    feature_names: tuple[str, ...] = ()

    for i, idx in enumerate(train_indices):
        b_tape = btc_train_tapes[i] if use_btc and btc_train_tapes is not None else None
        bundle = build_causal_alpha_features(
            idx,
            own_qty_scale=own_qty_scale,
            btc_tape=b_tape,
            btc_qty_scale=btc_qty_scale,
            include_cross_asset_btc=use_btc,
            horizons_ms=horizons_ms,
        )
        feature_names = bundle.feature_names
        own_burst_list.append(bundle.own_hawkes_burst_1s)
        if use_btc:
            btc_burst_list.append(bundle.btc_hawkes_burst_1s)

        mid = idx.mid_px
        if len(mid) > fwd_steps + 10:
            y_fwd = 1e4 * (mid[fwd_steps:] - mid[:-fwd_steps]) / mid[:-fwd_steps]
            # Clip extreme outlier returns in OLS target only on Train for robust Ridge
            y_clip = np.clip(y_fwd, -60.0, 60.0)
            x_list.append(bundle.feature_matrix[:-fwd_steps])
            leg_x_list.append(bundle.legacy_alpha_x[:-fwd_steps])
            y_list.append(y_clip)

    if not x_list:
        raise ValueError("Training days are too short for target_horizon_s")

    x_all = np.vstack(x_list)
    leg_all = np.vstack(leg_x_list)
    y_all = np.concatenate(y_list)

    n_own = len(OWN_FEATURE_NAMES)
    own_idx = tuple(range(n_own))
    all_idx = tuple(range(x_all.shape[1]))

    combined_head = _fit_ridge_head(
        "combined_alpha", x_all, y_all, all_idx, feature_names, ridge_lambda
    )
    own_only_head = _fit_ridge_head(
        "own_ofi_hawkes",
        x_all,
        y_all,
        own_idx,
        OWN_FEATURE_NAMES,
        ridge_lambda,
    )
    btc_only_head: LinearAlphaHead | None = None
    if use_btc:
        btc_idx = tuple(range(n_own, x_all.shape[1]))
        btc_only_head = _fit_ridge_head(
            "btc_lead_lag_only",
            x_all,
            y_all,
            btc_idx,
            BTC_LEADLAG_FEATURE_NAMES,
            ridge_lambda,
        )

    legacy_names = (
        "legacy_l1_imbal",
        "legacy_micro_skew",
        "legacy_ewma_ofi_5s",
        "legacy_ewma_ret_3s",
    )
    legacy_head = _fit_ridge_head(
        "legacy_l1_ofi",
        leg_all,
        y_all,
        (0, 1, 2, 3),
        legacy_names,
        ridge_lambda=1_000.0,
    )

    ob_cat = np.concatenate(own_burst_list)
    own_burst_mean = float(np.mean(ob_cat))
    own_burst_std = float(max(np.std(ob_cat), 1e-4))
    if use_btc and btc_burst_list:
        bb_cat = np.concatenate(btc_burst_list)
        btc_burst_mean = float(np.mean(bb_cat))
        btc_burst_std = float(max(np.std(bb_cat), 1e-4))
    else:
        btc_burst_mean = 0.0
        btc_burst_std = 1.0

    return MicrostructureAlphaModel(
        symbol=symbol,
        train_dates=train_dates,
        use_cross_asset_btc=use_btc,
        horizons_ms=horizons_ms,
        target_horizon_s=float(target_horizon_s),
        ridge_lambda=float(ridge_lambda),
        own_qty_scale=own_qty_scale,
        btc_qty_scale=btc_qty_scale,
        own_burst_mean=own_burst_mean,
        own_burst_std=own_burst_std,
        btc_burst_mean=btc_burst_mean,
        btc_burst_std=btc_burst_std,
        feature_names=feature_names,
        combined_head=combined_head,
        own_only_head=own_only_head,
        btc_only_head=btc_only_head,
        legacy_head=legacy_head,
    )


@dataclass(frozen=True)
class AlphaICReport:
    """Standalone OOS predictive Information Coefficient (IC) report."""

    symbol: str
    signal_name: str
    horizon_ms: int
    n_days: int
    n_obs: int
    mean_daily_ic: float
    std_daily_ic: float
    hac_se_daily_ic: float
    t_stat_daily_hac: float
    p_value_two_sided: float
    daily_ic_positive_rate: float
    pooled_ic: float
    top_minus_bottom_decile_bps: float
    directional_hit_rate: float


def compute_day_forward_returns_bps(
    index: ReplayIndex, horizons_ms: tuple[int, ...] = IC_EVAL_HORIZONS_MS
) -> dict[int, np.ndarray]:
    """Compute exact forward mid-returns (in bps) from ``decision_ts[k]`` to ``t_k + H``."""
    tape = index.tape
    q_ts = tape.quote_ts_ms
    q_mid = tape.mid_px
    end_ts = int(q_ts[-1])
    mid_now = index.mid_px

    out: dict[int, np.ndarray] = {}
    for h in horizons_ms:
        target_ts = index.decision_ts + int(h)
        in_day = target_ts <= end_ts
        pos = np.clip(
            np.searchsorted(q_ts, np.minimum(target_ts, end_ts), side="right") - 1,
            0,
            len(q_mid) - 1,
        )
        fut_mid = q_mid[pos]
        ret = np.where(in_day, 1e4 * (fut_mid - mid_now) / mid_now, np.nan)
        out[int(h)] = ret
    return out


def evaluate_signal_ic_across_days(
    *,
    symbol: str,
    signal_name: str,
    daily_signals: list[np.ndarray],
    daily_forward_returns: list[np.ndarray],
    horizon_ms: int,
) -> AlphaICReport:
    """Evaluate standalone predictive IC with daily Newey-West HAC t-statistics."""
    if len(daily_signals) != len(daily_forward_returns) or not daily_signals:
        raise ValueError("daily_signals and daily_forward_returns must be non-empty and aligned")

    daily_ics: list[float] = []
    daily_spreads: list[float] = []
    daily_hits: list[float] = []
    pooled_x: list[np.ndarray] = []
    pooled_y: list[np.ndarray] = []
    n_obs = 0

    for sig, fwd in zip(daily_signals, daily_forward_returns):
        valid = np.isfinite(sig) & np.isfinite(fwd)
        x = sig[valid]
        y = fwd[valid]
        if len(x) < 20 or float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
            continue
        n_obs += len(x)
        pooled_x.append(x)
        pooled_y.append(y)
        ic_d = float(np.corrcoef(x, y)[0, 1])
        daily_ics.append(ic_d)

        q10, q90 = np.quantile(x, [0.10, 0.90])
        top = y[x >= q90]
        bot = y[x <= q10]
        if len(top) > 0 and len(bot) > 0:
            daily_spreads.append(float(np.mean(top) - np.mean(bot)))

        nz = (np.abs(x) > 1e-12) & (np.abs(y) > 1e-12)
        if np.any(nz):
            daily_hits.append(float(np.mean(np.sign(x[nz]) == np.sign(y[nz]))))

    if not daily_ics:
        return AlphaICReport(
            symbol=symbol,
            signal_name=signal_name,
            horizon_ms=int(horizon_ms),
            n_days=0,
            n_obs=0,
            mean_daily_ic=0.0,
            std_daily_ic=0.0,
            hac_se_daily_ic=0.0,
            t_stat_daily_hac=0.0,
            p_value_two_sided=1.0,
            daily_ic_positive_rate=0.0,
            pooled_ic=0.0,
            top_minus_bottom_decile_bps=0.0,
            directional_hit_rate=0.5,
        )

    ic_arr = np.asarray(daily_ics, dtype=np.float64)
    n_days = len(ic_arr)
    mean_ic = float(np.mean(ic_arr))
    std_ic = float(np.std(ic_arr, ddof=1)) if n_days > 1 else 0.0
    se_ic = float(np.sqrt(newey_west_mean_var(ic_arr))) if n_days > 1 else 0.0
    t_stat = mean_ic / se_ic if se_ic > 1e-12 else 0.0
    pval = float(2.0 * student_t.sf(abs(t_stat), df=max(n_days - 1, 1))) if n_days > 1 else 1.0

    px = np.concatenate(pooled_x)
    py = np.concatenate(pooled_y)
    pooled_ic = (
        float(np.corrcoef(px, py)[0, 1])
        if float(np.std(px)) > 1e-12 and float(np.std(py)) > 1e-12
        else 0.0
    )

    return AlphaICReport(
        symbol=symbol,
        signal_name=signal_name,
        horizon_ms=int(horizon_ms),
        n_days=n_days,
        n_obs=n_obs,
        mean_daily_ic=mean_ic,
        std_daily_ic=std_ic,
        hac_se_daily_ic=se_ic,
        t_stat_daily_hac=t_stat,
        p_value_two_sided=pval,
        daily_ic_positive_rate=float(np.mean(ic_arr > 0.0)),
        pooled_ic=pooled_ic,
        top_minus_bottom_decile_bps=float(np.mean(daily_spreads)) if daily_spreads else 0.0,
        directional_hit_rate=float(np.mean(daily_hits)) if daily_hits else 0.5,
    )


def alpha_model_to_dict(model: MicrostructureAlphaModel) -> dict[str, object]:
    """Serialize a frozen train-fitted alpha model for compact JSON reporting."""

    def _head_dict(head: LinearAlphaHead) -> dict[str, object]:
        return {
            "name": head.name,
            "feature_names": list(head.feature_names),
            "beta": [float(v) for v in head.beta],
            "pred_train_std_bps": head.pred_train_std_bps,
            "alpha_cap_bps": head.alpha_cap_bps,
            "train_r2": head.train_r2,
        }

    return {
        "symbol": model.symbol,
        "train_dates": list(model.train_dates),
        "use_cross_asset_btc": model.use_cross_asset_btc,
        "horizons_ms": list(model.horizons_ms),
        "target_horizon_s": model.target_horizon_s,
        "ridge_lambda": model.ridge_lambda,
        "own_qty_scale": model.own_qty_scale,
        "btc_qty_scale": model.btc_qty_scale,
        "own_burst_mean": model.own_burst_mean,
        "own_burst_std": model.own_burst_std,
        "btc_burst_mean": model.btc_burst_mean,
        "btc_burst_std": model.btc_burst_std,
        "combined_head": _head_dict(model.combined_head),
        "own_only_head": _head_dict(model.own_only_head),
        "btc_only_head": (
            _head_dict(model.btc_only_head) if model.btc_only_head is not None else None
        ),
        "legacy_head": _head_dict(model.legacy_head),
    }
