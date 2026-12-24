"""M5: quote the touch only when the fill itself is predicted to pay.

M3 and M4 forecast the unconditional mid-price move and then skew their quotes.
A resting order is not filled at random, though: it is filled when the market
comes to it, and the mean move after a fill is worse than the mean move after a
decision. M5 fits the quantity that pays the bills instead:

    y = spread captured by the fill + 5 s markout after it   (bps)

on the fills of an always-on touch quoter replayed over Train days, under the
same fill model as the one being evaluated. A side is quoted when its predicted
``y`` exceeds ``min_edge_bps``, used only to reduce the position when it exceeds
the Train mean, and left empty otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .alpha import AlphaFeatureBundle, MicrostructureAlphaModel
from .data import DayTape
from .replay import FillModel, ReplayConfig, ReplayIndex
from .schedule import ReservationSchedule, run_reservation_schedule

M5_NAME = "M5_FillEdge"
EDGE_HORIZON_MS = 5_000
EDGE_CLIP_BPS = 25.0
VOL_HALFLIVES_S: tuple[int, int] = (30, 300)
MIN_EDGE_GRID_BPS: tuple[float, ...] = (0.0, 0.05, 0.10, 0.20, 0.30)
_STATE_FEATURES: tuple[str, ...] = (
    *(f"vol_{h}s_bps" for h in VOL_HALFLIVES_S),
    "spread_bps",
    "hawkes_burst_1s",
    "hawkes_burst_5s",
    "log_own_side_usd",
    "log_opposite_side_usd",
)


@dataclass(frozen=True)
class FillEdgeModel:
    """Train-fitted ridge for the edge of a touch fill, for one fill model."""

    symbol: str
    fill_model: FillModel
    train_dates: tuple[str, ...]
    latency_ms: int
    ridge_lambda: float
    feature_names: tuple[str, ...]
    intercept: float
    coef: np.ndarray
    train_mean_edge_bps: float
    train_clips: float
    min_edge_bps: float

    def predict_bps(self, design: np.ndarray) -> np.ndarray:
        """Predicted edge of a fill at each decision step, in bps."""
        return self.intercept + design @ self.coef

    def with_min_edge(self, min_edge_bps: float) -> FillEdgeModel:
        return replace(self, min_edge_bps=float(min_edge_bps))


def build_fill_edge_design(
    index: ReplayIndex, bundle: AlphaFeatureBundle
) -> tuple[np.ndarray, np.ndarray]:
    """Return causal ``(bid, ask)`` design matrices, one row per decision step.

    Directional features are multiplied by the side, so both sides share one
    set of coefficients.
    """
    if not np.array_equal(bundle.decision_ts, index.decision_ts):
        raise ValueError("bundle decision_ts must match ReplayIndex exactly")
    mid = index.mid_px
    dt_s = index.decision_interval_ms / 1_000.0
    sq_ret = pd.Series(np.diff(np.log(mid), prepend=np.log(mid[0])) * 1e4) ** 2
    state = [
        *(np.sqrt(sq_ret.ewm(halflife=h / dt_s).mean()) for h in VOL_HALFLIVES_S),
        index.spread_bps,
        bundle.own_hawkes_burst_1s,
        bundle.own_hawkes_burst_5s,
    ]
    bid_usd = np.log1p(index.bid_qty * mid)
    ask_usd = np.log1p(index.ask_qty * mid)
    x = bundle.feature_matrix
    return (
        np.column_stack([x, *state, bid_usd, ask_usd]),
        np.column_stack([-x, *state, ask_usd, bid_usd]),
    )


def _touch_schedule(
    index: ReplayIndex, bid_mode: np.ndarray, ask_mode: np.ndarray
) -> ReservationSchedule:
    zeros = np.zeros(len(index.decision_ts), dtype=np.float64)
    half_spread = np.maximum(0.5 * index.spread_bps, 1e-6)
    return ReservationSchedule(
        strategy_name=M5_NAME,
        base_res_shift_bps=zeros,
        inv_skew_bps_per_clip=zeros,
        half_spread_bid_bps=half_spread,
        half_spread_ask_bps=half_spread,
        allow_bid_mode=bid_mode,
        allow_ask_mode=ask_mode,
        emergency_taker_frac=1.1,  # never crosses the spread
    )


def _touch_fill_edges(
    index: ReplayIndex, cfg: ReplayConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Replay an uncapped always-on touch quoter.

    Returns, per fill, the decision step that priced the order, its side, its
    size in clips and its clipped edge in bps.
    """
    on = np.ones(len(index.decision_ts), dtype=np.int8)
    res = run_reservation_schedule(
        index, _touch_schedule(index, on, on), cfg, record_fills=True
    )
    ts = np.array([f.ts_ms for f in res.fills], dtype=np.int64)
    side = np.array([f.side for f in res.fills], dtype=np.int64)
    clips = np.array([f.qty for f in res.fills], dtype=np.float64) / res.clip_qty
    pickoff = np.array([f.is_latency_pickoff for f in res.fills], dtype=np.int64)
    edge = np.array(
        [
            1e4 * f.side * (f.mid_at_fill - f.price) / f.mid_at_fill
            + f.markout_bps_by_horizon[EDGE_HORIZON_MS]
            for f in res.fills
        ],
        dtype=np.float64,
    )
    # A latency pick-off hits the quote priced one decision earlier.
    step = np.searchsorted(index.decision_ts, ts, side="left") - 1 - pickoff
    step = np.clip(step, 0, len(index.decision_ts) - 1)
    return step, side, clips, np.clip(edge, -EDGE_CLIP_BPS, EDGE_CLIP_BPS)


def _solve_standardized_ridge(
    gram: np.ndarray, moment: np.ndarray, ridge_lambda: float
) -> np.ndarray:
    """Ridge on standardized features from normal equations with an intercept."""
    mean = gram[0, 1:] / gram[0, 0]
    std = np.sqrt(np.maximum(np.diag(gram)[1:] / gram[0, 0] - mean**2, 1e-12))
    to_raw = np.eye(len(gram))
    to_raw[1:, 1:] = np.diag(1.0 / std)
    to_raw[0, 1:] = -mean / std
    penalty = ridge_lambda * np.eye(len(gram))
    penalty[0, 0] = 0.0
    return to_raw @ np.linalg.solve(
        to_raw.T @ gram @ to_raw + penalty, to_raw.T @ moment
    )


def fit_fill_edge_model(
    train_indices: list[ReplayIndex],
    alpha_model: MicrostructureAlphaModel,
    *,
    fill_model: FillModel,
    btc_train_tapes: list[DayTape] | None = None,
    latency_ms: int = 50,
    ridge_lambda: float = 2_000.0,
    min_edge_bps: float = 0.10,
) -> FillEdgeModel:
    """Fit the edge of touch fills on Train days only.

    ``alpha_model`` supplies the frozen Train trade-size scales of the features.
    """
    if not train_indices:
        raise ValueError("fit_fill_edge_model requires >= 1 train index")
    if alpha_model.use_cross_asset_btc and (
        btc_train_tapes is None or len(btc_train_tapes) != len(train_indices)
    ):
        raise ValueError("btc_train_tapes must match length of train_indices")
    cfg = ReplayConfig(
        decision_interval_ms=train_indices[0].decision_interval_ms,
        latency_ms=latency_ms,
        fill_model=fill_model,
        max_inventory_clips=1_000_000,
        markout_horizons_ms=(1_000, EDGE_HORIZON_MS),
        primary_markout_ms=EDGE_HORIZON_MS,
    )
    gram: np.ndarray | float = 0.0
    moment: np.ndarray | float = 0.0
    names: tuple[str, ...] = ()
    for i, index in enumerate(train_indices):
        bundle = alpha_model.build_features(
            index, btc_tape=btc_train_tapes[i] if btc_train_tapes else None
        )
        names = bundle.feature_names + _STATE_FEATURES
        x_bid, x_ask = build_fill_edge_design(index, bundle)
        step, side, clips, edge = _touch_fill_edges(index, cfg)
        x = np.where((side > 0)[:, None], x_bid[step], x_ask[step])
        z = np.column_stack([np.ones(len(edge)), x])
        gram = gram + z.T @ (z * clips[:, None])
        moment = moment + z.T @ (clips * edge)
    assert isinstance(gram, np.ndarray) and isinstance(moment, np.ndarray)
    if gram[0, 0] <= 0.0:
        raise ValueError("The touch quoter was never filled on the Train days")
    beta = _solve_standardized_ridge(gram, moment, ridge_lambda)
    return FillEdgeModel(
        symbol=train_indices[0].tape.symbol,
        fill_model=fill_model,
        train_dates=tuple(index.tape.date for index in train_indices),
        latency_ms=int(latency_ms),
        ridge_lambda=float(ridge_lambda),
        feature_names=names,
        intercept=float(beta[0]),
        coef=beta[1:],
        train_mean_edge_bps=float(moment[0] / gram[0, 0]),
        train_clips=float(gram[0, 0]),
        min_edge_bps=float(min_edge_bps),
    )


def build_m5_reservation_schedule(
    index: ReplayIndex,
    model: FillEdgeModel,
    design: tuple[np.ndarray, np.ndarray],
) -> ReservationSchedule:
    """Turn predicted fill edges into a touch-quoting schedule for one day."""

    def side_mode(x: np.ndarray) -> np.ndarray:
        edge = model.predict_bps(x)
        reduce_only = np.where(edge > model.train_mean_edge_bps, 2, 0)
        return np.where(edge > model.min_edge_bps, 1, reduce_only).astype(np.int8)

    return _touch_schedule(index, side_mode(design[0]), side_mode(design[1]))


def fill_edge_model_to_dict(model: FillEdgeModel) -> dict[str, object]:
    """Serialize a fitted model for the study summary."""
    return {
        "fill_model": model.fill_model,
        "train_dates": list(model.train_dates),
        "latency_ms": model.latency_ms,
        "ridge_lambda": model.ridge_lambda,
        "min_edge_bps": model.min_edge_bps,
        "train_mean_edge_bps": model.train_mean_edge_bps,
        "train_clips": model.train_clips,
        "intercept": model.intercept,
        "coef": dict(zip(model.feature_names, model.coef.tolist())),
    }
