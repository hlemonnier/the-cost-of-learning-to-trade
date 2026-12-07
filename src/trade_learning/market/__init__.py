"""Real-market limit-order-book microstructure calibration, replay, and research."""

from __future__ import annotations

from .calibration import (
    DEPTH_GRID_BPS,
    REGIME_NAMES,
    MarketCalibration,
    OnlineToxicityFilter,
    ToxicityHMMParams,
    calibrate_on_training_days,
    compute_causal_feature_streams,
)
from .data import (
    ASSET_SPECS,
    AssetSpec,
    ChecksumVerificationError,
    DayTape,
    default_study_dates,
    load_binance_um_day,
    load_tardis_l2_day,
    make_synthetic_tape,
)
from .replay import (
    FillModel,
    FillRecord,
    MarketMakingStrategy,
    MarketSnapshot,
    MaturedMarkout,
    PrivateExecutionFeedback,
    QuoteAction,
    ReplayConfig,
    ReplayIndex,
    ReplayResult,
    build_replay_index,
    round_price_to_tick,
    run_replay,
)

__all__ = [
    "ASSET_SPECS",
    "DEPTH_GRID_BPS",
    "REGIME_NAMES",
    "AssetSpec",
    "ChecksumVerificationError",
    "DayTape",
    "FillModel",
    "FillRecord",
    "MarketCalibration",
    "MarketMakingStrategy",
    "MarketSnapshot",
    "MaturedMarkout",
    "OnlineToxicityFilter",
    "PrivateExecutionFeedback",
    "QuoteAction",
    "ReplayConfig",
    "ReplayIndex",
    "ReplayResult",
    "ToxicityHMMParams",
    "build_replay_index",
    "calibrate_on_training_days",
    "compute_causal_feature_streams",
    "default_study_dates",
    "load_binance_um_day",
    "load_tardis_l2_day",
    "make_synthetic_tape",
    "round_price_to_tick",
    "run_replay",
]
