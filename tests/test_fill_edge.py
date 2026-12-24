"""M5 fill-edge rule, M2's fitted private likelihood, and turnover accounting."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from test_market_alpha import _make_lead_lag_pair, _scramble_tape_strictly_after

from trade_learning.market.alpha import (
    MicrostructureAlphaModel,
    fit_microstructure_alpha_model,
)
from trade_learning.market.calibration import calibrate_on_training_days
from trade_learning.market.data import DayTape, make_synthetic_tape
from trade_learning.market.fill_edge import (
    M5_NAME,
    FillEdgeModel,
    build_fill_edge_design,
    build_m5_reservation_schedule,
    fit_fill_edge_model,
)
from trade_learning.market.frontier import (
    _select_m5_min_edge,
    holdout_dates,
    multi_regime_study_dates,
)
from trade_learning.market.metrics import (
    paired_strategy_contrast,
    turnover_edge_split,
)
from trade_learning.market.native import HAS_CPP_EXT
from trade_learning.market.private_feedback import (
    _fit_fill_intensity,
    fit_private_likelihood,
)
from trade_learning.market.replay import ReplayConfig, build_replay_index, run_replay
from trade_learning.market.schedule import ReservationSchedule, run_reservation_schedule
from trade_learning.market.strategies import (
    AdaptiveEWMACarteaJaimungalStrategy,
    StaticTouchStrategy,
    build_strategy_ladder,
)

FILL_MODELS = ("conservative", "optimistic")


@pytest.fixture(scope="module")
def fitted() -> tuple[MicrostructureAlphaModel, dict[str, FillEdgeModel]]:
    btc, eth = _make_lead_lag_pair(900, seed=81)
    index = build_replay_index(eth, 1_000)
    alpha = fit_microstructure_alpha_model([index], btc_train_tapes=[btc])
    models = {
        fm: fit_fill_edge_model([index], alpha, fill_model=fm, btc_train_tapes=[btc])
        for fm in FILL_MODELS
    }
    return alpha, models


def _schedule(
    btc: DayTape, eth: DayTape, alpha: MicrostructureAlphaModel, model: FillEdgeModel
) -> tuple[ReservationSchedule, tuple[np.ndarray, np.ndarray]]:
    index = build_replay_index(eth, 1_000)
    design = build_fill_edge_design(index, alpha.build_features(index, btc_tape=btc))
    return build_m5_reservation_schedule(index, model, design), design


@pytest.mark.parametrize("fill_model", FILL_MODELS)
def test_m5_schedule_is_causal(fitted, fill_model: str) -> None:
    alpha, models = fitted
    btc, eth = _make_lead_lag_pair(400, seed=82)
    cut_step = 200
    cut_ts = int(build_replay_index(eth, 1_000).decision_ts[cut_step])
    base, (x_bid, x_ask) = _schedule(btc, eth, alpha, models[fill_model])
    late, (y_bid, y_ask) = _schedule(
        _scramble_tape_strictly_after(btc, cut_ts),
        _scramble_tape_strictly_after(eth, cut_ts),
        alpha,
        models[fill_model],
    )
    keep = slice(0, cut_step + 1)
    assert np.array_equal(x_bid[keep], y_bid[keep])
    assert np.array_equal(x_ask[keep], y_ask[keep])
    assert not np.array_equal(x_bid[cut_step + 1 :], y_bid[cut_step + 1 :])
    for name in ("half_spread_bid_bps", "allow_bid_mode", "allow_ask_mode"):
        assert np.array_equal(getattr(base, name)[keep], getattr(late, name)[keep])


def test_m5_bid_and_ask_designs_mirror_each_other(fitted) -> None:
    alpha, _ = fitted
    btc, eth = _make_lead_lag_pair(300, seed=83)
    index = build_replay_index(eth, 1_000)
    bundle = alpha.build_features(index, btc_tape=btc)
    x_bid, x_ask = build_fill_edge_design(index, bundle)
    n_dir = bundle.feature_matrix.shape[1]
    assert np.array_equal(x_bid[:, :n_dir], -x_ask[:, :n_dir])
    assert np.array_equal(x_bid[:, n_dir:-2], x_ask[:, n_dir:-2])
    assert np.array_equal(x_bid[:, -2:], x_ask[:, -2:][:, ::-1])


def test_m5_quotes_only_where_the_predicted_edge_allows_it(fitted) -> None:
    alpha, models = fitted
    btc, eth = _make_lead_lag_pair(400, seed=84)
    model = replace(models["optimistic"], train_mean_edge_bps=-0.2, min_edge_bps=0.1)
    schedule, design = _schedule(btc, eth, alpha, model)
    for mode, x in zip((schedule.allow_bid_mode, schedule.allow_ask_mode), design):
        edge = model.predict_bps(x)
        assert np.array_equal(mode == 1, edge > 0.1)
        assert np.array_equal(mode == 2, (edge > -0.2) & (edge <= 0.1))

    never = model.with_min_edge(np.inf)
    idle, _ = _schedule(btc, eth, alpha, never)
    index = build_replay_index(eth, 1_000)
    res = run_reservation_schedule(index, idle, ReplayConfig(fill_model="optimistic"))
    assert res.maker_fills == 0 and res.net_pnl_usd == 0.0


@pytest.mark.skipif(not HAS_CPP_EXT, reason="C++20 extension not compiled in this env")
@pytest.mark.parametrize("fill_model", FILL_MODELS)
@pytest.mark.parametrize("latency_ms", (0, 50))
def test_m5_python_and_cpp_replays_match(
    fitted, fill_model: str, latency_ms: int
) -> None:
    alpha, models = fitted
    btc, eth = _make_lead_lag_pair(400, seed=85)
    index = build_replay_index(eth, 1_000)
    schedule, _ = _schedule(btc, eth, alpha, models[fill_model].with_min_edge(-0.5))
    cfg = ReplayConfig(latency_ms=latency_ms, fill_model=fill_model)
    py, cpp = (
        run_reservation_schedule(index, schedule, cfg, backend=b)
        for b in ("python", "cpp")
    )
    assert py.strategy == cpp.strategy == M5_NAME
    assert py.maker_fills == cpp.maker_fills > 0
    assert py.maker_clips == cpp.maker_clips
    assert abs(py.net_pnl_usd - cpp.net_pnl_usd) < 1e-11
    assert abs(cpp.reconciliation_error_bps_day) < 1e-10


def test_m5_threshold_is_the_best_validation_composite(fitted) -> None:
    alpha, models = fitted
    btc, eth = _make_lead_lag_pair(400, seed=86)
    index = build_replay_index(eth, 1_000)
    design = build_fill_edge_design(index, alpha.build_features(index, btc_tape=btc))
    cfgs = tuple(ReplayConfig(fill_model=fm) for fm in FILL_MODELS)
    best, records = _select_m5_min_edge(
        {"ETHUSDT": [index]},
        {"ETHUSDT": [design]},
        {("ETHUSDT", fm): m for fm, m in models.items()},
        cfgs,
    )
    scores = {r["min_edge_bps"]: r["val_composite_score"] for r in records}
    assert scores[best] == max(scores.values())


def test_holdout_days_come_after_every_study_day() -> None:
    days = holdout_dates()
    study = [d for dates in multi_regime_study_dates().values() for d in dates]
    assert len(days) == len(set(days)) == 32
    assert min(days) > max(study)
    assert days[-1] == "2024-03-21"


def test_fill_intensity_likelihood_recovers_known_parameters() -> None:
    rng = np.random.default_rng(5)
    depth = rng.uniform(0.0, 4.0, size=60_000)
    filled = rng.random(len(depth)) < -np.expm1(-0.4 * np.exp(-0.8 * depth))
    a, kappa = _fit_fill_intensity(depth, filled, np.ones(len(depth)), 1.0)
    assert a == pytest.approx(0.4, rel=0.05)
    assert kappa == pytest.approx(0.8, rel=0.05)


def test_private_likelihood_fit_only_touches_m2() -> None:
    train = build_replay_index(make_synthetic_tape(900, seed=21), 1_000)
    test = build_replay_index(make_synthetic_tape(600, seed=22), 1_000)
    cal = calibrate_on_training_days([train])
    fitted_cal = fit_private_likelihood([train], cal, fill_model="optimistic")
    assert not np.array_equal(cal.hmm.regime_A_per_s, fitted_cal.hmm.regime_A_per_s)
    assert np.array_equal(cal.hmm.emit_mean, fitted_cal.hmm.emit_mean)
    cfg = ReplayConfig(fill_model="optimistic")
    before, after = (
        [run_replay(test, s, cfg).net_pnl_usd for s in build_strategy_ladder(
            cal, m2_calibration=m2_cal
        )]
        for m2_cal in (None, fitted_cal)
    )
    assert before[:5] == after[:5]
    assert before[5] != after[5]


def test_turnover_and_edge_effects_add_up_to_the_daily_gap() -> None:
    cal = calibrate_on_training_days(
        [build_replay_index(make_synthetic_tape(900, seed=31), 1_000)]
    )
    a, b = [], []
    for seed in (32, 33):
        for sym in ("ETHUSDT", "SOLUSDT"):
            tape = replace(
                make_synthetic_tape(600, seed=seed + len(sym) * (sym == "SOLUSDT")),
                symbol=sym,
                date=f"2024-01-{seed:02d}"[:10] if seed < 32 else f"2024-02-{seed - 31:02d}",
            )
            index = build_replay_index(tape, 1_000)
            a.append(run_replay(index, AdaptiveEWMACarteaJaimungalStrategy(cal)))
            b.append(run_replay(index, StaticTouchStrategy()))
    split = turnover_edge_split(a, b)
    gap = paired_strategy_contrast(a, b, scope="t", cluster_by_date=True)
    assert sum(split.values()) == pytest.approx(gap.mean_diff_bps_day, rel=1e-9)
    # Halving every trade of a strategy changes its turnover, not its edge
    half = [
        replace(
            r,
            net_pnl_usd=0.5 * r.net_pnl_usd,
            traded_notional_usd=0.5 * r.traded_notional_usd,
        )
        for r in b
    ]
    assert turnover_edge_split(half, b)["edge_effect_bps_day"] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="same non-empty"):
        turnover_edge_split(a[:-1], b)
