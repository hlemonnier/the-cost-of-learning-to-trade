"""Reproducible walk-forward backtest runner and publication figure generator.

Supports:
  * ``--mode smoke``: fast (<30s) 2-day ``SOLUSDT`` sanity & reproducibility run.
  * ``--mode full``: multi-asset (``BTCUSDT``, ``ETHUSDT``, ``SOLUSDT``) strict
    chronological walk-forward study (Train -> Validate -> 7-day OOS),
    conservative vs. optimistic fill bounds, latency half-life sweep
    (0..250 ms), maker-fee tier sensitivity, and Tardis 5-level L2 validation.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .calibration import (
    DEPTH_GRID_BPS,
    MarketCalibration,
    calibrate_on_training_days,
)
from .data import (
    default_study_dates,
    load_binance_um_day,
    load_tardis_l2_day,
)
from .metrics import (
    PairedContrast,
    StrategySummary,
    paired_strategy_contrast,
    summarize_strategy_results,
)
from .private_feedback import fit_private_likelihood
from .replay import (
    FillModel,
    ReplayConfig,
    ReplayIndex,
    ReplayResult,
    build_replay_index,
    run_replay,
)
from .strategies import (
    BayesianHMMCarteaJaimungalStrategy,
    StrategyParams,
    build_strategy_ladder,
)

STRATEGY_ORDER: tuple[str, ...] = (
    "B0_StaticTouch",
    "B1_AvellanedaStoikov",
    "B2_StaticCarteaJaimungal",
    "B3_AdaptiveEWMA_CJ",
    "M1_PublicHMM_CJ",
    "M2_ExecFeedbackHMM_CJ",
)
LATENCY_SWEEP_MS: tuple[int, ...] = (0, 20, 50, 100, 250)
MAKER_FEE_SWEEP_BPS: tuple[float, ...] = (-0.5, 0.0, 1.0, 2.0)


def _load_binance_worker(args: tuple[str, str, str, int]) -> tuple[str, str, dict]:
    symbol, date, cache_dir, grid_ms = args
    tape = load_binance_um_day(symbol, date, cache_dir=cache_dir, quote_grid_ms=grid_ms)
    return symbol, date, dict(tape.provenance)


def _load_tardis_worker(args: tuple[str, str, str, int]) -> tuple[str, str, dict]:
    symbol, date, cache_dir, grid_ms = args
    tape = load_tardis_l2_day(symbol, date, cache_dir=cache_dir, quote_grid_ms=grid_ms)
    return symbol, date, dict(tape.provenance)


def _private_likelihood_worker(
    args: tuple[
        str,
        tuple[str, ...],
        str,
        int,
        MarketCalibration,
        FillModel,
        StrategyParams,
        int,
    ],
) -> tuple[tuple[str, FillModel], MarketCalibration]:
    """Fit M2's private likelihood for one (symbol, fill model) on Train days."""
    symbol, dates, cache_dir, grid_ms, cal, fill_model, params, latency_ms = args
    indices = [
        build_replay_index(
            load_binance_um_day(
                symbol, d, cache_dir=cache_dir, quote_grid_ms=grid_ms
            ),
            1_000,
        )
        for d in dates
    ]
    fitted = fit_private_likelihood(
        indices, cal, fill_model=fill_model, params=params, latency_ms=latency_ms
    )
    return (symbol, fill_model), fitted


def _replay_day_worker(
    args: tuple[
        str,
        str,
        str,
        str,
        MarketCalibration,
        MarketCalibration,
        StrategyParams,
        ReplayConfig,
        tuple[str, ...],
        int,
    ],
) -> list[dict[str, object]]:
    """Run selected strategies on a single cached (symbol, date) day."""
    (
        source,
        symbol,
        date,
        cache_dir,
        cal,
        m2_cal,
        strat_params,
        cfg,
        strat_names,
        grid_ms,
    ) = args
    if source == "tardis_l2":
        tape = load_tardis_l2_day(
            symbol, date, cache_dir=cache_dir, quote_grid_ms=grid_ms
        )
    else:
        tape = load_binance_um_day(
            symbol, date, cache_dir=cache_dir, quote_grid_ms=grid_ms
        )
    idx = build_replay_index(tape, cfg.decision_interval_ms)
    ladder = build_strategy_ladder(
        cal,
        params=strat_params,
        dt_s=cfg.decision_interval_ms / 1_000.0,
        m2_calibration=m2_cal,
    )
    wanted = set(strat_names)
    rows: list[dict[str, object]] = []
    for strat in ladder:
        if strat.name not in wanted:
            continue
        res = run_replay(idx, strat, cfg)
        rows.append(_result_to_compact_dict(res))
    return rows


def _result_to_compact_dict(res: ReplayResult) -> dict[str, object]:
    """Serialize ReplayResult without massive per-fill arrays for IPC/CSV."""
    maker_not = 0.0
    maker_fees = 0.0
    for f in res.fills:
        if f.is_maker:
            maker_not += f.qty * f.price
            maker_fees += f.fee_usd
    return {
        "symbol": res.symbol,
        "date": res.date,
        "strategy": res.strategy,
        "latency_ms": res.config.latency_ms,
        "fill_model": res.config.fill_model,
        "maker_fee_bps": res.config.maker_fee_bps,
        "taker_fee_bps": res.config.taker_fee_bps,
        "n_steps": res.n_steps,
        "capital_usd": res.capital_usd,
        "traded_notional_usd": res.traded_notional_usd,
        "maker_notional_usd": maker_not,
        "maker_fees_usd": maker_fees,
        "net_pnl_usd": res.net_pnl_usd,
        "reconciled_pnl_usd": res.reconciled_pnl_usd,
        "reconciliation_error_usd": res.reconciliation_error_usd,
        "reconciliation_error_bps_day": res.reconciliation_error_bps_day,
        "spread_capture_usd": res.spread_capture_usd,
        "markout_pnl_usd": res.markout_pnl_usd,
        "residual_inventory_pnl_usd": res.residual_inventory_pnl_usd,
        "fees_usd": res.fees_usd,
        "liquidation_cost_usd": res.liquidation_cost_usd,
        "net_pnl_bps_day": res.net_pnl_bps_day,
        "net_pnl_bps_notional": res.net_pnl_bps_notional,
        "spread_capture_bps_notional": res.spread_capture_bps_notional,
        "markout_bps_notional": res.markout_bps_notional,
        "residual_inventory_bps_notional": res.residual_inventory_bps_notional,
        "fees_bps_notional": res.fees_bps_notional,
        "liquidation_bps_notional": res.liquidation_bps_notional,
        "maker_fills": res.maker_fills,
        "maker_clips": res.maker_clips,
        "taker_fills": res.taker_fills,
        "latency_pickoff_fills": res.latency_pickoff_fills,
        "submitted_sides": res.submitted_sides,
        "fill_rate": res.fill_rate,
        "gtx_rejects": res.gtx_rejects,
        "terminal_inventory_clips": res.terminal_inventory_clips,
        "mean_abs_inventory_clips": res.mean_abs_inventory_clips,
        "max_abs_inventory_clips": res.max_abs_inventory_clips,
        "avg_holding_time_s": res.avg_holding_time_s,
        **{
            f"markout_{h}ms_bps": res.markout_curve_bps[h]
            for h in res.config.markout_horizons_ms
        },
    }


def _compact_rows_to_results(
    rows: list[dict[str, object]], cfg: ReplayConfig
) -> list[ReplayResult]:
    """Reconstruct lightweight ReplayResult objects for metrics aggregation."""
    out: list[ReplayResult] = []
    for r in rows:
        mk_curve = {h: float(r[f"markout_{h}ms_bps"]) for h in cfg.markout_horizons_ms}
        # Synthesize single summary fill proxy for breakeven maker fee calculation
        out.append(
            ReplayResult(
                symbol=str(r["symbol"]),
                date=str(r["date"]),
                strategy=str(r["strategy"]),
                config=cfg,
                n_steps=int(r["n_steps"]),
                clip_qty=0.0,
                capital_usd=float(r["capital_usd"]),
                traded_notional_usd=float(r["traded_notional_usd"]),
                net_pnl_usd=float(r["net_pnl_usd"]),
                reconciled_pnl_usd=float(r["reconciled_pnl_usd"]),
                reconciliation_error_usd=float(r["reconciliation_error_usd"]),
                spread_capture_usd=float(r["spread_capture_usd"]),
                markout_pnl_usd=float(r["markout_pnl_usd"]),
                residual_inventory_pnl_usd=float(r["residual_inventory_pnl_usd"]),
                fees_usd=float(r["fees_usd"]),
                liquidation_cost_usd=float(r["liquidation_cost_usd"]),
                net_pnl_bps_day=float(r["net_pnl_bps_day"]),
                net_pnl_bps_notional=float(r["net_pnl_bps_notional"]),
                spread_capture_bps_notional=float(r["spread_capture_bps_notional"]),
                markout_bps_notional=float(r["markout_bps_notional"]),
                residual_inventory_bps_notional=float(
                    r["residual_inventory_bps_notional"]
                ),
                fees_bps_notional=float(r["fees_bps_notional"]),
                liquidation_bps_notional=float(r["liquidation_bps_notional"]),
                reconciliation_error_bps_day=float(r["reconciliation_error_bps_day"]),
                maker_fills=int(r["maker_fills"]),
                maker_clips=float(r["maker_clips"]),
                taker_fills=int(r["taker_fills"]),
                latency_pickoff_fills=int(r["latency_pickoff_fills"]),
                submitted_sides=int(r["submitted_sides"]),
                fill_rate=float(r["fill_rate"]),
                gtx_rejects=int(r["gtx_rejects"]),
                terminal_inventory_clips=float(r["terminal_inventory_clips"]),
                mean_abs_inventory_clips=float(r["mean_abs_inventory_clips"]),
                max_abs_inventory_clips=float(r["max_abs_inventory_clips"]),
                avg_holding_time_s=float(r["avg_holding_time_s"]),
                markout_curve_bps=mk_curve,
                markout_by_depth_bps={},
                fills=(),
            )
        )
    return out


def _breakeven_maker_fee_from_rows(rows: list[dict[str, object]]) -> float:
    tot_net = sum(float(r["net_pnl_usd"]) for r in rows)
    tot_mk_fees = sum(float(r["maker_fees_usd"]) for r in rows)
    tot_mk_not = sum(float(r["maker_notional_usd"]) for r in rows)
    return 1e4 * (tot_net + tot_mk_fees) / tot_mk_not if tot_mk_not > 0.0 else 0.0


def _fee_tier_pnl_from_rows(
    rows: list[dict[str, object]], maker_fee_bps: float
) -> dict[str, float]:
    """Exact fee-tier P&L evaluation using fixed quote paths."""
    by_date: dict[str, list[float]] = defaultdict(list)
    tot_net = 0.0
    tot_not = 0.0
    for r in rows:
        base_net = float(r["net_pnl_usd"]) + float(r["maker_fees_usd"])
        new_fee = float(r["maker_notional_usd"]) * maker_fee_bps * 1e-4
        adj_net = base_net - new_fee
        tot_net += adj_net
        tot_not += float(r["traded_notional_usd"])
        adj_bps_day = 1e4 * adj_net / float(r["capital_usd"])
        by_date[str(r["date"])].append(adj_bps_day)
    daily = np.array([np.mean(by_date[d]) for d in sorted(by_date)], dtype=np.float64)
    return {
        "maker_fee_bps": maker_fee_bps,
        "mean_net_pnl_bps_day": float(np.mean(daily)),
        "net_pnl_bps_notional": 1e4 * tot_net / tot_not if tot_not > 0.0 else 0.0,
    }


def _select_shared_gamma_on_validation(
    val_indices_by_sym: dict[str, list[ReplayIndex]],
    calibrations: dict[str, MarketCalibration],
    base_cfg: ReplayConfig,
    gamma_grid: tuple[float, ...] = (0.03, 0.05, 0.08),
) -> tuple[StrategyParams, list[dict[str, object]]]:
    """Select one shared risk-aversion ``gamma`` strictly on validation days.

    Evaluates ``B3_AdaptiveEWMA_CJ`` (neutral baseline) across ``gamma_grid`` on
    validation days ONLY and freezes that single ``StrategyParams`` for all
    controllers (B1..M2) prior to touching OOS data.
    """
    records: list[dict[str, object]] = []
    best_gamma = gamma_grid[0]
    best_score = -np.inf
    for g in gamma_grid:
        p = StrategyParams(gamma=g)
        daily_pnls: list[float] = []
        not_pnls: list[float] = []
        for sym, indices in val_indices_by_sym.items():
            cal = calibrations[sym]
            for idx in indices:
                strat = build_strategy_ladder(cal, params=p)[3]  # B3_AdaptiveEWMA_CJ
                res = run_replay(idx, strat, base_cfg)
                daily_pnls.append(res.net_pnl_bps_day)
                not_pnls.append(res.net_pnl_bps_notional)
        mean_day = float(np.mean(daily_pnls))
        mean_not = float(np.mean(not_pnls))
        records.append(
            {
                "gamma": g,
                "val_b3_mean_bps_day": mean_day,
                "val_b3_mean_bps_notional": mean_not,
            }
        )
        if mean_day > best_score:
            best_score = mean_day
            best_gamma = g
    return StrategyParams(gamma=best_gamma), records


def _calibration_to_dict(cal: MarketCalibration) -> dict[str, object]:
    h = cal.hmm
    return {
        "symbol": cal.symbol,
        "train_dates": list(cal.train_dates),
        "sigma_bps_per_sqrt_s": cal.sigma_bps_per_sqrt_s,
        "spread_median_bps": cal.spread_median_bps,
        "A_per_s": cal.A_per_s,
        "kappa_per_bps": cal.kappa_per_bps,
        "static_adverse_selection_bps": cal.static_adverse_selection_bps,
        "alpha_train_r2": cal.alpha_train_r2,
        "alpha_beta": cal.alpha_beta.tolist(),
        "alpha_cap_bps": cal.alpha_cap_bps,
        "fill_prob_by_depth": {str(k): v for k, v in cal.fill_prob_by_depth.items()},
        "intensity_by_depth": {str(k): v for k, v in cal.intensity_by_depth.items()},
        "markout_curve_by_depth_bps": {
            str(d): {str(h_ms): v for h_ms, v in hmap.items()}
            for d, hmap in cal.markout_curve_by_depth_bps.items()
        },
        "asymmetry_stats": cal.asymmetry_stats,
        "hmm": {
            "regime_names": list(h.regime_names),
            "pi": h.pi.tolist(),
            "trans_diag": h.trans.diagonal().tolist(),
            "trans": h.trans.tolist(),
            "regime_sigma_bps": h.regime_sigma_bps.tolist(),
            "regime_A_per_s": h.regime_A_per_s.tolist(),
            "regime_kappa_per_bps": h.regime_kappa_per_bps.tolist(),
            "regime_adverse_selection_bps": h.regime_adverse_selection_bps.tolist(),
            "regime_touch_fill_prob": h.regime_touch_fill_prob.tolist(),
            "regime_private_mk1s_mean_bps": h.regime_private_mk1s_mean_bps.tolist(),
            "regime_private_mk1s_std_bps": h.regime_private_mk1s_std_bps.tolist(),
        },
    }


def _private_likelihoods_to_dict(
    m2_calibrations: dict[tuple[str, FillModel], MarketCalibration],
) -> dict[str, dict[str, object]]:
    """Serialize the private likelihood of M2 per symbol and fill model."""
    out: dict[str, dict[str, object]] = defaultdict(dict)
    for (sym, fill_model), cal in m2_calibrations.items():
        h = cal.hmm
        out[sym][fill_model] = {
            "regime_A_per_s": h.regime_A_per_s.tolist(),
            "regime_kappa_per_bps": h.regime_kappa_per_bps.tolist(),
            "regime_private_mk1s_mean_bps": h.regime_private_mk1s_mean_bps.tolist(),
            "regime_private_mk1s_std_bps": h.regime_private_mk1s_std_bps.tolist(),
        }
    return dict(out)


def generate_figures(
    *,
    out_fig_dir: Path,
    calibrations: dict[str, MarketCalibration],
    oos_rows: list[dict[str, object]],
    oos_summaries_port: list[StrategySummary],
    latency_rows: list[dict[str, object]],
    fee_rows: list[dict[str, object]],
    opt_rows: list[dict[str, object]],
    case_study: dict[str, object] | None = None,
) -> list[str]:
    """Generate clean, publication-grade microstructure figures (<2 MB total)."""
    out_fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
        }
    )
    colors = {
        "B0_StaticTouch": "#94a3b8",
        "B1_AvellanedaStoikov": "#64748b",
        "B2_StaticCarteaJaimungal": "#3b82f6",
        "B3_AdaptiveEWMA_CJ": "#f59e0b",
        "M1_PublicHMM_CJ": "#0f766e",
        "M2_ExecFeedbackHMM_CJ": "#dc2626",
    }
    short_lbl = {
        "B0_StaticTouch": "B0 Touch",
        "B1_AvellanedaStoikov": "B1 AS/GLFT",
        "B2_StaticCarteaJaimungal": "B2 Static CJ",
        "B3_AdaptiveEWMA_CJ": "B3 EWMA-CJ",
        "M1_PublicHMM_CJ": "M1 Public HMM",
        "M2_ExecFeedbackHMM_CJ": "M2 Pub+Priv HMM",
    }
    saved: list[str] = []

    # ---- Figure 1: Markout Decay Curves & Asymmetric Toxicity Regimes ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    horizons_s = [0.1, 1.0, 5.0, 15.0, 60.0]
    h_ms_list = [100, 1_000, 5_000, 15_000, 60_000]
    for s_obj in oos_summaries_port:
        vals = [s_obj.markout_curve_bps[h] for h in h_ms_list]
        ax1.plot(
            horizons_s,
            vals,
            marker="o",
            linewidth=2.0,
            label=short_lbl.get(s_obj.strategy, s_obj.strategy),
            color=colors.get(s_obj.strategy, "#333333"),
        )
    ax1.axhline(0.0, color="#111827", linestyle="--", linewidth=0.9)
    ax1.set_xscale("log")
    ax1.set_xticks(horizons_s)
    ax1.set_xticklabels(["0.1s", "1s", "5s", "15s", "60s"])
    ax1.set_xlabel("Post-fill markout horizon (log scale)")
    ax1.set_ylabel("Fill-weighted markout (bps)")
    ax1.set_title("OOS Realized Post-Fill Markout Decay (Conservative, 50 ms)")
    ax1.legend(frameon=False, fontsize=8.2, loc="best")

    syms = sorted(calibrations)
    x_pos = np.arange(len(syms))
    width = 0.24
    reg_colors = ["#10b981", "#f59e0b", "#ef4444"]
    reg_labels = ["Benign", "Active", "Toxic-Sweep"]
    for ri in range(3):
        vals = [
            float(calibrations[s].hmm.regime_adverse_selection_bps[ri]) for s in syms
        ]
        ax2.bar(
            x_pos + (ri - 1) * width,
            vals,
            width=width,
            label=reg_labels[ri],
            color=reg_colors[ri],
            alpha=0.88,
        )
    for si, s in enumerate(syms):
        frac_adv = calibrations[s].asymmetry_stats["frac_blocks_adverse_positive"]
        top_v = float(np.max(calibrations[s].hmm.regime_adverse_selection_bps))
        ax2.text(
            si,
            top_v + 0.04,
            f"{100.0 * frac_adv:.1f}% > 0",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#374151",
        )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(syms)
    max_bar = max(
        float(np.max(calibrations[s].hmm.regime_adverse_selection_bps)) for s in syms
    )
    ax2.set_ylim(0.0, max_bar * 1.22)
    ax2.set_ylabel("Touch 5s adverse selection (bps)")
    ax2.set_title(
        r"Train-Calibrated Asymmetric Toxicity Regimes ($[0, \theta_{\mathrm{toxic}}]$)"
    )
    ax2.legend(frameon=False, fontsize=8.2, loc="upper left")
    fig.tight_layout()
    p1 = out_fig_dir / "fig1_markout_asymmetry.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(str(p1))

    # ---- Figure 2: Cumulative OOS Portfolio PnL & Waterfall Attribution ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    df_oos = pd.DataFrame(oos_rows)
    dates_sorted = sorted(df_oos["date"].unique())
    x_d = np.arange(len(dates_sorted))
    for st in STRATEGY_ORDER:
        sub = df_oos[df_oos["strategy"] == st]
        if sub.empty:
            continue
        day_mean = sub.groupby("date")["net_pnl_bps_day"].mean().reindex(dates_sorted)
        cum = np.cumsum(day_mean.to_numpy(dtype=np.float64))
        ax1.plot(
            x_d,
            cum,
            marker="o",
            markersize=3.5,
            linewidth=2.0,
            label=short_lbl.get(st, st),
            color=colors.get(st, "#333333"),
        )
    if "2023-08-17" in dates_sorted:
        ev_i = dates_sorted.index("2023-08-17")
        ax1.axvline(ev_i, color="#7c3aed", linestyle=":", linewidth=1.2)
        ax1.text(
            ev_i + 0.14,
            ax1.get_ylim()[0] * 0.52,
            "Aug 17 Crash",
            fontsize=8.0,
            color="#7c3aed",
            rotation=90,
            va="center",
        )
    ax1.axhline(0.0, color="#111827", linestyle="--", linewidth=0.8)
    tick_idx = x_d[:: max(1, len(x_d) // 7)]
    ax1.set_xticks(tick_idx)
    ax1.set_xticklabels([dates_sorted[i][5:] for i in tick_idx], rotation=25)
    ax1.set_xlabel("OOS calendar date (2023)")
    ax1.set_ylabel("Cumulative equal-weight PnL (bps of capital)")
    ax1.set_title("Walk-Forward OOS Cumulative PnL (3-Asset Portfolio)")
    ax1.legend(frameon=False, fontsize=8.0, loc="best")

    # Waterfall per strategy in bps per traded notional
    st_list = [s.strategy for s in oos_summaries_port]
    y_pos = np.arange(len(st_list))
    spr_v = [s.spread_capture_bps_notional for s in oos_summaries_port]
    mk_v = [s.markout_bps_notional for s in oos_summaries_port]
    inv_v = [s.residual_inventory_bps_notional for s in oos_summaries_port]
    net_v = [s.net_pnl_bps_notional for s in oos_summaries_port]
    h_bar = 0.24
    ax2.barh(
        y_pos + h_bar, spr_v, height=h_bar, label="Spread Capture", color="#10b981"
    )
    ax2.barh(y_pos, mk_v, height=h_bar, label="5s Markout (AS)", color="#ef4444")
    ax2.barh(
        y_pos - h_bar,
        inv_v,
        height=h_bar,
        label="Residual Inv Drift",
        color="#6366f1",
    )
    ax2.scatter(
        net_v, y_pos, color="#111827", zorder=5, s=36, marker="D", label="Net PnL/Not."
    )
    ax2.axvline(0.0, color="#111827", linewidth=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([short_lbl.get(s, s) for s in st_list])
    ax2.set_xlabel("bps per unit traded notional")
    ax2.set_title("Exact Reconciled OOS PnL Waterfall Attribution")
    ax2.legend(
        frameon=False,
        fontsize=7.8,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.15),
        ncol=2,
    )
    fig.tight_layout()
    p2 = out_fig_dir / "fig2_oos_pnl_waterfall.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(str(p2))

    # ---- Figure 3: Latency Half-Life & Maker-Fee / Fill-Bound Sensitivity ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))
    if latency_rows:
        df_lat = pd.DataFrame(latency_rows)
        ax1_r = ax1.twinx()
        for st in STRATEGY_ORDER:
            sub = df_lat[df_lat["strategy"] == st]
            if sub.empty:
                continue
            by_lat = (
                sub.groupby(["latency_ms", "date"])["net_pnl_bps_day"]
                .mean()
                .groupby("latency_ms")
                .mean()
            )
            ax1.plot(
                by_lat.index.to_numpy(dtype=float),
                by_lat.to_numpy(dtype=float),
                marker="o",
                linewidth=2.0,
                label=short_lbl.get(st, st),
                color=colors.get(st, "#333333"),
            )
        sub_m1 = df_lat[df_lat["strategy"] == "M1_PublicHMM_CJ"]
        if not sub_m1.empty:
            pk_grp = sub_m1.groupby("latency_ms")[
                ["latency_pickoff_fills", "maker_fills"]
            ].sum()
            pk_pct = (
                100.0
                * pk_grp["latency_pickoff_fills"]
                / np.maximum(pk_grp["maker_fills"], 1)
            )
            ax1_r.plot(
                pk_pct.index.to_numpy(dtype=float),
                pk_pct.to_numpy(dtype=float),
                linestyle="--",
                marker="^",
                color="#7c3aed",
                linewidth=1.4,
                alpha=0.8,
                label="Pick-off share (%)",
            )
            ax1_r.set_ylabel("M1 latency pick-off share (%)", color="#7c3aed")
        ax1.axhline(0.0, color="#111827", linestyle="--", linewidth=0.8)
        ax1.set_xlabel("Order / cancel latency (ms)")
        ax1.set_ylabel("OOS Mean Daily PnL (bps/day)")
        ax1.set_title("Latency Sensitivity & Pick-Off Share (Conservative)")
        ax1.legend(frameon=False, fontsize=7.8, loc="center right")

    if fee_rows:
        df_fee = pd.DataFrame(fee_rows)
        for st in STRATEGY_ORDER:
            sub = df_fee[df_fee["strategy"] == st]
            if sub.empty:
                continue
            ax2.plot(
                sub["maker_fee_bps"].to_numpy(dtype=float),
                sub["mean_net_pnl_bps_day"].to_numpy(dtype=float),
                marker="s",
                linewidth=2.0,
                label=short_lbl.get(st, st),
                color=colors.get(st, "#333333"),
            )
        ax2.axhline(0.0, color="#111827", linestyle="--", linewidth=0.9)
        ax2.axvline(0.0, color="#6b7280", linestyle=":", linewidth=0.9)
        ax2.set_xlabel("Maker fee tier (bps; negative = rebate)")
        ax2.set_ylabel("OOS Mean Daily PnL (bps/day)")
        ax2.set_title("Maker-Fee Tier Sensitivity (50 ms Conservative)")
        ax2.legend(frameon=False, fontsize=7.8, loc="lower left")
    fig.tight_layout()
    p3 = out_fig_dir / "fig3_latency_fee_sensitivity.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(str(p3))

    # ---- Figure 4: Intraday HMM Regime Dynamics Case Study ----
    if case_study is not None:
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10.5, 6.8), sharex=True)
        hrs = np.asarray(case_study["hours"], dtype=np.float64)
        mid = np.asarray(case_study["mid_px"], dtype=np.float64)
        p_tox_m1 = np.asarray(case_study["p_toxic_m1"], dtype=np.float64)
        p_tox_m2 = np.asarray(case_study["p_toxic_m2"], dtype=np.float64)
        vol_10s = np.asarray(case_study["sigma_10s"], dtype=np.float64)

        ax1.plot(hrs, mid, color="#111827", linewidth=1.2)
        ax1.set_ylabel(f"{case_study['symbol']} Mid")
        ax1.set_title(
            f"Intraday Regime Dynamics — {case_study['symbol']} ({case_study['date']})"
        )

        # Smooth 10-minute rolling average for legible intraday regime trace
        win = min(10, max(1, len(p_tox_m1) // 20))
        kern = np.ones(win, dtype=np.float64) / win
        p_m1_s = np.convolve(p_tox_m1, kern, mode="same")
        p_m2_s = np.convolve(p_tox_m2, kern, mode="same")
        ax2.fill_between(
            hrs, 0.0, p_m1_s, color="#0f766e", alpha=0.35, label="M1 P(Toxic) [10m]"
        )
        ax2.plot(
            hrs,
            p_m2_s,
            color="#dc2626",
            linewidth=1.3,
            alpha=0.88,
            label="M2 P(Toxic) [10m]",
        )
        ax2.set_ylabel("P(Toxic-Sweep)")
        ax2.set_ylim(-0.02, 1.05)
        ax2_r = ax2.twinx()
        ax2_r.plot(
            hrs,
            vol_10s,
            color="#6b7280",
            linewidth=0.7,
            alpha=0.5,
            label="10s Vol (bps)",
        )
        ax2_r.set_ylabel("10s Vol (bps/sqrt(s))", color="#6b7280")
        ax2.legend(frameon=False, fontsize=8.0, loc="upper left")

        for st, series in case_study["mtm_bps"].items():
            ax3.plot(
                hrs,
                np.asarray(series, dtype=np.float64),
                linewidth=1.6,
                label=short_lbl.get(st, st),
                color=colors.get(st, "#333333"),
            )
        ax3.axhline(0.0, color="#111827", linestyle="--", linewidth=0.8)
        ax3.set_xlabel("UTC Hour")
        ax3.set_ylabel("Cumulative Intraday MTM (bps)")
        ax3.legend(frameon=False, fontsize=8.0, loc="best")
        fig.tight_layout()
        p4 = out_fig_dir / "fig4_hmm_regime_dynamics.png"
        fig.savefig(p4)
        plt.close(fig)
        saved.append(str(p4))

    return saved


def _build_intraday_case_study(
    symbol: str,
    date: str,
    cal: MarketCalibration,
    m2_cal: MarketCalibration,
    strat_params: StrategyParams,
    cfg: ReplayConfig,
    cache_dir: str | Path,
    quote_grid_ms: int = 100,
) -> dict[str, object]:
    """Run trace-recording intraday replay on one OOS day for Fig 4."""
    tape = load_binance_um_day(
        symbol, date, cache_dir=cache_dir, quote_grid_ms=quote_grid_ms
    )
    idx = build_replay_index(tape, cfg.decision_interval_ms)
    trace_cfg = ReplayConfig(
        decision_interval_ms=cfg.decision_interval_ms,
        latency_ms=cfg.latency_ms,
        fill_model=cfg.fill_model,
        maker_fee_bps=cfg.maker_fee_bps,
        taker_fee_bps=cfg.taker_fee_bps,
        order_notional_usd=cfg.order_notional_usd,
        max_inventory_clips=cfg.max_inventory_clips,
        record_trace=True,
    )
    ladder = build_strategy_ladder(
        cal,
        params=strat_params,
        dt_s=cfg.decision_interval_ms / 1_000.0,
        record_hmm_beliefs=True,
        m2_calibration=m2_cal,
    )
    keep = {
        "B1_AvellanedaStoikov",
        "B3_AdaptiveEWMA_CJ",
        "M1_PublicHMM_CJ",
        "M2_ExecFeedbackHMM_CJ",
    }
    stride = 60  # 1-minute plotting resolution (1,440 points/day)
    mtm_bps: dict[str, list[float]] = {}
    p_tox_m1 = np.zeros(len(idx.decision_ts), dtype=np.float64)
    p_tox_m2 = np.zeros(len(idx.decision_ts), dtype=np.float64)
    for strat in ladder:
        if strat.name not in keep:
            continue
        res = run_replay(idx, strat, trace_cfg)
        assert res.trace is not None
        mtm_bps[strat.name] = (
            1e4 * res.trace["mtm_pnl_usd"][::stride] / res.capital_usd
        ).tolist()
        if isinstance(strat, BayesianHMMCarteaJaimungalStrategy):
            arr = np.asarray(strat.belief_history, dtype=np.float64)[:, -1]
            if strat.use_private_feedback:
                p_tox_m2 = arr
            else:
                p_tox_m1 = arr

    ts0 = int(idx.decision_ts[0])
    hours = ((idx.decision_ts[::stride] - ts0) / 3_600_000.0).tolist()
    # 10s rolling volatility for visual context
    sq = idx.mid_ret_bps**2
    kernel = np.ones(10, dtype=np.float64) / 10.0
    sig10 = np.sqrt(np.convolve(sq, kernel, mode="same"))
    return {
        "symbol": symbol,
        "date": date,
        "hours": hours,
        "mid_px": idx.mid_px[::stride].tolist(),
        "sigma_10s": sig10[::stride].tolist(),
        "p_toxic_m1": p_tox_m1[::stride].tolist(),
        "p_toxic_m2": p_tox_m2[::stride].tolist(),
        "mtm_bps": mtm_bps,
    }


def run_study(
    *,
    mode: str = "smoke",
    cache_dir: str | Path = "data/cache",
    out_dir: str | Path | None = None,
    max_download_workers: int = 4,
    max_replay_workers: int = 6,
    quote_grid_ms: int = 100,
    maker_fee_bps: float = 0.0,
    taker_fee_bps: float = 2.5,
    base_latency_ms: int = 50,
    run_figures: bool = True,
    include_l2: bool = True,
) -> dict[str, object]:
    """Execute the full or smoke walk-forward microstructure study.

    Results default to ``outputs/reproduction/``. Replacing the curated evidence
    in ``results/market`` requires naming that directory explicitly.
    """
    t_start = time.perf_counter()
    out_path = Path(out_dir or f"outputs/reproduction/market_{mode}")
    out_path.mkdir(parents=True, exist_ok=True)
    cache_str = str(cache_dir)

    if mode == "smoke":
        symbols = ("SOLUSDT",)
        splits = {
            "train": ["2024-01-01"],
            "val": ["2024-01-01"],
            "oos": ["2024-01-02"],
            "tardis_l2": ["2024-01-01"],
        }
        latency_grid: tuple[int, ...] = (0, 50, 250)
    elif mode == "full":
        symbols = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
        splits = default_study_dates()
        latency_grid = LATENCY_SWEEP_MS
    else:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'smoke' or 'full'")

    if not include_l2:
        splits["tardis_l2"] = []

    # 1. Parallel SHA-256 verified downloads for Binance UM Futures & Tardis L2
    all_bn_dates = sorted(set(splits["train"] + splits["val"] + splits["oos"]))
    bn_jobs = [(s, d, cache_str, quote_grid_ms) for s in symbols for d in all_bn_dates]
    tardis_jobs = [
        (s, d, cache_str, quote_grid_ms) for s in symbols for d in splits["tardis_l2"]
    ]

    provenance: dict[str, dict[str, dict]] = {"binance_um": {}, "tardis_l2": {}}
    print(
        f"[market] Phase 1/5: downloading & verifying {len(bn_jobs)} Binance UM "
        f"+ {len(tardis_jobs)} Tardis L2 days...",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=max_download_workers) as pool:
        for i_bn, (sym, dt_str, prov) in enumerate(
            pool.map(_load_binance_worker, bn_jobs), 1
        ):
            provenance["binance_um"][f"{sym}_{dt_str}"] = prov
            if i_bn % 6 == 0 or i_bn == len(bn_jobs):
                print(
                    f"[market]   Binance {i_bn}/{len(bn_jobs)} verified "
                    f"({time.perf_counter() - t_start:.1f}s)",
                    flush=True,
                )
        for i_td, (sym, dt_str, prov) in enumerate(
            pool.map(_load_tardis_worker, tardis_jobs), 1
        ):
            provenance["tardis_l2"][f"{sym}_{dt_str}"] = prov
            if i_td % 3 == 0 or i_td == len(tardis_jobs):
                print(
                    f"[market]   Tardis L2 {i_td}/{len(tardis_jobs)} loaded "
                    f"({time.perf_counter() - t_start:.1f}s)",
                    flush=True,
                )
    print(
        f"[market] Phase 1/5 complete ({time.perf_counter() - t_start:.1f}s)",
        flush=True,
    )

    # 2. Strictly train-only calibration per symbol
    calibrations: dict[str, MarketCalibration] = {}
    val_indices: dict[str, list[ReplayIndex]] = {}
    for sym in symbols:
        tr_idx = [
            build_replay_index(
                load_binance_um_day(
                    sym, d, cache_dir=cache_str, quote_grid_ms=quote_grid_ms
                ),
                1_000,
            )
            for d in splits["train"]
        ]
        calibrations[sym] = calibrate_on_training_days(tr_idx)
        val_indices[sym] = [
            build_replay_index(
                load_binance_um_day(
                    sym, d, cache_dir=cache_str, quote_grid_ms=quote_grid_ms
                ),
                1_000,
            )
            for d in splits["val"]
        ]

    base_cfg = ReplayConfig(
        decision_interval_ms=1_000,
        latency_ms=base_latency_ms,
        fill_model="conservative",
        maker_fee_bps=maker_fee_bps,
        taker_fee_bps=taker_fee_bps,
    )
    opt_cfg = ReplayConfig(
        decision_interval_ms=1_000,
        latency_ms=base_latency_ms,
        fill_model="optimistic",
        maker_fee_bps=maker_fee_bps,
        taker_fee_bps=taker_fee_bps,
    )

    # 3. Validation-only selection of shared risk-aversion parameter gamma
    print(
        f"[market] Phase 2/5: train calibration & validation selection "
        f"({time.perf_counter() - t_start:.1f}s)...",
        flush=True,
    )
    if mode == "full":
        frozen_params, val_selection = _select_shared_gamma_on_validation(
            val_indices, calibrations, base_cfg
        )
    else:
        frozen_params = StrategyParams()
        val_selection = [{"gamma": frozen_params.gamma, "mode": "smoke_default"}]
    print(
        f"[market] Phase 2/5 complete: frozen gamma={frozen_params.gamma} "
        f"({time.perf_counter() - t_start:.1f}s)",
        flush=True,
    )

    # 3b. M2's private likelihood, fitted on the fills M1 gets over Train days
    m2_jobs = [
        (
            sym,
            tuple(splits["train"]),
            cache_str,
            quote_grid_ms,
            calibrations[sym],
            fill_model,
            frozen_params,
            base_latency_ms,
        )
        for sym in symbols
        for fill_model in ("conservative", "optimistic")
    ]
    with ProcessPoolExecutor(max_workers=max_replay_workers) as pool:
        m2_calibrations = dict(pool.map(_private_likelihood_worker, m2_jobs))
    print(
        f"[market]   private likelihood of M2 fitted "
        f"({time.perf_counter() - t_start:.1f}s)",
        flush=True,
    )

    # 4. Walk-forward OOS evaluation (conservative + optimistic) in parallel
    oos_cons_jobs = [
        (
            "binance_um",
            sym,
            d,
            cache_str,
            calibrations[sym],
            m2_calibrations[sym, "conservative"],
            frozen_params,
            base_cfg,
            STRATEGY_ORDER,
            quote_grid_ms,
        )
        for sym in symbols
        for d in splits["oos"]
    ]
    oos_opt_jobs = [
        (
            "binance_um",
            sym,
            d,
            cache_str,
            calibrations[sym],
            m2_calibrations[sym, "optimistic"],
            frozen_params,
            opt_cfg,
            STRATEGY_ORDER,
            quote_grid_ms,
        )
        for sym in symbols
        for d in splits["oos"]
    ]
    lat_strats = (
        "B1_AvellanedaStoikov",
        "B3_AdaptiveEWMA_CJ",
        "M1_PublicHMM_CJ",
        "M2_ExecFeedbackHMM_CJ",
    )
    lat_jobs = []
    for lat in latency_grid:
        if lat == base_latency_ms:
            continue
        l_cfg = ReplayConfig(
            decision_interval_ms=1_000,
            latency_ms=lat,
            fill_model="conservative",
            maker_fee_bps=maker_fee_bps,
            taker_fee_bps=taker_fee_bps,
        )
        for sym in symbols:
            for d in splits["oos"]:
                lat_jobs.append(
                    (
                        "binance_um",
                        sym,
                        d,
                        cache_str,
                        calibrations[sym],
                        m2_calibrations[sym, "conservative"],
                        frozen_params,
                        l_cfg,
                        lat_strats,
                        quote_grid_ms,
                    )
                )

    tardis_cons_jobs = [
        (
            "tardis_l2",
            sym,
            d,
            cache_str,
            calibrations[sym],
            m2_calibrations[sym, "conservative"],
            frozen_params,
            base_cfg,
            STRATEGY_ORDER,
            quote_grid_ms,
        )
        for sym in symbols
        for d in splits["tardis_l2"]
    ]
    tardis_opt_jobs = [
        (
            "tardis_l2",
            sym,
            d,
            cache_str,
            calibrations[sym],
            m2_calibrations[sym, "optimistic"],
            frozen_params,
            opt_cfg,
            STRATEGY_ORDER,
            quote_grid_ms,
        )
        for sym in symbols
        for d in splits["tardis_l2"]
    ]

    oos_cons_rows: list[dict[str, object]] = []
    oos_opt_rows: list[dict[str, object]] = []
    lat_rows: list[dict[str, object]] = []
    tardis_cons_rows: list[dict[str, object]] = []
    tardis_opt_rows: list[dict[str, object]] = []

    print(
        f"[market] Phase 3/5: running OOS replays ({len(oos_cons_jobs)} cons, "
        f"{len(oos_opt_jobs)} opt, {len(lat_jobs)} latency, "
        f"{len(tardis_cons_jobs) + len(tardis_opt_jobs)} Tardis L2)...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=max_replay_workers) as pool:
        for batch in pool.map(_replay_day_worker, oos_cons_jobs):
            oos_cons_rows.extend(batch)
        print(
            f"[market]   OOS conservative done ({time.perf_counter() - t_start:.1f}s)",
            flush=True,
        )
        for batch in pool.map(_replay_day_worker, oos_opt_jobs):
            oos_opt_rows.extend(batch)
        print(
            f"[market]   OOS optimistic done ({time.perf_counter() - t_start:.1f}s)",
            flush=True,
        )
        for batch in pool.map(_replay_day_worker, lat_jobs):
            lat_rows.extend(batch)
        print(
            f"[market]   Latency sweep done ({time.perf_counter() - t_start:.1f}s)",
            flush=True,
        )
        for batch in pool.map(_replay_day_worker, tardis_cons_jobs):
            tardis_cons_rows.extend(batch)
        for batch in pool.map(_replay_day_worker, tardis_opt_jobs):
            tardis_opt_rows.extend(batch)
        print(
            f"[market] Phase 3/5 complete ({time.perf_counter() - t_start:.1f}s)",
            flush=True,
        )

    # Combine base latency rows into latency sweep rows
    for r in oos_cons_rows:
        if r["strategy"] in lat_strats:
            lat_rows.append(r)

    # 5. Summarize metrics & paired HAC contrasts
    cons_results = _compact_rows_to_results(oos_cons_rows, base_cfg)
    opt_results = _compact_rows_to_results(oos_opt_rows, opt_cfg)
    tardis_cons_res = _compact_rows_to_results(tardis_cons_rows, base_cfg)
    tardis_opt_res = _compact_rows_to_results(tardis_opt_rows, opt_cfg)

    def _summarize_group(
        res_list: list[ReplayResult],
        raw_rows: list[dict[str, object]],
        scope: str,
        cluster: bool,
    ) -> list[StrategySummary]:
        summaries: list[StrategySummary] = []
        for st in STRATEGY_ORDER:
            sub_r = [r for r in res_list if r.strategy == st]
            sub_raw = [r for r in raw_rows if r["strategy"] == st]
            if not sub_r:
                continue
            s_obj = summarize_strategy_results(
                sub_r, scope=scope, cluster_by_date=cluster
            )
            # Patch exact breakeven maker fee from raw maker_notional/maker_fees
            be_fee = _breakeven_maker_fee_from_rows(sub_raw)
            d = asdict(s_obj)
            d["breakeven_maker_fee_bps"] = be_fee
            summaries.append(StrategySummary(**d))
        return summaries

    port_cons_summaries = _summarize_group(
        cons_results, oos_cons_rows, "portfolio_oos_conservative", cluster=True
    )
    port_opt_summaries = _summarize_group(
        opt_results, oos_opt_rows, "portfolio_oos_optimistic", cluster=True
    )
    by_sym_summaries: dict[str, list[StrategySummary]] = {}
    for sym in symbols:
        by_sym_summaries[sym] = _summarize_group(
            [r for r in cons_results if r.symbol == sym],
            [r for r in oos_cons_rows if r["symbol"] == sym],
            f"{sym}_oos_conservative",
            cluster=False,
        )

    tardis_cons_summaries = _summarize_group(
        tardis_cons_res, tardis_cons_rows, "tardis_l2_conservative", cluster=True
    )
    tardis_opt_summaries = _summarize_group(
        tardis_opt_res, tardis_opt_rows, "tardis_l2_optimistic", cluster=True
    )

    contrast_pairs = (
        ("M1_PublicHMM_CJ", "B3_AdaptiveEWMA_CJ"),
        ("M2_ExecFeedbackHMM_CJ", "M1_PublicHMM_CJ"),
        ("M2_ExecFeedbackHMM_CJ", "B3_AdaptiveEWMA_CJ"),
        ("M1_PublicHMM_CJ", "B1_AvellanedaStoikov"),
        ("M1_PublicHMM_CJ", "B0_StaticTouch"),
        ("B3_AdaptiveEWMA_CJ", "B1_AvellanedaStoikov"),
    )
    contrasts: list[PairedContrast] = []
    for sa, sb in contrast_pairs:
        ra = [r for r in cons_results if r.strategy == sa]
        rb = [r for r in cons_results if r.strategy == sb]
        if ra and rb:
            contrasts.append(
                paired_strategy_contrast(
                    ra, rb, scope="portfolio_oos_conservative", cluster_by_date=True
                )
            )
            for sym in symbols:
                ra_s = [r for r in ra if r.symbol == sym]
                rb_s = [r for r in rb if r.symbol == sym]
                if ra_s and rb_s:
                    contrasts.append(
                        paired_strategy_contrast(
                            ra_s,
                            rb_s,
                            scope=f"{sym}_oos_conservative",
                            cluster_by_date=False,
                        )
                    )

    # Maker-fee tier sweep (exact analytical from fill notional + fees)
    fee_sweep_rows: list[dict[str, object]] = []
    for st in STRATEGY_ORDER:
        sub_raw = [r for r in oos_cons_rows if r["strategy"] == st]
        if not sub_raw:
            continue
        for mf in MAKER_FEE_SWEEP_BPS:
            rec = _fee_tier_pnl_from_rows(sub_raw, mf)
            rec["strategy"] = st
            fee_sweep_rows.append(rec)

    # Latency sweep aggregated summary
    lat_summary_rows: list[dict[str, object]] = []
    df_lat = pd.DataFrame(lat_rows)
    if not df_lat.empty:
        for (st, lat), grp in df_lat.groupby(["strategy", "latency_ms"]):
            tot_net = float(grp["net_pnl_usd"].sum())
            tot_not = float(grp["traded_notional_usd"].sum())
            by_dt = grp.groupby("date")["net_pnl_bps_day"].mean()
            lat_summary_rows.append(
                {
                    "strategy": str(st),
                    "latency_ms": int(lat),
                    "mean_net_pnl_bps_day": float(by_dt.mean()),
                    "net_pnl_bps_notional": 1e4 * tot_net / tot_not
                    if tot_not > 0.0
                    else 0.0,
                    "total_maker_fills": int(grp["maker_fills"].sum()),
                    "total_pickoff_fills": int(grp["latency_pickoff_fills"].sum()),
                }
            )

    # Save compact CSVs
    pd.DataFrame(oos_cons_rows).to_csv(
        out_path / "oos_daily_conservative.csv", index=False
    )
    pd.DataFrame(oos_opt_rows).to_csv(
        out_path / "oos_daily_optimistic.csv", index=False
    )
    if include_l2:
        pd.DataFrame(tardis_cons_rows + tardis_opt_rows).to_csv(
            out_path / "tardis_l2_validation.csv", index=False
        )
    pd.DataFrame(lat_summary_rows).to_csv(
        out_path / "latency_sensitivity.csv", index=False
    )
    pd.DataFrame(fee_sweep_rows).to_csv(
        out_path / "maker_fee_sensitivity.csv", index=False
    )
    pd.DataFrame([asdict(c) for c in contrasts]).to_csv(
        out_path / "paired_contrasts.csv", index=False
    )

    # Figures (include Aug 17 flash-crash BTCUSDT intraday case study in full mode)
    figures: list[str] = []
    if run_figures:
        case_study = None
        if (
            mode == "full"
            and "BTCUSDT" in calibrations
            and "2023-08-17" in splits["oos"]
        ):
            case_study = _build_intraday_case_study(
                "BTCUSDT",
                "2023-08-17",
                calibrations["BTCUSDT"],
                m2_calibrations["BTCUSDT", "conservative"],
                frozen_params,
                base_cfg,
                cache_dir=cache_str,
                quote_grid_ms=quote_grid_ms,
            )
        elif mode == "smoke":
            case_study = _build_intraday_case_study(
                symbols[0],
                splits["oos"][0],
                calibrations[symbols[0]],
                m2_calibrations[symbols[0], "conservative"],
                frozen_params,
                base_cfg,
                cache_dir=cache_str,
                quote_grid_ms=quote_grid_ms,
            )
        figures = generate_figures(
            out_fig_dir=out_path / "figures",
            calibrations=calibrations,
            oos_rows=oos_cons_rows,
            oos_summaries_port=port_cons_summaries,
            latency_rows=lat_rows,
            fee_rows=fee_sweep_rows,
            opt_rows=oos_opt_rows,
            case_study=case_study,
        )

    elapsed = time.perf_counter() - t_start
    max_recon_err = max(
        (
            abs(float(r["reconciliation_error_bps_day"]))
            for r in oos_cons_rows + oos_opt_rows
        ),
        default=0.0,
    )
    summary_payload = {
        "mode": mode,
        "elapsed_seconds": round(elapsed, 2),
        "symbols": list(symbols),
        "splits": splits,
        "base_config": asdict(base_cfg),
        "frozen_strategy_params": asdict(frozen_params),
        "validation_selection": val_selection,
        "max_reconciliation_error_bps_day": max_recon_err,
        "depth_grid_bps": list(DEPTH_GRID_BPS),
        "calibrations": {s: _calibration_to_dict(c) for s, c in calibrations.items()},
        "m2_private_likelihood": _private_likelihoods_to_dict(m2_calibrations),
        "portfolio_oos_conservative": [asdict(s) for s in port_cons_summaries],
        "portfolio_oos_optimistic": [asdict(s) for s in port_opt_summaries],
        "by_symbol_oos_conservative": {
            s: [asdict(x) for x in lst] for s, lst in by_sym_summaries.items()
        },
        "tardis_l2_conservative": [asdict(s) for s in tardis_cons_summaries],
        "tardis_l2_optimistic": [asdict(s) for s in tardis_opt_summaries],
        "paired_contrasts": [asdict(c) for c in contrasts],
        "latency_sensitivity": lat_summary_rows,
        "maker_fee_sensitivity": fee_sweep_rows,
        "figures": figures,
        "provenance": provenance,
    }
    (out_path / "summary.json").write_text(
        json.dumps(summary_payload, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    return summary_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Walk-forward real-market microstructure study runner."
    )
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--out-dir", help="Default: outputs/reproduction/market_<mode>")
    parser.add_argument("--download-workers", type=int, default=4)
    parser.add_argument("--replay-workers", type=int, default=6)
    parser.add_argument("--latency-ms", type=int, default=50)
    parser.add_argument("--maker-fee-bps", type=float, default=0.0)
    parser.add_argument("--taker-fee-bps", type=float, default=2.5)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument(
        "--skip-l2",
        action="store_true",
        help="Skip the Tardis L2 days (no access to datasets.tardis.dev needed)",
    )
    args = parser.parse_args(argv)

    res = run_study(
        mode=args.mode,
        cache_dir=args.cache_dir,
        out_dir=args.out_dir,
        max_download_workers=args.download_workers,
        max_replay_workers=args.replay_workers,
        base_latency_ms=args.latency_ms,
        maker_fee_bps=args.maker_fee_bps,
        taker_fee_bps=args.taker_fee_bps,
        run_figures=not args.no_figures,
        include_l2=not args.skip_l2,
    )
    print(
        f"Completed market study ({res['mode']}) in {res['elapsed_seconds']}s | "
        f"max_recon_err={res['max_reconciliation_error_bps_day']:.2e} bps/day"
    )
    for row in res["portfolio_oos_conservative"]:
        print(
            f"  {row['strategy']:26s} | day={row['mean_net_pnl_bps_day']:+8.2f} "
            f"(SE {row['hac_se_bps_day']:5.2f}) "
            f"| not={row['net_pnl_bps_notional']:+6.3f}bp "
            f"| SR={row['annualized_sharpe']:+5.2f} "
            f"| BE={row['breakeven_maker_fee_bps']:+5.3f}bp "
            f"| fills={row['total_maker_fills']:7d}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
