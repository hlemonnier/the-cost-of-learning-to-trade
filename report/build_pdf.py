"""Deterministic Typst PDF builder for the unified research paper.

Reads verified JSON/CSV metrics and publication figures from ``results/``,
serializes a deterministic data payload into ``report/paper.typ`` via Typst's
``sys.inputs``, and compiles ``report/Cost_of_Learning_to_Trade.pdf`` using
Typst's embedded fonts (zero external TeX installation, byte-exact across runs).

Usage:
    python report/build_pdf.py
    python report/build_pdf.py --check-determinism
    python report/build_pdf.py --render-preview /tmp/tclt_pdf_preview
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = REPO_ROOT / "report"
RESULTS_DIR = REPO_ROOT / "results"
PAPER_TYP = REPORT_DIR / "paper.typ"
DEFAULT_OUT = REPORT_DIR / "Cost_of_Learning_to_Trade.pdf"
MAX_PDF_BYTES = 1_800_000  # < 1.8 MB target ceiling (strictly under 2 MiB repo limit)

PHASE_BOUNDARY_SELECTION = (
    "baseline_T15",
    "baseline_T30",
    "baseline_T60",
    "baseline_T120",
    "kappa_theta15_T30",
    "kappa_theta55_T30",
    "kappa_theta75_k10_T30",
    "kappa_theta75_k25_T60",
    "uncertain_theta_slow_T60",
    "bt_baseline_T30",
    "bt_high_theta_T30",
    "bt_uncertain_theta_T30",
    "bt_uncertain_theta_T60",
)

PHASE_BOUNDARY_HIGHLIGHTS = frozenset({
    "kappa_theta75_k10_T30",
    "kappa_theta75_k25_T60",
    "bt_uncertain_theta_T30",
    "bt_uncertain_theta_T60",
})


def _fmt_num(val: float, decimals: int = 3, signed: bool = False, commas: bool = False) -> str:
    sign = "+" if signed else ""
    comma = "," if commas else ""
    return f"{val:{sign}{comma}.{decimals}f}"


def _fmt_int(val: int | float) -> str:
    return f"{int(round(val)):,d}"


def _fmt_ci(ci: list[float] | tuple[float, float], decimals: int = 3, commas: bool = False) -> str:
    lo = _fmt_num(ci[0], decimals=decimals, signed=True, commas=commas)
    hi = _fmt_num(ci[1], decimals=decimals, signed=True, commas=commas)
    return f"[{lo}, {hi}]"


def _fmt_pct(val: float, decimals: int = 1) -> str:
    return f"{val:.{decimals}f}%"


def _fmt_pval(val: float) -> str:
    if val < 1e-4:
        return f"{val:.1e}"
    return f"{val:.4f}"


def _fmt_date_span(dates: list[str]) -> str:
    if not dates:
        return "—"
    if len(dates) == 1:
        return dates[0]
    return f"{dates[0]} to {dates[-1]}"


def _short_strategy(name: str) -> str:
    mapping = {
        "B0_StaticTouch": "B0 StaticTouch",
        "B1_AvellanedaStoikov": "B1 Avellaneda–Stoikov",
        "B2_StaticCarteaJaimungal": "B2 Static CJ",
        "B3_AdaptiveEWMA_CJ": "B3 Adaptive EWMA-CJ",
        "M1_PublicHMM_CJ": "M1 PublicHMM-CJ",
        "M2_ExecFeedbackHMM_CJ": "M2 ExecFeedbackHMM-CJ",
        "M3_LeadLagHMM_CJ": "M3 LeadLagHMM-CJ",
        "M4_AsymSkewLeadLagHMM_CJ": "M4 AsymSkew-LeadLag-CJ",
    }
    return mapping.get(name, name)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _build_core_payload(core: dict[str, Any]) -> dict[str, Any]:
    rmc = core["regime_mode_comparison"]
    sym_002 = rmc["theta0.65_kappa0.002_T300_Q5_N400"]["symmetric"]
    bt_002 = rmc["theta0.65_kappa0.002_T300_Q5_N400"]["benign_toxic"]
    sym_020 = rmc["theta0.65_kappa0.02_T300_Q5_N400"]["symmetric"]
    bt_020 = rmc["theta0.65_kappa0.02_T300_Q5_N400"]["benign_toxic"]
    flow_ratio = sym_002["mc_rb_diff_mean"] / bt_002["mc_rb_diff_mean"]

    flow_rows = [
        {
            "regime": "(0.65, 0.002)",
            "mode": "Symmetric (±θ)",
            "active": _fmt_num(sym_002["mc_rb_active"], 3),
            "noinfo": _fmt_num(sym_002["mc_rb_noinfo"], 3),
            "diff": _fmt_num(sym_002["mc_rb_diff_mean"], 3, signed=True),
            "ci": _fmt_ci(sym_002["mc_rb_diff_ci95"], 3),
            "highlight": False,
        },
        {
            "regime": "(0.65, 0.002)",
            "mode": "Benign–Toxic (0, +θ)",
            "active": _fmt_num(bt_002["mc_rb_active"], 3),
            "noinfo": _fmt_num(bt_002["mc_rb_noinfo"], 3),
            "diff": _fmt_num(bt_002["mc_rb_diff_mean"], 3, signed=True),
            "ci": _fmt_ci(bt_002["mc_rb_diff_ci95"], 3),
            "highlight": True,
        },
        {
            "regime": "(0.65, 0.020)",
            "mode": "Symmetric (±θ)",
            "active": _fmt_num(sym_020["mc_rb_active"], 3),
            "noinfo": _fmt_num(sym_020["mc_rb_noinfo"], 3),
            "diff": _fmt_num(sym_020["mc_rb_diff_mean"], 3, signed=True),
            "ci": _fmt_ci(sym_020["mc_rb_diff_ci95"], 3),
            "highlight": False,
        },
        {
            "regime": "(0.65, 0.020)",
            "mode": "Benign–Toxic (0, +θ)",
            "active": _fmt_num(bt_020["mc_rb_active"], 3),
            "noinfo": _fmt_num(bt_020["mc_rb_noinfo"], 3),
            "diff": _fmt_num(bt_020["mc_rb_diff_mean"], 3, signed=True),
            "ci": _fmt_ci(bt_020["mc_rb_diff_ci95"], 3),
            "highlight": True,
        },
    ]

    exp_65 = core["exploration_baselines"]["theta0.65_kappa0.002_T300_Q5_N400"]
    exp_35 = core["exploration_baselines"]["theta0.35_kappa0.002_T300_Q5_N400"]
    exp_order = [
        ("noinfo", "noinfo (zero-exploration)"),
        ("periodic_probe_g12", "periodic_probe (g=12)"),
        ("voi1", "voi1 (1-step lookahead)"),
        ("belief_ucb_c0.5", "belief_ucb (c=0.5)"),
        ("active", "active (full POMDP DP)"),
    ]
    exploration_rows = []
    for key, label in exp_order:
        r65 = exp_65[key]
        r35 = exp_35[key]
        exploration_rows.append({
            "policy": label,
            "mean_65": _fmt_num(r65["rb_mean"], 3),
            "diff_65": _fmt_num(r65["diff_vs_noinfo_mean"], 3, signed=(key != "noinfo")),
            "ci_65": _fmt_ci(r65["diff_vs_noinfo_ci95"], 3) if key != "noinfo" else "—",
            "pct_65": _fmt_pct(r65["gap_captured_pct"], 1),
            "mean_35": _fmt_num(r35["rb_mean"], 3),
            "diff_35": _fmt_num(r35["diff_vs_noinfo_mean"], 3, signed=(key != "noinfo")),
            "pct_35": _fmt_pct(r35["gap_captured_pct"], 1),
            "highlight": key in ("belief_ucb_c0.5", "active"),
        })

    solver_raw = {
        row["config"]: row
        for row in core["control_solver"]["theta0.65_kappa0.002_T300_Q5"]
    }
    ref = solver_raw["uniform_1281_q161_ref"]
    u641 = solver_raw["uniform_641_q161"]
    cheb = solver_raw["chebyshev_321_q81_turnpike"]
    noinfo_s = solver_raw["noinfo_chebyshev_321_scalar"]
    solver_rows = [
        {
            "label": "Uniform B=1281, Q=161 (ref)",
            "time": f"{ref['solve_seconds']:.2f} s",
            "ram": f"{ref['table_storage_mb']:,.1f} MB",
            "nnz": f"{ref['transition_nonzeros'] / 1e6:.2f}M",
            "v300": f"{ref['initial_value']:.6f}",
            "err": "0.000000",
            "highlight": False,
        },
        {
            "label": "Uniform B=641, Q=161",
            "time": f"{u641['solve_seconds']:.2f} s",
            "ram": f"{u641['table_storage_mb']:,.1f} MB",
            "nnz": f"{u641['transition_nonzeros'] / 1e6:.2f}M",
            "v300": f"{u641['initial_value']:.6f}",
            "err": f"{u641['error_vs_ref']:+.6f}",
            "highlight": False,
        },
        {
            "label": "Chebyshev B=321, Q=81 + turnpike",
            "time": f"{cheb['solve_seconds']:.2f} s",
            "ram": f"{cheb['table_storage_mb']:,.1f} MB",
            "nnz": f"{cheb['transition_nonzeros'] / 1e6:.2f}M",
            "v300": f"{cheb['initial_value']:.6f}",
            "err": f"{cheb['error_vs_ref']:+.6f}",
            "highlight": True,
        },
        {
            "label": "noinfo Chebyshev B=321 (scalar)",
            "time": f"{noinfo_s['solve_seconds']:.2f} s",
            "ram": f"{noinfo_s['table_storage_mb']:,.1f} MB",
            "nnz": f"{noinfo_s['transition_nonzeros'] / 1e6:.2f}M",
            "v300": f"{noinfo_s['initial_value']:.6f}",
            "err": "—",
            "highlight": False,
        },
    ]

    bounds_rows = []
    tight_vals = []
    for row in core["theory_switching_bounds"]:
        tight_pct = 100.0 * row["reset_model_tightness_ratio"]
        tight_vals.append(tight_pct)
        bounds_rows.append({
            "theta": f"{row['theta']:.2f}",
            "kappa": f"{row['kappa']:.3f}",
            "tracking": f"{row['tracking_lower_bound']:.4f}",
            "tradeoff": f"{row['tradeoff_lower_bound']:.4f}",
            "combined": f"{row['regret_lower_bound']:.4f}",
            "dp": f"{row['reset_model_dp_regret']:.4f}",
            "tight": _fmt_pct(tight_pct, 1),
            "highlight": tight_pct >= 50.0,
        })

    vr = core["variance_reduction"]["theta0.35_kappa0.02_T30_Q4_N2000"]

    sr = core["stress_resilience"]
    stress_specs = [
        ("theta0.35_kappa0.002_fixed_duration_N400", "(0.35, 0.002) fixed_duration", True),
        ("theta0.65_kappa0.002_fixed_duration_N400", "(0.65, 0.002) fixed_duration", True),
        ("theta0.35_kappa0.002_nominal_N400", "(0.35, 0.002) nominal", False),
        ("theta0.65_kappa0.002_nominal_N400", "(0.65, 0.002) nominal", False),
    ]
    stress_rows = []
    for key, label, hl in stress_specs:
        entry = sr[key]
        fl = entry["active_floor_0.05"]
        uk = entry["active_uniform_kappa"]
        stress_rows.append({
            "scenario": label,
            "indep": _fmt_num(entry["independent_rb_mean"], 3),
            "frozen": _fmt_num(entry["active_frozen_pilot_rb_mean"], 3),
            "floor_mean": _fmt_num(fl["rb_mean"], 3),
            "floor_diff": _fmt_num(fl["diff_vs_frozen_mean"], 3, signed=True),
            "uk_mean": _fmt_num(uk["rb_mean"], 3),
            "uk_diff": _fmt_num(uk["diff_vs_frozen_mean"], 3, signed=True),
            "highlight": hl,
        })
    sd_stress = sr["theta0.65_kappa0.02_state_dependence_N400"]["state_dependence_diagnostic"]
    sd_nom = sr["theta0.65_kappa0.02_nominal_N400"]["state_dependence_diagnostic"]

    return {
        "flow_rows": flow_rows,
        "flow_ratio": f"{flow_ratio:.1f}×",
        "sym_002_diff": _fmt_num(sym_002["mc_rb_diff_mean"], 3, signed=True),
        "bt_002_diff": _fmt_num(bt_002["mc_rb_diff_mean"], 3, signed=True),
        "sym_020_diff": _fmt_num(sym_020["mc_rb_diff_mean"], 3, signed=True),
        "bt_020_diff": _fmt_num(bt_020["mc_rb_diff_mean"], 3, signed=True),
        "exploration_rows": exploration_rows,
        "ucb_pct_65": _fmt_pct(exp_65["belief_ucb_c0.5"]["gap_captured_pct"], 1),
        "ucb_pct_35": _fmt_pct(exp_35["belief_ucb_c0.5"]["gap_captured_pct"], 1),
        "active_minus_ucb_65": _fmt_num(
            exp_65["active"]["rb_mean"] - exp_65["belief_ucb_c0.5"]["rb_mean"], 2, signed=True
        ),
        "solver_rows": solver_rows,
        "solver_speedup": f"{ref['solve_seconds'] / cheb['solve_seconds']:.1f}×",
        "solver_mem_ratio": f"{ref['table_storage_mb'] / cheb['table_storage_mb']:.1f}×",
        "solver_ref_time": f"{ref['solve_seconds']:.2f}s",
        "solver_cheb_time": f"{cheb['solve_seconds']:.2f}s",
        "solver_ref_ram": f"{ref['table_storage_mb'] / 1000:.2f} GB",
        "solver_cheb_ram": f"{cheb['table_storage_mb']:.0f} MB",
        "solver_cheb_err": f"{cheb['error_vs_ref']:+.6f}",
        "solver_u641_err": f"{u641['error_vs_ref']:+.6f}",
        "solver_noinfo_time": f"{noinfo_s['solve_seconds']:.2f}s",
        "bounds_rows": bounds_rows,
        "bounds_theta": ", ".join(
            f"{theta:.2f}" for theta in sorted({row["theta"] for row in core["theory_switching_bounds"]})
        ),
        "tight_min": _fmt_pct(min(tight_vals), 1),
        "tight_max": _fmt_pct(max(tight_vals), 1),
        "vr_factor": f"{vr['rb_variance_reduction_factor']:.2f}×",
        "vr_se_factor": f"{vr['rb_se_reduction_factor']:.2f}×",
        "vr_raw_se": f"{vr['paired_active_minus_noinfo_raw_se']:.5f}",
        "vr_rb_se": f"{vr['paired_active_minus_noinfo_rb_se']:.5f}",
        "vr_cv_factor": f"{vr['cv_variance_reduction_factor']:.2f}×",
        "stress_rows": stress_rows,
        "stress_gain_lo": _fmt_num(
            sr["theta0.35_kappa0.002_fixed_duration_N400"]["active_uniform_kappa"]["diff_vs_frozen_mean"],
            2,
            signed=True,
        ),
        "stress_gain_hi": _fmt_num(
            sr["theta0.65_kappa0.002_fixed_duration_N400"]["active_uniform_kappa"]["diff_vs_frozen_mean"],
            2,
            signed=True,
        ),
        "sd_res_pos": _fmt_num(sd_stress["signed_residual_x_pos1"], 4, signed=True),
        "sd_res_neg": _fmt_num(sd_stress["signed_residual_x_neg1"], 4, signed=True),
        "sd_gamma_hat": _fmt_num(sd_stress["mean_final_gamma_hat"], 3, signed=True),
        "sd_nom_gamma_hat": _fmt_num(sd_nom["mean_final_gamma_hat"], 4, signed=True),
    }


def _build_bayes_payload(
    recon: dict[str, Any], phase_rows_raw: list[dict[str, str]]
) -> dict[str, Any]:
    edp = recon["exact_dp"]
    dec = recon["decomposition"]
    sr = recon["storage_and_runtime"]
    mc = recon["paired_monte_carlo"]
    c_bw = mc["contrasts"]["bayes_minus_weighted_q"]
    c_kb = mc["contrasts"]["known_parameter_minus_bayes"]

    by_name = {r["name"]: r for r in phase_rows_raw}
    phase_rows = []
    for name in PHASE_BOUNDARY_SELECTION:
        if name not in by_name:
            continue
        r = by_name[name]
        t0, t1 = float(r["theta_0"]), float(r["theta_1"])
        k0, k1 = float(r["kappa_0"]), float(r["kappa_1"])
        mode_short = "sym" if r["regime_mode"] == "symmetric" else "b/t"
        phase_rows.append({
            "name": name,
            "mode": mode_short,
            "pair": f"({t0:.2f}, {k0:g}) vs ({t1:.2f}, {k1:g})",
            "T": r["horizon"],
            "U0": f"{float(r['U0']):.5f}",
            "V_BA": f"{float(r['V_BA']):.5f}",
            "V_WQ": f"{float(r['V_WQ_eval']):.5f}",
            "ba_wq": f"{float(r['BA_minus_WQ']):+.5f}",
            "ba_fm": f"{float(r['BA_minus_FM']):+.5f}",
            "fm_wq": f"{float(r['FM_minus_WQ']):+.5f}",
            "pct": f"{float(r['pct_uncertainty_recovered']):.1f}%",
            "highlight": name in PHASE_BOUNDARY_HIGHLIGHTS,
        })

    return {
        "n_regimes_total": len(phase_rows_raw),
        "grid_str": "×".join(str(x) for x in recon["specification"]["grid"]),
        "gh_nodes": str(recon["specification"]["quadrature_points"]),
        "U0": f"{edp['U0']:.5f}",
        "U1": f"{edp['U1']:.5f}",
        "U2": f"{edp['U2']:.5f}",
        "U3": f"{edp['U3']:.5f}",
        "V_BA": f"{edp['V_BA']:.5f}",
        "V_FM": f"{edp['V_FM_eval']:.5f}",
        "V_WQ": f"{edp['V_WQ_eval']:.5f}",
        "V_NF": f"{edp['V_NF_eval']:.5f}",
        "ba_minus_wq": f"{edp['BA_minus_WQ']:+.5f}",
        "ba_minus_fm": f"{edp['BA_minus_FM']:+.5f}",
        "fm_minus_wq": f"{edp['FM_minus_WQ']:+.5f}",
        "u0_minus_wq": f"{edp['U0_minus_WQ']:.5f}",
        "u0_minus_ba": f"{edp['U0_minus_BA']:.5f}",
        "pct_recov": f"{edp['pct_uncertainty_recovered']:.2f}%",
        "hedge_share": f"{100.0 * dec['dp_hedging_share']:.1f}%",
        "active_share": f"{100.0 * dec['dp_active_learning_share']:.1f}%",
        "ratio_bayes": f"{sr['compression_ratios']['bayes']:.1f}×",
        "ratio_nf": f"{sr['compression_ratios']['no_feedback']:.1f}×",
        "int8_mb": f"{sr['policy_bytes_int8']['bayes'] / 1e6:.2f} MB",
        "dense_mb": f"{sr['dense_q_bytes_f64']['bayes'] / 1e6:.1f} MB",
        "mc_n": _fmt_int(mc["paired_trajectories"]),
        "mc_raw_mean": f"{c_bw['raw']['mean']:+.5f}",
        "mc_raw_se": f"{c_bw['raw']['se']:.5f}",
        "mc_raw_ci": _fmt_ci([c_bw["raw"]["low"], c_bw["raw"]["high"]], 5),
        "mc_rb_mean": f"{c_bw['rb']['mean']:+.5f}",
        "mc_rb_se": f"{c_bw['rb']['se']:.5f}",
        "mc_rb_ci": _fmt_ci([c_bw["rb"]["low"], c_bw["rb"]["high"]], 5),
        "mc_vr_bw": f"{c_bw['variance_reduction_rb']:.2f}×",
        "mc_kb_rb_mean": f"{c_kb['rb']['mean']:+.5f}",
        "mc_kb_rb_ci": _fmt_ci([c_kb["rb"]["low"], c_kb["rb"]["high"]], 5),
        "mc_vr_kb": f"{c_kb['variance_reduction_rb']:.2f}×",
        "phase_rows": phase_rows,
        "peak_sym_ba_wq": f"{float(by_name['kappa_theta75_k10_T30']['BA_minus_WQ']):+.5f}",
        "peak_sym_pct": f"{float(by_name['kappa_theta75_k10_T30']['pct_uncertainty_recovered']):.1f}%",
        "bt_t30_ba_wq": f"{float(by_name['bt_uncertain_theta_T30']['BA_minus_WQ']):+.5f}",
        "bt_t60_ba_wq": f"{float(by_name['bt_uncertain_theta_T60']['BA_minus_WQ']):+.5f}",
        "bt_t30_pct": f"{float(by_name['bt_uncertain_theta_T30']['pct_uncertainty_recovered']):.1f}%",
    }


def _build_market_payload(market: dict[str, Any]) -> dict[str, Any]:
    symbols = market["symbols"]
    splits = market["splits"]
    n_sym = len(symbols)
    n_train = len(splits["train"])
    n_val = len(splits["val"])
    n_oos = len(splits["oos"])
    n_tardis = len(splits["tardis_l2"])

    cal_rows = []
    ratios = []
    for sym in symbols:
        c = market["calibrations"][sym]
        a = c["asymmetry_stats"]
        benign = abs(a["benign_regime_mk5s_bps"])
        active = abs(a["active_regime_mk5s_bps"])
        toxic = abs(a["toxic_regime_mk5s_bps"])
        ratio = toxic / benign if benign > 0 else 0.0
        ratios.append(ratio)
        cal_rows.append({
            "symbol": sym,
            "spread": f"{c['spread_median_bps']:.3f}",
            "sigma": f"{c['sigma_bps_per_sqrt_s']:.3f}",
            "kappa": f"{c['kappa_per_bps']:.3f}",
            "static_as": f"{c['static_adverse_selection_bps']:.3f}",
            "hmm_as": f"{benign:.3f} / {active:.3f} / {toxic:.3f}",
            "ratio": f"{ratio:.1f}×",
        })

    oos_cons = market["portfolio_oos_conservative"]
    oos_cons_by = {r["strategy"]: r for r in oos_cons}
    oos_opt_by = {r["strategy"]: r for r in market["portfolio_oos_optimistic"]}
    oos_rows = []
    for row in oos_cons:
        strat = row["strategy"]
        oos_rows.append({
            "strategy": _short_strategy(strat),
            "mean": _fmt_num(row["mean_net_pnl_bps_day"], 2, commas=True),
            "se": _fmt_num(row["hac_se_bps_day"], 2, commas=True),
            "dd": _fmt_num(row["max_drawdown_bps"], 1, commas=True),
            "edge": _fmt_num(row["net_pnl_bps_notional"], 3),
            "waterfall": (
                f"{row['spread_capture_bps_notional']:+.2f} / "
                f"{row['markout_bps_notional']:+.2f} / "
                f"{row['residual_inventory_bps_notional']:+.2f}"
            ),
            "fills": _fmt_int(row["total_maker_fills"]),
            "pickoffs": _fmt_int(row["total_pickoff_fills"]),
            "abs_q": f"{row['mean_abs_inventory_clips']:.2f}",
            "highlight": strat.startswith("M"),
        })

    desired_pairs = [
        ("M1_PublicHMM_CJ", "B3_AdaptiveEWMA_CJ"),
        ("M1_PublicHMM_CJ", "B1_AvellanedaStoikov"),
        ("M1_PublicHMM_CJ", "B0_StaticTouch"),
        ("M2_ExecFeedbackHMM_CJ", "M1_PublicHMM_CJ"),
    ]
    contrasts_by = {
        (r["strategy_a"], r["strategy_b"]): r
        for r in market["paired_contrasts"]
        if r["scope"] == "portfolio_oos_conservative"
    }
    contrast_rows = []
    for a_name, b_name in desired_pairs:
        if (a_name, b_name) not in contrasts_by:
            continue
        r = contrasts_by[(a_name, b_name)]
        wins = int(round(r["win_rate"] * r["n_days"]))
        contrast_rows.append({
            "pair": f"{_short_strategy(a_name)} − {_short_strategy(b_name)}",
            "diff": _fmt_num(r["mean_diff_bps_day"], 2, signed=True, commas=True),
            "se": _fmt_num(r["hac_se_bps_day"], 2, commas=True),
            "ci": _fmt_ci([r["ci95_low_bps_day"], r["ci95_high_bps_day"]], 2, commas=True),
            "t": f"{r['t_stat_hac']:+.2f}",
            "p": f"{r['p_value_two_sided']:.4f}",
            "win": f"{wins}/{r['n_days']} ({100.0 * r['win_rate']:.0f}%)",
            "sig": r["p_value_two_sided"] < 0.05,
        })

    tardis_cons = market["tardis_l2_conservative"]
    tardis_by = {r["strategy"]: r for r in tardis_cons}
    tardis_rows = []
    for row in tardis_cons:
        strat = row["strategy"]
        tardis_rows.append({
            "strategy": _short_strategy(strat),
            "mean": _fmt_num(row["mean_net_pnl_bps_day"], 2, commas=True),
            "edge": _fmt_num(row["net_pnl_bps_notional"], 3),
            "fills": _fmt_int(row["total_maker_fills"]),
            "pickoffs": _fmt_int(row["total_pickoff_fills"]),
            "highlight": strat == "M1_PublicHMM_CJ",
        })

    m1 = oos_cons_by["M1_PublicHMM_CJ"]
    m2 = oos_cons_by["M2_ExecFeedbackHMM_CJ"]
    b3 = oos_cons_by["B3_AdaptiveEWMA_CJ"]
    b1 = oos_cons_by["B1_AvellanedaStoikov"]
    b0 = oos_cons_by["B0_StaticTouch"]
    c_m1_b3 = contrasts_by[("M1_PublicHMM_CJ", "B3_AdaptiveEWMA_CJ")]
    c_m1_b1 = contrasts_by[("M1_PublicHMM_CJ", "B1_AvellanedaStoikov")]
    c_m2_m1 = contrasts_by[("M2_ExecFeedbackHMM_CJ", "M1_PublicHMM_CJ")]

    se_ratio = b3["hac_se_bps_day"] / m1["hac_se_bps_day"]
    # The summary stores annualized Sharpe, sqrt(365) * mean / std, but not the daily std.
    b3_std, m1_std = (
        math.sqrt(365.0) * r["mean_net_pnl_bps_day"] / r["annualized_sharpe"] for r in (b3, m1)
    )
    dd_cut_pct = 100.0 * (1.0 - m1["max_drawdown_bps"] / b3["max_drawdown_bps"])
    tardis_m1_b3 = abs(tardis_by["B3_AdaptiveEWMA_CJ"]["mean_net_pnl_bps_day"]) / abs(
        tardis_by["M1_PublicHMM_CJ"]["mean_net_pnl_bps_day"]
    )
    tardis_m1_b1 = abs(tardis_by["B1_AvellanedaStoikov"]["mean_net_pnl_bps_day"]) / abs(
        tardis_by["M1_PublicHMM_CJ"]["mean_net_pnl_bps_day"]
    )

    qt_b0 = oos_opt_by["B0_StaticTouch"]["net_pnl_bps_notional"] - b0["net_pnl_bps_notional"]
    qt_b3 = oos_opt_by["B3_AdaptiveEWMA_CJ"]["net_pnl_bps_notional"] - b3["net_pnl_bps_notional"]
    qt_m1 = oos_opt_by["M1_PublicHMM_CJ"]["net_pnl_bps_notional"] - m1["net_pnl_bps_notional"]

    lat_by = {(r["strategy"], int(r["latency_ms"])): r for r in market["latency_sensitivity"]}
    m1_l0 = lat_by[("M1_PublicHMM_CJ", 0)]
    m1_l250 = lat_by[("M1_PublicHMM_CJ", 250)]
    b3_l0 = lat_by[("B3_AdaptiveEWMA_CJ", 0)]
    b3_l250 = lat_by[("B3_AdaptiveEWMA_CJ", 250)]
    m1_pick_pct_250 = 100.0 * m1_l250["total_pickoff_fills"] / m1_l250["total_maker_fills"]

    fee_by = {(r["strategy"], float(r["maker_fee_bps"])): r for r in market["maker_fee_sensitivity"]}
    m1_reb = fee_by[("M1_PublicHMM_CJ", -0.5)]
    m1_fee2 = fee_by[("M1_PublicHMM_CJ", 2.0)]
    b0_fee2 = fee_by[("B0_StaticTouch", 2.0)]

    sol_by = {r["strategy"]: r for r in market["by_symbol_oos_conservative"]["SOLUSDT"]}
    sol_m2_m1 = (
        sol_by["M2_ExecFeedbackHMM_CJ"]["mean_net_pnl_bps_day"]
        - sol_by["M1_PublicHMM_CJ"]["mean_net_pnl_bps_day"]
    )

    return {
        "n_symbols": n_sym,
        "n_binance_asset_days": n_sym * (n_train + n_val + n_oos),
        "n_oos_days": n_oos,
        "n_oos_asset_days": n_sym * n_oos,
        "n_tardis_asset_days": n_sym * n_tardis,
        "train_span": _fmt_date_span(splits["train"]),
        "val_span": _fmt_date_span(splits["val"]),
        "oos_span": _fmt_date_span(splits["oos"]),
        "tardis_span": ", ".join(splits["tardis_l2"]),
        "gamma": f"{market['frozen_strategy_params']['gamma']:.2f}",
        "latency_ms": str(market["base_config"]["latency_ms"]),
        "maker_fee_bps": f"{market['base_config']['maker_fee_bps']:.0f}",
        "taker_fee_bps": f"{market['base_config']['taker_fee_bps']:.1f}",
        "order_notional": f"${market['base_config']['order_notional_usd']:,.0f}",
        "max_clips": str(market["base_config"]["max_inventory_clips"]),
        "max_recon_err": f"{market['max_reconciliation_error_bps_day']:.2e}",
        "cal_rows": cal_rows,
        "as_ratio_min": f"{min(ratios):.1f}×",
        "as_ratio_max": f"{max(ratios):.1f}×",
        "oos_rows": oos_rows,
        "contrast_rows": contrast_rows,
        "tardis_rows": tardis_rows,
        "m1_mean": _fmt_num(m1["mean_net_pnl_bps_day"], 2, commas=True),
        "m1_se": _fmt_num(m1["hac_se_bps_day"], 2),
        "m1_dd": _fmt_num(m1["max_drawdown_bps"], 1, commas=True),
        "b3_mean": _fmt_num(b3["mean_net_pnl_bps_day"], 2, commas=True),
        "b3_se": _fmt_num(b3["hac_se_bps_day"], 2),
        "b3_dd": _fmt_num(b3["max_drawdown_bps"], 1, commas=True),
        "b1_mean": _fmt_num(b1["mean_net_pnl_bps_day"], 2, commas=True),
        "se_ratio": f"{se_ratio:.1f}×",
        "b3_std": _fmt_num(b3_std, 2),
        "m1_std": _fmt_num(m1_std, 2),
        "std_ratio": f"{b3_std / m1_std:.1f}×",
        "dd_cut_pct": f"{dd_cut_pct:.0f}%",
        "m1_b3_diff": _fmt_num(c_m1_b3["mean_diff_bps_day"], 2, signed=True),
        "m1_b1_diff": _fmt_num(c_m1_b1["mean_diff_bps_day"], 2, signed=True),
        "m1_b1_p": f"{c_m1_b1['p_value_two_sided']:.4f}",
        "m2_m1_diff": _fmt_num(c_m2_m1["mean_diff_bps_day"], 2, signed=True),
        "m2_m1_ci": _fmt_ci([c_m2_m1["ci95_low_bps_day"], c_m2_m1["ci95_high_bps_day"]], 2),
        "m2_m1_p": f"{c_m2_m1['p_value_two_sided']:.2f}",
        "m2_m1_edge": _fmt_num(m2["net_pnl_bps_notional"] - m1["net_pnl_bps_notional"], 3, signed=True),
        "sol_m2_m1": _fmt_num(sol_m2_m1, 2, signed=True),
        "sol_m2_mean": _fmt_num(sol_by["M2_ExecFeedbackHMM_CJ"]["mean_net_pnl_bps_day"], 2),
        "sol_m1_mean": _fmt_num(sol_by["M1_PublicHMM_CJ"]["mean_net_pnl_bps_day"], 2),
        "tardis_m1_b3": f"{tardis_m1_b3:.1f}×",
        "tardis_m1_b1": f"{tardis_m1_b1:.0f}×",
        "tardis_m1_mean": _fmt_num(tardis_by["M1_PublicHMM_CJ"]["mean_net_pnl_bps_day"], 2),
        "tardis_b3_mean": _fmt_num(tardis_by["B3_AdaptiveEWMA_CJ"]["mean_net_pnl_bps_day"], 2),
        "tardis_b1_mean": _fmt_num(tardis_by["B1_AvellanedaStoikov"]["mean_net_pnl_bps_day"], 2, commas=True),
        "qt_b0": f"{qt_b0:.2f}",
        "qt_b3": f"{qt_b3:.2f}",
        "qt_m1": f"{qt_m1:.2f}",
        "b0_cons_edge": f"{b0['net_pnl_bps_notional']:.3f}",
        "b0_opt_edge": f"{oos_opt_by['B0_StaticTouch']['net_pnl_bps_notional']:.3f}",
        "b3_cons_edge": f"{b3['net_pnl_bps_notional']:.3f}",
        "b3_opt_edge": f"{oos_opt_by['B3_AdaptiveEWMA_CJ']['net_pnl_bps_notional']:.3f}",
        "m1_cons_edge": f"{m1['net_pnl_bps_notional']:.3f}",
        "m1_opt_edge": f"{oos_opt_by['M1_PublicHMM_CJ']['net_pnl_bps_notional']:.3f}",
        "m1_l0_pnl": _fmt_num(m1_l0["mean_net_pnl_bps_day"], 2),
        "m1_l250_pnl": _fmt_num(m1_l250["mean_net_pnl_bps_day"], 2),
        "m1_l250_pickoffs": _fmt_int(m1_l250["total_pickoff_fills"]),
        "m1_l250_fills": _fmt_int(m1_l250["total_maker_fills"]),
        "m1_l250_pick_pct": f"{m1_pick_pct_250:.1f}%",
        "b3_l0_pnl": _fmt_num(b3_l0["mean_net_pnl_bps_day"], 2),
        "b3_l250_pnl": _fmt_num(b3_l250["mean_net_pnl_bps_day"], 2),
        "m1_reb_pnl": _fmt_num(m1_reb["mean_net_pnl_bps_day"], 2),
        "m1_reb_edge": f"{m1_reb['net_pnl_bps_notional']:.3f}",
        "m1_fee2_pnl": _fmt_num(m1_fee2["mean_net_pnl_bps_day"], 1, commas=True),
        "b0_fee2_pnl": _fmt_num(b0_fee2["mean_net_pnl_bps_day"], 1, commas=True),
    }


def _build_cpp_payload(cpp_raw: dict[str, Any]) -> dict[str, Any]:
    l1 = cpp_raw["binance_l1_day"]
    l2 = cpp_raw["tardis_l2_day"]
    l1_sum = l1["summary"]
    l2_sum = l2["summary"]
    l1_m1 = l1["strategies"]["M1_PublicHMM_CJ"]
    l1_m2 = l1["strategies"]["M2_ExecFeedbackHMM_CJ"]
    l1_b1 = l1["strategies"]["B1_AvellanedaStoikov"]
    l1_pre = l1["precomputed_quotes_kernel"]
    l1_idx = l1["build_replay_index"]
    l2_m1 = l2["strategies"]["M1_PublicHMM_CJ"]
    l2_b1 = l2["strategies"]["B1_AvellanedaStoikov"]

    rows = [
        {
            "workload": f"Binance L1 {l1['symbol']} {l1['date']} (B0..M2 ladder)",
            "events": _fmt_int(l1["total_events"]),
            "py_ms": f"{l1_sum['total_ladder_python_ms']:,.1f}",
            "cpp_ms": f"{l1_sum['total_ladder_cpp_ms']:,.1f}",
            "fast_ms": f"{l1_sum['total_ladder_cpp_fast_ms']:,.1f}",
            "speedup": f"{l1_sum['overall_ladder_speedup_x']:.1f}× / {l1_sum['overall_ladder_fast_speedup_x']:.1f}×",
            "peak": f"{l1_b1['cpp_fast_events_per_sec'] / 1e6:.1f}M/s",
            "diff": f"{l1_sum['max_py_vs_cpp_diff']:.1f}",
            "highlight": True,
        },
        {
            "workload": "Binance L1 M1_PublicHMM_CJ",
            "events": _fmt_int(l1["total_events"]),
            "py_ms": f"{l1_m1['python_ms']:,.1f}",
            "cpp_ms": f"{l1_m1['cpp_ms']:,.1f}",
            "fast_ms": f"{l1_m1['cpp_fast_ms']:,.1f}",
            "speedup": f"{l1_m1['speedup_x']:.1f}× / {l1_m1['speedup_fast_x']:.1f}×",
            "peak": f"{l1_m1['cpp_fast_events_per_sec'] / 1e6:.1f}M/s",
            "diff": f"{l1_m1['max_py_vs_cpp_diff']:.1f}",
            "highlight": False,
        },
        {
            "workload": "Binance L1 M2_ExecFeedbackHMM_CJ",
            "events": _fmt_int(l1["total_events"]),
            "py_ms": f"{l1_m2['python_ms']:,.1f}",
            "cpp_ms": f"{l1_m2['cpp_ms']:,.1f}",
            "fast_ms": f"{l1_m2['cpp_fast_ms']:,.1f}",
            "speedup": f"{l1_m2['speedup_x']:.1f}× / {l1_m2['speedup_fast_x']:.1f}×",
            "peak": f"{l1_m2['cpp_fast_events_per_sec'] / 1e6:.1f}M/s",
            "diff": f"{l1_m2['max_py_vs_cpp_diff']:.1f}",
            "highlight": False,
        },
        {
            "workload": "Binance L1 replay_precomputed_quotes_cpp",
            "events": _fmt_int(l1["total_events"]),
            "py_ms": f"{l1_pre['python_ms']:,.1f}",
            "cpp_ms": "—",
            "fast_ms": f"{l1_pre['cpp_fast_ms']:,.1f}",
            "speedup": f"— / {l1_pre['speedup_fast_x']:.1f}×",
            "peak": f"{l1_pre['cpp_fast_events_per_sec'] / 1e6:.1f}M/s",
            "diff": f"{l1_pre['max_py_vs_cpp_diff']:.1f}",
            "highlight": False,
        },
        {
            "workload": "Binance L1 build_replay_index",
            "events": _fmt_int(l1["total_events"]),
            "py_ms": f"{l1_idx['python_ms']:,.1f}",
            "cpp_ms": f"{l1_idx['cpp_ms']:,.1f}",
            "fast_ms": "—",
            "speedup": f"{l1_idx['speedup_x']:.1f}×",
            "peak": f"{l1_idx['cpp_events_per_sec'] / 1e6:.1f}M/s",
            "diff": f"{l1_idx['max_array_diff']:.1f}",
            "highlight": False,
        },
        {
            "workload": f"Tardis 5-L2 {l2['symbol']} {l2['date']} (B0..M2 ladder)",
            "events": _fmt_int(l2["total_events"]),
            "py_ms": f"{l2_sum['total_ladder_python_ms']:,.1f}",
            "cpp_ms": f"{l2_sum['total_ladder_cpp_ms']:,.1f}",
            "fast_ms": f"{l2_sum['total_ladder_cpp_fast_ms']:,.1f}",
            "speedup": f"{l2_sum['overall_ladder_speedup_x']:.1f}× / {l2_sum['overall_ladder_fast_speedup_x']:.1f}×",
            "peak": f"{l2_b1['cpp_fast_events_per_sec'] / 1e6:.1f}M/s",
            "diff": f"{l2_sum['max_py_vs_cpp_diff']:.1f}",
            "highlight": True,
        },
        {
            "workload": "Tardis 5-L2 M1_PublicHMM_CJ",
            "events": _fmt_int(l2["total_events"]),
            "py_ms": f"{l2_m1['python_ms']:,.1f}",
            "cpp_ms": f"{l2_m1['cpp_ms']:,.1f}",
            "fast_ms": f"{l2_m1['cpp_fast_ms']:,.1f}",
            "speedup": f"{l2_m1['speedup_x']:.1f}× / {l2_m1['speedup_fast_x']:.1f}×",
            "peak": f"{l2_m1['cpp_events_per_sec'] / 1e6:.1f}M/s",
            "diff": f"{l2_m1['max_py_vs_cpp_diff']:.1f}",
            "highlight": False,
        },
    ]

    return {
        "rows": rows,
        "l1_speedup": f"{l1_sum['overall_ladder_speedup_x']:.1f}×",
        "l1_fast_speedup": f"{l1_sum['overall_ladder_fast_speedup_x']:.1f}×",
        "l2_speedup": f"{l2_sum['overall_ladder_speedup_x']:.1f}×",
        "l2_fast_speedup": f"{l2_sum['overall_ladder_fast_speedup_x']:.1f}×",
        "m1_ev_s": f"{l1_m1['cpp_fast_events_per_sec'] / 1e6:.1f}M",
        "l1_recon_usd": f"{l1_sum['max_reconciliation_error_usd']:.2e}",
        "l2_recon_usd": f"{l2_sum['max_reconciliation_error_usd']:.2e}",
        "max_diff": f"{max(l1_sum['max_py_vs_cpp_diff'], l2_sum['max_py_vs_cpp_diff']):.1f}",
    }


def _build_alpha_payload(
    ms: dict[str, Any], ic_rows_raw: list[dict[str, str]]
) -> dict[str, Any]:
    splits = ms["splits"]
    ic_5s = {
        (r["symbol"], r["signal_name"]): r
        for r in ic_rows_raw
        if int(r["horizon_ms"]) == 5000
    }
    ic_rows = []
    for sym in ms["symbols"]:
        leg = ic_5s[(sym, "legacy_l1_ofi")]
        own = ic_5s[(sym, "own_ofi_hawkes")]
        comb = ic_5s[(sym, "combined_alpha")]
        ll = ic_5s.get((sym, "btc_lead_lag_only"))
        ll_str = (
            f"{float(ll['mean_daily_ic']):+.4f} ({float(ll['t_stat_daily_hac']):+.2f})"
            if ll is not None
            else "—"
        )
        ic_rows.append({
            "symbol": sym,
            "legacy": f"{float(leg['mean_daily_ic']):+.4f}",
            "lead_lag": ll_str,
            "own": f"{float(own['mean_daily_ic']):+.4f}",
            "combined": f"{float(comb['mean_daily_ic']):+.4f}",
            "t_p": f"{float(comb['t_stat_daily_hac']):+.2f} ({_fmt_pval(float(comb['p_value_two_sided']))})",
            "d10_d1": f"{float(comb['top_minus_bottom_decile_bps']):+.3f}",
        })

    cons_by = {r["strategy"]: r for r in ms["portfolio_oos_conservative"]}
    opt_by = {r["strategy"]: r for r in ms["portfolio_oos_optimistic"]}
    keep_strats = [
        "B3_AdaptiveEWMA_CJ",
        "M1_PublicHMM_CJ",
        "M2_ExecFeedbackHMM_CJ",
        "M3_LeadLagHMM_CJ",
        "M4_AsymSkewLeadLagHMM_CJ",
    ]
    oos_rows = []
    for strat in keep_strats:
        rc = cons_by[strat]
        ro = opt_by[strat]
        oos_rows.append({
            "strategy": _short_strategy(strat),
            "cons_mean": _fmt_num(rc["mean_net_pnl_bps_day"], 2, commas=True),
            "cons_se": _fmt_num(rc["hac_se_bps_day"], 2),
            "cons_dd": _fmt_num(rc["max_drawdown_bps"], 1, commas=True),
            "cons_edge": _fmt_num(rc["net_pnl_bps_notional"], 3),
            "opt_mean": _fmt_num(ro["mean_net_pnl_bps_day"], 2, signed=True, commas=True),
            "opt_edge": _fmt_num(ro["net_pnl_bps_notional"], 3, signed=True),
            "opt_mk5s": _fmt_num(ro["markout_bps_notional"], 3, signed=True),
            "highlight": strat in ("M3_LeadLagHMM_CJ", "M4_AsymSkewLeadLagHMM_CJ"),
        })

    c_cons = {
        (r["strategy_a"], r["strategy_b"]): r
        for r in ms["paired_contrasts"]
        if r["scope"] == "portfolio_all_conservative"
    }
    c_opt = {
        (r["strategy_a"], r["strategy_b"]): r
        for r in ms["paired_contrasts"]
        if r["scope"] == "portfolio_all_optimistic"
    }
    m1_b3 = c_cons[("M1_PublicHMM_CJ", "B3_AdaptiveEWMA_CJ")]
    m3_m1 = c_cons[("M3_LeadLagHMM_CJ", "M1_PublicHMM_CJ")]
    m4_m3 = c_cons[("M4_AsymSkewLeadLagHMM_CJ", "M3_LeadLagHMM_CJ")]
    m4_b3 = c_cons[("M4_AsymSkewLeadLagHMM_CJ", "B3_AdaptiveEWMA_CJ")]
    m2_m1 = c_cons[("M2_ExecFeedbackHMM_CJ", "M1_PublicHMM_CJ")]
    m4_m3_opt = c_opt[("M4_AsymSkewLeadLagHMM_CJ", "M3_LeadLagHMM_CJ")]
    m2_m1_opt = c_opt[("M2_ExecFeedbackHMM_CJ", "M1_PublicHMM_CJ")]

    b3_c = cons_by["B3_AdaptiveEWMA_CJ"]
    m4_c = cons_by["M4_AsymSkewLeadLagHMM_CJ"]
    m3_o = opt_by["M3_LeadLagHMM_CJ"]
    m4_o = opt_by["M4_AsymSkewLeadLagHMM_CJ"]
    dd_cut = 100.0 * (1.0 - m4_c["max_drawdown_bps"] / b3_c["max_drawdown_bps"])
    se_ratio = b3_c["hac_se_bps_day"] / m4_c["hac_se_bps_day"]

    reg_opt = {
        reg: {r["strategy"]: r for r in rows}
        for reg, rows in ms["by_regime_oos_optimistic"].items()
    }
    rcounts = ms["regime_counts"]

    return {
        "n_total_asset_days": ms["n_total_asset_days"],
        "n_oos_days": ms["n_oos_calendar_days"],
        "n_oos_asset_days": ms["n_oos_asset_days"],
        "train_span": _fmt_date_span(splits["train"]),
        "val_span": _fmt_date_span(splits["val"]),
        "oos_span": _fmt_date_span(splits["oos"]),
        "elapsed_s": f"{ms['elapsed_seconds']:.1f}s",
        "max_recon_err": f"{ms['max_reconciliation_error_bps_day']:.2e}",
        "gamma": f"{ms['validation_selection']['frozen_gamma']:.2f}",
        "dir_pull_z": f"{ms['validation_selection']['frozen_dir_pull_alpha_z']:.2f}",
        "n_crash": str(rcounts["crash"]),
        "n_trend": str(rcounts["trend_squeeze"]),
        "n_calm": str(rcounts["calm"]),
        "ic_rows": ic_rows,
        "btc_ic": f"{float(ic_5s[('BTCUSDT', 'combined_alpha')]['mean_daily_ic']):+.4f}",
        "eth_ic": f"{float(ic_5s[('ETHUSDT', 'combined_alpha')]['mean_daily_ic']):+.4f}",
        "eth_ll_ic": f"{float(ic_5s[('ETHUSDT', 'btc_lead_lag_only')]['mean_daily_ic']):+.4f}",
        "sol_ic": f"{float(ic_5s[('SOLUSDT', 'combined_alpha')]['mean_daily_ic']):+.4f}",
        "oos_rows": oos_rows,
        "m1_b3_diff": _fmt_num(m1_b3["mean_diff_bps_day"], 2, signed=True),
        "m1_b3_t": f"{m1_b3['t_stat_hac']:+.2f}",
        "m1_b3_p": _fmt_pval(m1_b3["p_value_two_sided"]),
        "m3_m1_diff": _fmt_num(m3_m1["mean_diff_bps_day"], 2, signed=True),
        "m3_m1_t": f"{m3_m1['t_stat_hac']:+.2f}",
        "m3_m1_p": _fmt_pval(m3_m1["p_value_two_sided"]),
        "m4_m3_diff": _fmt_num(m4_m3["mean_diff_bps_day"], 2, signed=True),
        "m4_m3_t": f"{m4_m3['t_stat_hac']:+.2f}",
        "m4_m3_p": _fmt_pval(m4_m3["p_value_two_sided"]),
        "m4_b3_diff": _fmt_num(m4_b3["mean_diff_bps_day"], 2, signed=True),
        "m4_b3_t": f"{m4_b3['t_stat_hac']:+.2f}",
        "m4_b3_p": _fmt_pval(m4_b3["p_value_two_sided"]),
        "m4_b3_win": f"{int(round(m4_b3['win_rate'] * m4_b3['n_days']))}/{m4_b3['n_days']}",
        "m4_dd_cut": f"{dd_cut:.0f}%",
        "m4_se_ratio": f"{se_ratio:.1f}×",
        "m3_opt_mean": _fmt_num(m3_o["mean_net_pnl_bps_day"], 2, signed=True),
        "m3_opt_edge": _fmt_num(m3_o["net_pnl_bps_notional"], 3, signed=True),
        "m4_opt_mean": _fmt_num(m4_o["mean_net_pnl_bps_day"], 2, signed=True),
        "m4_opt_edge": _fmt_num(m4_o["net_pnl_bps_notional"], 3, signed=True),
        "m4_opt_mk5s": _fmt_num(m4_o["markout_bps_notional"], 3, signed=True),
        "m4_m3_opt_diff": _fmt_num(m4_m3_opt["mean_diff_bps_day"], 2, signed=True),
        "m4_m3_opt_t": f"{m4_m3_opt['t_stat_hac']:+.2f}",
        "m2_m1_cons_diff": _fmt_num(m2_m1["mean_diff_bps_day"], 2, signed=True),
        "m2_m1_cons_t": f"{m2_m1['t_stat_hac']:+.2f}",
        "m2_m1_cons_p": f"{m2_m1['p_value_two_sided']:.3f}",
        "m2_m1_cons_win": f"{int(round(m2_m1['win_rate'] * m2_m1['n_days']))}/{m2_m1['n_days']}",
        "m2_m1_opt_diff": _fmt_num(m2_m1_opt["mean_diff_bps_day"], 2, signed=True),
        "m2_m1_opt_p": f"{m2_m1_opt['p_value_two_sided']:.3f}",
        "m4_crash_opt": _fmt_num(reg_opt["crash"]["M4_AsymSkewLeadLagHMM_CJ"]["mean_net_pnl_bps_day"], 2, signed=True),
        "m4_trend_opt": _fmt_num(reg_opt["trend_squeeze"]["M4_AsymSkewLeadLagHMM_CJ"]["mean_net_pnl_bps_day"], 2, signed=True),
        "m4_calm_opt": _fmt_num(reg_opt["calm"]["M4_AsymSkewLeadLagHMM_CJ"]["mean_net_pnl_bps_day"], 2, signed=True),
    }


def _build_frontier_payload(bf: dict[str, Any]) -> dict[str, Any]:
    bridge_rows = []
    for idx, row in enumerate(bf["component_attribution_bridge"]):
        bridge_rows.append({
            "stage": row["stage"],
            "edge": _fmt_num(row["net_pnl_bps_notional"], 3, signed=True),
            "d_edge": "—" if idx == 0 else _fmt_num(row["delta_bps_notional"], 3, signed=True),
            "pnl": _fmt_num(row["mean_net_pnl_bps_day"], 2, signed=True, commas=True),
            "d_pnl": "—" if idx == 0 else _fmt_num(row["delta_bps_day"], 2, signed=True, commas=True),
            "crosses": "Yes" if row["crosses_breakeven"] else "No",
            "highlight": bool(row["crosses_breakeven"]),
        })

    cells_by = {
        (c["strategy"], c["fill_model"], int(c["latency_ms"]), float(c["maker_fee_bps"])): c
        for c in bf["cells"]
    }
    m4_c_best = cells_by[("M4_AsymSkewLeadLagHMM_CJ", "conservative", 0, -1.0)]
    m4_o_5_0 = cells_by[("M4_AsymSkewLeadLagHMM_CJ", "optimistic", 5, 0.0)]
    m4_o_5_reb = cells_by[("M4_AsymSkewLeadLagHMM_CJ", "optimistic", 5, -0.5)]
    m4_c_5_0 = cells_by[("M4_AsymSkewLeadLagHMM_CJ", "conservative", 5, 0.0)]
    queue_tax = m4_o_5_0["net_pnl_bps_notional"] - m4_c_5_0["net_pnl_bps_notional"]

    return {
        "n_cells": bf["n_frontier_cells"],
        "n_positive": bf["n_positive_cells"],
        "max_recon_err": f"{bf['max_reconciliation_error_bps_day']:.2e}",
        "bridge_rows": bridge_rows,
        "queue_tax": f"{queue_tax:.2f}",
        "m4_cons_best_edge": _fmt_num(m4_c_best["net_pnl_bps_notional"], 3, signed=True),
        "m4_cons_best_pnl": _fmt_num(m4_c_best["mean_net_pnl_bps_day"], 2, signed=True),
        "m4_cons_best_win": f"{100.0 * m4_c_best['daily_win_rate']:.1f}%",
        "m4_cons_best_be": _fmt_num(m4_c_best["breakeven_maker_fee_bps"], 3, signed=True),
        "m4_opt_5_0_edge": _fmt_num(m4_o_5_0["net_pnl_bps_notional"], 3, signed=True),
        "m4_opt_5_0_pnl": _fmt_num(m4_o_5_0["mean_net_pnl_bps_day"], 2, signed=True),
        "m4_opt_5_reb_edge": _fmt_num(m4_o_5_reb["net_pnl_bps_notional"], 3, signed=True),
        "m4_opt_5_reb_pnl": _fmt_num(m4_o_5_reb["mean_net_pnl_bps_day"], 2, signed=True),
    }


def build_payload() -> dict[str, Any]:
    """Load all verified metrics from results/ and construct the Typst payload."""
    required_files = [
        RESULTS_DIR / "core_benchmarks.json",
        RESULTS_DIR / "bayes_adaptive" / "baseline_reconciliation.json",
        RESULTS_DIR / "bayes_adaptive" / "phase_boundary.csv",
        RESULTS_DIR / "market" / "summary.json",
        RESULTS_DIR / "market" / "cpp_benchmark.json",
        RESULTS_DIR / "market" / "multi_regime_summary.json",
        RESULTS_DIR / "market" / "multi_regime_alpha_ic.csv",
        RESULTS_DIR / "market" / "breakeven_frontier.json",
        RESULTS_DIR / "market" / "figures" / "fig1_markout_asymmetry.png",
        RESULTS_DIR / "market" / "figures" / "fig2_oos_pnl_waterfall.png",
        RESULTS_DIR / "market" / "figures" / "fig3_latency_fee_sensitivity.png",
        RESULTS_DIR / "market" / "figures" / "fig4_hmm_regime_dynamics.png",
        RESULTS_DIR / "market" / "figures" / "fig5_multi_regime_alpha.png",
        RESULTS_DIR / "market" / "figures" / "fig6_breakeven_frontier.png",
    ]
    missing = [str(p.relative_to(REPO_ROOT)) for p in required_files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required result artifacts: {missing}")

    core = _load_json(RESULTS_DIR / "core_benchmarks.json")
    recon = _load_json(RESULTS_DIR / "bayes_adaptive" / "baseline_reconciliation.json")
    phase_rows = _load_csv_rows(RESULTS_DIR / "bayes_adaptive" / "phase_boundary.csv")
    market = _load_json(RESULTS_DIR / "market" / "summary.json")
    cpp_raw = _load_json(RESULTS_DIR / "market" / "cpp_benchmark.json")
    ms = _load_json(RESULTS_DIR / "market" / "multi_regime_summary.json")
    ic_rows = _load_csv_rows(RESULTS_DIR / "market" / "multi_regime_alpha_ic.csv")
    bf = _load_json(RESULTS_DIR / "market" / "breakeven_frontier.json")

    return {
        "core": _build_core_payload(core),
        "bayes": _build_bayes_payload(recon, phase_rows),
        "market": _build_market_payload(market),
        "cpp": _build_cpp_payload(cpp_raw),
        "alpha": _build_alpha_payload(ms, ic_rows),
        "frontier": _build_frontier_payload(bf),
    }


def compile_pdf(out_path: Path, payload: dict[str, Any]) -> bytes:
    """Compile report/paper.typ to PDF bytes using Typst's embedded fonts."""
    try:
        import typst
    except ImportError as exc:
        raise SystemExit(
            "The 'typst' Python package is required to compile the PDF.\n"
            "Run with: uvx --from typst python report/build_pdf.py\n"
            "Or install: pip install typst"
        ) from exc

    sys_inputs = {"data": json.dumps(payload, sort_keys=True, ensure_ascii=False)}
    pdf_bytes: bytes = typst.compile(
        input=str(PAPER_TYP),
        root=str(REPO_ROOT),
        ignore_system_fonts=True,
        sys_inputs=sys_inputs,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".pdf.tmp")
    tmp_path.write_bytes(pdf_bytes)
    tmp_path.replace(out_path)
    return pdf_bytes


def render_preview(pdf_path: Path, preview_dir: Path, scale: float = 2.0) -> list[Path]:
    """Render each page of the generated PDF to PNG using pypdfium2 + Pillow."""
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise SystemExit(
            "Rendering previews requires 'pypdfium2' and 'pillow' (pip install pypdfium2 pillow)."
        ) from exc

    preview_dir.mkdir(parents=True, exist_ok=True)
    for existing in preview_dir.glob("page_*.png"):
        existing.unlink()
    doc = pdfium.PdfDocument(str(pdf_path))
    outputs: list[Path] = []
    for idx in range(len(doc)):
        page = doc[idx]
        bitmap = page.render(scale=scale)
        pil_img = bitmap.to_pil()
        out_file = preview_dir / f"page_{idx + 1:02d}.png"
        pil_img.save(out_file)
        outputs.append(out_file)
        page.close()
    doc.close()
    return outputs


def _inspect_pdf(pdf_path: Path) -> int | None:
    """Return page count and verify zero unexpanded template tokens (when pypdfium2 is available)."""
    try:
        import pypdfium2 as pdfium
    except ImportError:
        return None
    doc = pdfium.PdfDocument(str(pdf_path))
    count = len(doc)
    forbidden_tokens = ("#core.", "#bayes.", "#mkt.", "#cpp.", "#alpha.", "#front.")
    for idx in range(count):
        page = doc[idx]
        textpage = page.get_textpage()
        page_text = textpage.get_text_bounded()
        textpage.close()
        page.close()
        for token in forbidden_tokens:
            if token in page_text:
                doc.close()
                raise SystemExit(
                    f"Unexpanded template token '{token}' detected on page {idx + 1} of {pdf_path}"
                )
    doc.close()
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the publication-grade research PDF from verified results/."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="Destination PDF path (default: report/Cost_of_Learning_to_Trade.pdf).",
    )
    parser.add_argument(
        "--check-determinism",
        action="store_true",
        help="Compile twice and assert identical SHA-256 hashes.",
    )
    parser.add_argument(
        "--render-preview",
        type=Path,
        default=None,
        help="Optional directory to render PNG previews of every PDF page (requires pypdfium2).",
    )
    args = parser.parse_args(argv)

    payload = build_payload()
    pdf_bytes = compile_pdf(args.out, payload)
    digest = hashlib.sha256(pdf_bytes).hexdigest()

    if args.check_determinism:
        second_bytes = compile_pdf(args.out, payload)
        second_digest = hashlib.sha256(second_bytes).hexdigest()
        if digest != second_digest:
            raise SystemExit(
                f"Non-deterministic PDF output: {digest[:16]} != {second_digest[:16]}"
            )

    size_bytes = len(pdf_bytes)
    if size_bytes > MAX_PDF_BYTES:
        raise SystemExit(
            f"PDF size {size_bytes / 1e6:.2f} MB exceeds {MAX_PDF_BYTES / 1e6:.2f} MB ceiling"
        )

    pages = _inspect_pdf(args.out)
    page_str = f"{pages} pages" if pages is not None else "pages=unknown"
    print(
        f"Built {args.out.relative_to(REPO_ROOT) if args.out.is_relative_to(REPO_ROOT) else args.out} "
        f"({size_bytes / 1024:.1f} KB, {page_str}, sha256={digest[:16]})"
    )

    if args.render_preview is not None:
        rendered = render_preview(args.out, args.render_preview)
        print(f"Rendered {len(rendered)} preview PNG(s) to {args.render_preview}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
