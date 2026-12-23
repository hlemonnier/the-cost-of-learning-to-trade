"""Rao-Blackwellized evaluator and phase-boundary study for Bayes-adaptive MM.

Provides:
1. Paired common-random-number Monte Carlo evaluation with exact zero-mean
   martingale control variates and exact Rao-Blackwellized conditional
   expectations (eliminating ~90% of step-return noise, ~3.3x smaller SE).
2. Baseline reconciliation for the original two-persistence study
   ``theta=0.35, kappas=(0.002, 0.10), T=30, qmax=2``, decomposing the true
   ``bayes - weighted_q`` gain into common-action hedging vs active model
   learning.
3. Exact zero-variance DP phase-boundary sweeps across ``(theta, kappa, T)``
   and ``regime_mode in {"symmetric", "benign_toxic"}``.
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import ndtri, xlogy
from scipy.stats import t as student_t

from ..model import (
    ACTIONS,
    CP,
    CT,
    DEPTH,
    LAMBDA,
    MU,
    SIGMA,
    H,
    K,
    fill_probability,
)
from ..numerics import stable_argmax
from .solver import (
    REGIME_MODES,
    BayesAdaptiveResult,
    JointSolverSpec,
    _regime_rhos,
    filter_step_general,
    solve_bayes_adaptive,
)

EVAL_POLICIES = (
    "bayes",
    "weighted_q",
    "frozen_model",
    "no_feedback",
    "known_parameter",
)
EVAL_CONTRASTS = (
    ("bayes", "weighted_q"),
    ("bayes", "frozen_model"),
    ("frozen_model", "weighted_q"),
    ("bayes", "no_feedback"),
    ("known_parameter", "bayes"),
    ("known_parameter", "weighted_q"),
)


def _generate_general_tapes(
    episodes: int,
    horizon: int,
    theta: float,
    kappa: float,
    seed: list[int] | int,
    regime_mode: str = "symmetric",
) -> dict[str, np.ndarray]:
    """Generate paired exogenous market tapes supporting both regime modes."""
    if regime_mode not in REGIME_MODES:
        raise ValueError(f"regime_mode must be one of {REGIME_MODES}")
    root = np.random.SeedSequence(seed)
    rx, rh, rz, rb, ra = (np.random.default_rng(s) for s in root.spawn(5))
    x = np.zeros((episodes, horizon + 1), dtype=np.int8)
    x_u = rx.random((episodes, horizon))
    cum_k = np.cumsum(K, axis=1)
    for t in range(horizon):
        x[:, t + 1] = np.sum(x_u[:, t, None] > cum_k[x[:, t] + 1], axis=1) - 1
    h0 = 2 * rh.integers(0, 2, size=episodes, dtype=np.int8) - 1
    hidden = np.empty((episodes, horizon), dtype=np.int8)
    hidden[:, 0] = h0
    if horizon > 1:
        flips = np.where(rh.random((episodes, horizon - 1)) < kappa, -1, 1)
        hidden[:, 1:] = h0[:, None] * np.cumprod(flips, axis=1)
    z = rz.standard_normal((episodes, horizon))
    u_bid = rb.standard_normal((episodes, horizon))
    u_ask = ra.standard_normal((episodes, horizon))

    rm, rp = _regime_rhos(theta, regime_mode)
    rho = np.where(hidden > 0, rp, rm)
    residual = np.sqrt(1.0 - rho * rho)
    pfill = np.empty((episodes, horizon, 2, 2), dtype=bool)
    x_pre = x[:, :-1]
    for si, (side, noise) in enumerate(((1, u_bid), (-1, u_ask))):
        v = rho * side * z + residual * noise
        for depth in (0, 1):
            pfill[:, :, si, depth] = v <= ndtri(fill_probability(x_pre, side, depth))
    return {
        "x": x,
        "h": hidden,
        "z": z,
        "pfill": pfill,
    }


def _step_reward_table(theta: float, qmax: int, regime_mode: str) -> np.ndarray:
    """Exact conditional expected step reward ``E[r_t | q, x, H_t, a]``."""
    rm, rp = _regime_rhos(theta, regime_mode)
    nq = 2 * qmax + 1
    table = np.zeros((nq, 3, 2, 11), dtype=np.float64)
    for qi, q in enumerate(range(-qmax, qmax + 1)):
        for xi, x in enumerate((-1, 0, 1)):
            base = q * MU * x - LAMBDA * q * q
            for hi, rho in enumerate((rm, rp)):
                for action in range(11):
                    if action >= 9:
                        side = 1 if action == 9 else -1
                        table[qi, xi, hi, action] = base + side * MU * x - H - CT
                    else:
                        val = base
                        for side, depth in zip((1, -1), ACTIONS[action]):
                            if depth < 0:
                                continue
                            prob = float(fill_probability(x, side, int(depth)))
                            thr = float(ndtri(prob))
                            phi = float(np.exp(-0.5 * thr * thr) / np.sqrt(2.0 * np.pi))
                            val += prob * (H + int(depth) * DEPTH - CP + side * MU * x)
                            val -= SIGMA * rho * phi
                        table[qi, xi, hi, action] = val
    return table


def _mixture_welch(
    replicate_means: np.ndarray, alpha: float = 0.05, *, weight0: float = 0.5
) -> dict[str, float | list]:
    """Two-model mixture estimate at ``P(M0) = weight0`` with a Welch Student-t interval."""
    arr = np.asarray(replicate_means, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 2 or arr.shape[1] < 2:
        raise ValueError("replicate_means must have shape (2, replicates >= 2)")
    n_rep = arr.shape[1]
    weights = np.array([weight0, 1.0 - weight0])
    comp = weights * weights * arr.var(axis=1, ddof=1) / n_rep
    var = float(comp.sum())
    if var > 0.0:
        df = float(var * var / np.sum(comp * comp / (n_rep - 1)))
    else:
        df = float(2 * (n_rep - 1))
    se = float(np.sqrt(var))
    # The pooled mean keeps the published equal-weight results bit-identical.
    mean = float(arr.mean()) if weight0 == 0.5 else float(weights @ arr.mean(axis=1))
    radius = float(student_t.ppf(1.0 - alpha / 2.0, df)) * se
    return {
        "mean": mean,
        "se": se,
        "df": df,
        "low": mean - radius,
        "high": mean + radius,
        "stratum_means": [float(arr[0].mean()), float(arr[1].mean())],
    }


def evaluate_policies_rb(
    result: BayesAdaptiveResult,
    *,
    replicates_per_model: int = 20,
    episodes_per_replicate: int = 500,
    root_seed: int = 20261207,
    prior_weight0: float = 0.5,
    use_compact_policy: bool = True,
) -> dict:
    """Evaluate all 5 policies on paired tapes with Raw, CV, and Rao-Blackwell estimators.

    Every feasible policy filters only selected public feedback via
    ``filter_step_general`` (zero leakage of true model, hidden sign, or
    unsubmitted fills). ``cv`` subtracts the exact zero-mean martingale
    ``sum_t (q_t + market_dq_t) * SIGMA * z_t``. ``rb`` replaces each step's
    realized payoff with its exact conditional expectation ``E[r_t | q_t, x_t, H_t, a_t]``.
    ``prior_weight0`` sets both the policies' prior and the simulated model mixture.
    """
    spec = result.spec
    horizon = spec.horizon
    qmax = spec.qmax
    if not 0.0 < prior_weight0 < 1.0:
        raise ValueError("prior_weight0 must lie in (0, 1)")
    init_lw = np.log(np.array([prior_weight0, 1.0 - prior_weight0], dtype=np.float64))
    step_tables = [
        _step_reward_table(spec.thetas[m], qmax, spec.regime_mode) for m in (0, 1)
    ]

    rep_raw = {p: np.zeros((2, replicates_per_model)) for p in EVAL_POLICIES}
    rep_cv = {p: np.zeros((2, replicates_per_model)) for p in EVAL_POLICIES}
    rep_rb = {p: np.zeros((2, replicates_per_model)) for p in EVAL_POLICIES}
    rep_diff_raw = {c: np.zeros((2, replicates_per_model)) for c in EVAL_CONTRASTS}
    rep_diff_cv = {c: np.zeros((2, replicates_per_model)) for c in EVAL_CONTRASTS}
    rep_diff_rb = {c: np.zeros((2, replicates_per_model)) for c in EVAL_CONTRASTS}
    diag_accum = {
        p: {
            "final_true_w": 0.0,
            "final_entropy": 0.0,
            "abstain_count": 0.0,
            "passive_fills": 0.0,
            "market_fills": 0.0,
        }
        for p in EVAL_POLICIES
    }

    ep_idx = np.arange(episodes_per_replicate)
    for model in (0, 1):
        r_table = step_tables[model]
        for rep in range(replicates_per_model):
            tape = _generate_general_tapes(
                episodes_per_replicate,
                horizon,
                spec.thetas[model],
                spec.kappas[model],
                seed=[root_seed, 210, model, rep],
                regime_mode=spec.regime_mode,
            )
            x_tape = tape["x"]
            h_idx_tape = (tape["h"] > 0).astype(np.int8)
            z_tape = tape["z"]
            pfill = tape["pfill"]

            ep_raw: dict[str, np.ndarray] = {}
            ep_cv: dict[str, np.ndarray] = {}
            ep_rb: dict[str, np.ndarray] = {}

            for pol in EVAL_POLICIES:
                q = np.zeros(episodes_per_replicate, dtype=np.int16)
                beliefs = np.full((episodes_per_replicate, 2), 0.5, dtype=np.float64)
                log_w = np.broadcast_to(init_lw, (episodes_per_replicate, 2)).copy()
                tot_raw = np.zeros(episodes_per_replicate, dtype=np.float64)
                tot_mart = np.zeros(episodes_per_replicate, dtype=np.float64)
                tot_rb = np.zeros(episodes_per_replicate, dtype=np.float64)
                abstain_ct = np.zeros(episodes_per_replicate, dtype=np.float64)
                pass_ct = np.zeros(episodes_per_replicate, dtype=np.float64)
                mkt_ct = np.zeros(episodes_per_replicate, dtype=np.float64)

                for t in range(horizon):
                    rem = horizon - t
                    xt = x_tape[:, t]
                    zt = z_tape[:, t]
                    hit = h_idx_tape[:, t]
                    weights = np.exp(log_w)
                    if pol == "known_parameter":
                        dec_joint = np.zeros((episodes_per_replicate, 4), dtype=np.float64)
                        bm = beliefs[:, model]
                        dec_joint[:, 2 * model] = 1.0 - bm
                        dec_joint[:, 2 * model + 1] = bm
                        scores = result.known_q_values(model, rem, q, xt, dec_joint)
                        act = stable_argmax(scores, axis=-1).astype(np.int8)
                    else:
                        joint = np.stack(
                            (weights * (1.0 - beliefs), weights * beliefs), axis=-1
                        ).reshape(-1, 4)
                        act = result.actions(
                            pol, rem, q, xt, joint, use_compact_policy=use_compact_policy
                        )

                    # Exact conditional expected step reward (Rao-Blackwellized)
                    tot_rb += r_table[q + qmax, xt + 1, hit, act]
                    abstain_ct += act == 0

                    depths = ACTIONS[act]
                    fills = np.full((episodes_per_replicate, 2), -1, dtype=np.int8)
                    dq_pass = np.zeros(episodes_per_replicate, dtype=np.int16)
                    cash_step = np.zeros(episodes_per_replicate, dtype=np.float64)
                    for si, side in enumerate((1, -1)):
                        d = depths[:, si]
                        sub = d >= 0
                        d_safe = np.maximum(d, 0)
                        filled = sub & pfill[ep_idx, t, si, d_safe]
                        fills[sub, si] = filled[sub].astype(np.int8)
                        dq_pass += (side * filled).astype(np.int16)
                        cash_step += filled * (H + DEPTH * d_safe - CP)
                        pass_ct += filled

                    m_buy = act == 9
                    m_sell = act == 10
                    dq_mkt = m_buy.astype(np.int16) - m_sell.astype(np.int16)
                    cash_step -= (m_buy | m_sell) * (H + CT)
                    mkt_ct += m_buy | m_sell

                    ret = MU * xt + SIGMA * zt
                    tot_raw += (
                        cash_step + (q + dq_pass + dq_mkt) * ret - LAMBDA * (q.astype(float) ** 2)
                    )
                    tot_mart += (q + dq_mkt) * SIGMA * zt
                    q = q + dq_pass + dq_mkt

                    beliefs, log_w, _ = filter_step_general(
                        beliefs,
                        log_w,
                        xt,
                        ret,
                        act,
                        fills,
                        spec.thetas,
                        spec.kappas,
                        spec.regime_mode,
                    )

                liq = (H + CT) * np.abs(q.astype(np.float64))
                ep_raw[pol] = tot_raw - liq
                ep_cv[pol] = tot_raw - tot_mart - liq
                ep_rb[pol] = tot_rb - liq

                rep_raw[pol][model, rep] = float(ep_raw[pol].mean())
                rep_cv[pol][model, rep] = float(ep_cv[pol].mean())
                rep_rb[pol][model, rep] = float(ep_rb[pol].mean())

                final_w = np.exp(log_w)
                ent = -xlogy(final_w, final_w).sum(axis=1)
                share = prior_weight0 if model == 0 else 1.0 - prior_weight0
                denom = replicates_per_model / share
                diag_accum[pol]["final_true_w"] += float(final_w[:, model].mean()) / denom
                diag_accum[pol]["final_entropy"] += float(ent.mean()) / denom
                diag_accum[pol]["abstain_count"] += float(abstain_ct.mean()) / denom
                diag_accum[pol]["passive_fills"] += float(pass_ct.mean()) / denom
                diag_accum[pol]["market_fills"] += float(mkt_ct.mean()) / denom

            for p1, p2 in EVAL_CONTRASTS:
                rep_diff_raw[(p1, p2)][model, rep] = float((ep_raw[p1] - ep_raw[p2]).mean())
                rep_diff_cv[(p1, p2)][model, rep] = float((ep_cv[p1] - ep_cv[p2]).mean())
                rep_diff_rb[(p1, p2)][model, rep] = float((ep_rb[p1] - ep_rb[p2]).mean())

    policy_means = {
        pol: {
            "raw": _mixture_welch(rep_raw[pol], weight0=prior_weight0),
            "cv": _mixture_welch(rep_cv[pol], weight0=prior_weight0),
            "rb": _mixture_welch(rep_rb[pol], weight0=prior_weight0),
            "diagnostics": diag_accum[pol],
        }
        for pol in EVAL_POLICIES
    }
    contrasts = {}
    for p1, p2 in EVAL_CONTRASTS:
        raw_est = _mixture_welch(rep_diff_raw[(p1, p2)], weight0=prior_weight0)
        cv_est = _mixture_welch(rep_diff_cv[(p1, p2)], weight0=prior_weight0)
        rb_est = _mixture_welch(rep_diff_rb[(p1, p2)], weight0=prior_weight0)
        vr_rb = (
            float((raw_est["se"] / rb_est["se"]) ** 2) if rb_est["se"] > 0.0 else float("inf")
        )
        vr_cv = (
            float((raw_est["se"] / cv_est["se"]) ** 2) if cv_est["se"] > 0.0 else float("inf")
        )
        contrasts[f"{p1}_minus_{p2}"] = {
            "raw": raw_est,
            "cv": cv_est,
            "rb": rb_est,
            "se_reduction_rb": float(raw_est["se"] / rb_est["se"]) if rb_est["se"] > 0.0 else 0.0,
            "variance_reduction_rb": vr_rb,
            "variance_reduction_cv": vr_cv,
        }
    return {
        "replicates_per_model": replicates_per_model,
        "episodes_per_replicate": episodes_per_replicate,
        "paired_trajectories": 2 * replicates_per_model * episodes_per_replicate,
        "prior_weight0": prior_weight0,
        "use_compact_policy": use_compact_policy,
        "policy_means": policy_means,
        "contrasts": contrasts,
    }


@dataclass(frozen=True)
class RegimeCase:
    """Single point in the Bayes-adaptive VOI phase boundary sweep."""

    name: str
    sweep_group: str
    thetas: tuple[float, float]
    kappas: tuple[float, float]
    horizon: int
    regime_mode: str = "symmetric"


def default_phase_boundary_cases(smoke: bool = False) -> list[RegimeCase]:
    """Return the structured regime grid mapping Q-MDP vs BA-POMDP VOI."""
    if smoke:
        return [
            RegimeCase("baseline_T30", "horizon_scaling", (0.35, 0.35), (0.002, 0.10), 30),
            RegimeCase("high_theta_T30", "kappa_amplitude", (0.75, 0.75), (0.002, 0.25), 30),
            RegimeCase(
                "benign_toxic_high_theta_T30",
                "benign_toxic",
                (0.75, 0.75),
                (0.002, 0.25),
                30,
                "benign_toxic",
            ),
        ]
    return [
        # 1. Baseline horizon scaling (same theta=0.35, kappa in {0.002, 0.10})
        RegimeCase("baseline_T15", "horizon_scaling", (0.35, 0.35), (0.002, 0.10), 15),
        RegimeCase("baseline_T30", "horizon_scaling", (0.35, 0.35), (0.002, 0.10), 30),
        RegimeCase("baseline_T60", "horizon_scaling", (0.35, 0.35), (0.002, 0.10), 60),
        RegimeCase("baseline_T120", "horizon_scaling", (0.35, 0.35), (0.002, 0.10), 120),
        # 2. Toxicity amplitude sweep under kappa uncertainty (symmetric)
        RegimeCase("kappa_theta15_T30", "kappa_amplitude", (0.15, 0.15), (0.002, 0.10), 30),
        RegimeCase("kappa_theta55_T30", "kappa_amplitude", (0.55, 0.55), (0.002, 0.10), 30),
        RegimeCase("kappa_theta75_k10_T30", "kappa_amplitude", (0.75, 0.75), (0.002, 0.10), 30),
        RegimeCase("kappa_theta75_k25_T30", "kappa_amplitude", (0.75, 0.75), (0.002, 0.25), 30),
        RegimeCase("kappa_theta75_k25_T60", "kappa_amplitude", (0.75, 0.75), (0.002, 0.25), 60),
        # 3. First-order identifiable toxicity uncertainty (theta_0 != theta_1)
        RegimeCase("uncertain_theta_slow_T30", "uncertain_theta", (0.05, 0.75), (0.002, 0.002), 30),
        RegimeCase("uncertain_theta_slow_T60", "uncertain_theta", (0.05, 0.75), (0.002, 0.002), 60),
        RegimeCase("uncertain_theta_fast_T30", "uncertain_theta", (0.05, 0.75), (0.05, 0.05), 30),
        RegimeCase("joint_benign_slow_T30", "uncertain_theta", (0.10, 0.75), (0.002, 0.10), 30),
        RegimeCase("joint_toxic_slow_T30", "uncertain_theta", (0.10, 0.75), (0.10, 0.002), 30),
        # 4. Realistic asymmetric benign-vs-toxic flow (rho in {0, +theta})
        RegimeCase(
            "bt_baseline_T30", "benign_toxic", (0.35, 0.35), (0.002, 0.10), 30, "benign_toxic"
        ),
        RegimeCase(
            "bt_baseline_T60", "benign_toxic", (0.35, 0.35), (0.002, 0.10), 60, "benign_toxic"
        ),
        RegimeCase(
            "bt_high_theta_T30", "benign_toxic", (0.75, 0.75), (0.002, 0.25), 30, "benign_toxic"
        ),
        RegimeCase(
            "bt_high_theta_T60", "benign_toxic", (0.75, 0.75), (0.002, 0.25), 60, "benign_toxic"
        ),
        RegimeCase(
            "bt_uncertain_theta_T30",
            "benign_toxic",
            (0.05, 0.75),
            (0.002, 0.002),
            30,
            "benign_toxic",
        ),
        RegimeCase(
            "bt_uncertain_theta_T60",
            "benign_toxic",
            (0.05, 0.75),
            (0.002, 0.002),
            60,
            "benign_toxic",
        ),
    ]


def _solve_phase_case(
    args: tuple[RegimeCase, int, int, int, int, int, str, int],
) -> dict:
    """Solve one regime case (top-level function for ProcessPoolExecutor)."""
    (
        case,
        weight_points,
        belief_points,
        quadrature_points,
        known_belief_points,
        known_quadrature_points,
        belief_geometry,
        qmax,
    ) = args
    spec = JointSolverSpec(
        thetas=case.thetas,
        kappas=case.kappas,
        horizon=case.horizon,
        qmax=qmax,
        weight_points=weight_points,
        belief_points=belief_points,
        quadrature_points=quadrature_points,
        known_belief_points=known_belief_points,
        known_quadrature_points=known_quadrature_points,
        belief_geometry=belief_geometry,
        regime_mode=case.regime_mode,
    )
    res = solve_bayes_adaptive(spec, retain_q=False, eval_policies=True, turnpike_compress=True)
    cold = res.cold_start_summary()
    return {
        "name": case.name,
        "sweep_group": case.sweep_group,
        "regime_mode": case.regime_mode,
        "theta_0": case.thetas[0],
        "theta_1": case.thetas[1],
        "kappa_0": case.kappas[0],
        "kappa_1": case.kappas[1],
        "horizon": case.horizon,
        "grid": f"{weight_points}x{belief_points}x{belief_points}",
        "gh_nodes": quadrature_points,
        "U0": cold["U0"],
        "U1": cold["U1"],
        "U2": cold["U2"],
        "U3": cold["U3"],
        "V_BA": cold["V_BA"],
        "V_FM_eval": cold["V_FM_eval"],
        "V_WQ_eval": cold["V_WQ_eval"],
        "V_NF_eval": cold["V_NF_eval"],
        "BA_minus_WQ": cold["BA_minus_WQ"],
        "BA_minus_FM": cold["BA_minus_FM"],
        "FM_minus_WQ": cold["FM_minus_WQ"],
        "BA_minus_NF": cold["BA_minus_NF"],
        "U0_minus_BA": cold["U0_minus_BA"],
        "U0_minus_WQ": cold["U0_minus_WQ"],
        "pct_uncertainty_recovered": cold["pct_uncertainty_recovered"],
        "active_learning_share": cold["active_learning_share"],
        "turnpike_bayes": res.metadata["turnpike_horizons"]["bayes"],
        "turnpike_no_feedback": res.metadata["turnpike_horizons"]["no_feedback"],
        "policy_bytes_int8_bayes": res.metadata["policy_bytes_int8"]["bayes"],
        "dense_q_bytes_f64_bayes": res.metadata["dense_q_bytes_f64"]["bayes"],
        "compression_ratio_bayes": res.metadata["compression_ratios"]["bayes"],
        "solve_seconds": res.metadata["solve_seconds"],
    }


def run_phase_boundary(
    cases: list[RegimeCase] | None = None,
    *,
    weight_points: int = 13,
    belief_points: int = 25,
    quadrature_points: int = 19,
    known_belief_points: int = 161,
    known_quadrature_points: int = 61,
    belief_geometry: str = "endpoint_sine",
    qmax: int = 2,
    smoke: bool = False,
    workers: int = 1,
) -> list[dict]:
    """Run exact zero-variance DP evaluation across all phase-boundary regimes."""
    selected = cases if cases is not None else default_phase_boundary_cases(smoke=smoke)
    jobs = [
        (
            case,
            weight_points,
            belief_points,
            quadrature_points,
            known_belief_points,
            known_quadrature_points,
            belief_geometry,
            qmax,
        )
        for case in selected
    ]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            return list(pool.map(_solve_phase_case, jobs))
    return [_solve_phase_case(job) for job in jobs]


def reconcile_baseline(
    *,
    weight_points: int = 25,
    belief_points: int = 49,
    quadrature_points: int = 25,
    known_belief_points: int = 321,
    known_quadrature_points: int = 161,
    replicates_per_model: int = 30,
    episodes_per_replicate: int = 500,
    root_seed: int = 20261207,
) -> dict:
    """Reconcile the baseline kappa-only study via exact DP + Rao-Blackwellized MC."""
    spec = JointSolverSpec(
        thetas=(0.35, 0.35),
        kappas=(0.002, 0.10),
        horizon=30,
        qmax=2,
        weight_points=weight_points,
        belief_points=belief_points,
        quadrature_points=quadrature_points,
        known_belief_points=known_belief_points,
        known_quadrature_points=known_quadrature_points,
        belief_geometry="endpoint_sine",
        regime_mode="symmetric",
    )
    res = solve_bayes_adaptive(spec, retain_q=False, eval_policies=True, turnpike_compress=True)
    cold = res.cold_start_summary()
    mc = evaluate_policies_rb(
        res,
        replicates_per_model=replicates_per_model,
        episodes_per_replicate=episodes_per_replicate,
        root_seed=root_seed,
        use_compact_policy=True,
    )
    ba_wq_dp = cold["BA_minus_WQ"]
    fm_wq_dp = cold["FM_minus_WQ"]
    ba_fm_dp = cold["BA_minus_FM"]
    ba_wq_rb = mc["contrasts"]["bayes_minus_weighted_q"]["rb"]["mean"]
    fm_wq_rb = mc["contrasts"]["frozen_model_minus_weighted_q"]["rb"]["mean"]
    ba_fm_rb = mc["contrasts"]["bayes_minus_frozen_model"]["rb"]["mean"]

    return {
        "specification": {
            "thetas": list(spec.thetas),
            "kappas": list(spec.kappas),
            "horizon": spec.horizon,
            "qmax": spec.qmax,
            "grid": [spec.weight_points, spec.belief_points, spec.belief_points],
            "quadrature_points": spec.quadrature_points,
            "known_belief_points": spec.known_belief_points,
            "known_quadrature_points": spec.known_quadrature_points,
            "belief_geometry": spec.belief_geometry,
            "regime_mode": spec.regime_mode,
        },
        "exact_dp": cold,
        "decomposition": {
            "dp_ba_minus_wq": ba_wq_dp,
            "dp_common_action_hedging_fm_minus_wq": fm_wq_dp,
            "dp_active_model_learning_ba_minus_fm": ba_fm_dp,
            "dp_hedging_share": fm_wq_dp / ba_wq_dp if abs(ba_wq_dp) > 1e-12 else 0.0,
            "dp_active_learning_share": ba_fm_dp / ba_wq_dp if abs(ba_wq_dp) > 1e-12 else 0.0,
            "rb_ba_minus_wq": ba_wq_rb,
            "rb_common_action_hedging_fm_minus_wq": fm_wq_rb,
            "rb_active_model_learning_ba_minus_fm": ba_fm_rb,
            "rb_hedging_share": fm_wq_rb / ba_wq_rb if abs(ba_wq_rb) > 1e-12 else 0.0,
            "rb_active_learning_share": ba_fm_rb / ba_wq_rb if abs(ba_wq_rb) > 1e-12 else 0.0,
        },
        "storage_and_runtime": {
            "solve_seconds": res.metadata["solve_seconds"],
            "turnpike_horizons": res.metadata["turnpike_horizons"],
            "policy_bytes_int8": res.metadata["policy_bytes_int8"],
            "dense_q_bytes_f64": res.metadata["dense_q_bytes_f64"],
            "compression_ratios": res.metadata["compression_ratios"],
            "legacy_33x65x65_three_dense_q_bytes": 3 * 31 * 5 * 3 * (33 * 65 * 65) * 11 * 8,
            "compact_33x65x65_three_int8_bytes": 3 * 30 * 5 * 3 * (33 * 65 * 65),
        },
        "paired_monte_carlo": mc,
    }


def write_phase_boundary_csv(rows: list[dict], path: Path) -> None:
    """Write phase-boundary rows as a clean compact CSV."""
    if not rows:
        raise ValueError("rows must be nonempty")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            formatted = {
                k: (f"{v:.8f}" if isinstance(v, float) else v) for k, v in row.items()
            }
            writer.writerow(formatted)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/reproduction/bayes_adaptive"),
        help="Destination directory for phase_boundary.csv and baseline_reconciliation.json",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a fast coarse 3-regime smoke sweep instead of the full study",
    )
    parser.add_argument("--sweep-weights", type=int, default=13)
    parser.add_argument("--sweep-beliefs", type=int, default=25)
    parser.add_argument("--sweep-gh", type=int, default=19)
    parser.add_argument("--baseline-weights", type=int, default=17)
    parser.add_argument("--baseline-beliefs", type=int, default=33)
    parser.add_argument("--baseline-gh", type=int, default=25)
    parser.add_argument("--mc-replicates", type=int, default=30)
    parser.add_argument("--mc-episodes", type=int, default=500)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        rows = run_phase_boundary(
            weight_points=9,
            belief_points=17,
            quadrature_points=15,
            known_belief_points=81,
            known_quadrature_points=31,
            smoke=True,
            workers=args.workers,
        )
        recon = reconcile_baseline(
            weight_points=9,
            belief_points=17,
            quadrature_points=15,
            known_belief_points=81,
            known_quadrature_points=31,
            replicates_per_model=4,
            episodes_per_replicate=100,
        )
    else:
        rows = run_phase_boundary(
            weight_points=args.sweep_weights,
            belief_points=args.sweep_beliefs,
            quadrature_points=args.sweep_gh,
            smoke=False,
            workers=args.workers,
        )
        recon = reconcile_baseline(
            weight_points=args.baseline_weights,
            belief_points=args.baseline_beliefs,
            quadrature_points=args.baseline_gh,
            replicates_per_model=args.mc_replicates,
            episodes_per_replicate=args.mc_episodes,
        )

    csv_path = out / "phase_boundary.csv"
    json_path = out / "baseline_reconciliation.json"
    write_phase_boundary_csv(rows, csv_path)
    json_path.write_text(json.dumps(recon, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "phase_boundary_rows": len(rows),
                "csv_bytes": csv_path.stat().st_size,
                "json_bytes": json_path.stat().st_size,
                "baseline_dp_ba_minus_wq": recon["exact_dp"]["BA_minus_WQ"],
                "baseline_rb_ba_minus_wq": recon["paired_monte_carlo"]["contrasts"][
                    "bayes_minus_weighted_q"
                ]["rb"]["mean"],
                "baseline_rb_se_reduction": recon["paired_monte_carlo"]["contrasts"][
                    "bayes_minus_weighted_q"
                ]["se_reduction_rb"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
