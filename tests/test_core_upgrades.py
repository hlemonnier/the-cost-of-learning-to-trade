"""Unit and integration tests for mathematical, statistical, and algorithmic core upgrades."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.special import logsumexp, roots_hermitenorm

from trade_learning import model
from trade_learning.control import (
    _belief_kernel,
    _expected_rewards,
    _observation_log_outcomes,
    load_control,
    make_belief_grid,
    save_control,
    solve_control,
)
from trade_learning.environment import BatchedEnvironment, generate_exogenous, generate_uniform_pilot
from trade_learning.filtering import (
    adaptive_filter_step,
    filter_step,
    fit_grid_posterior,
    observation_log_likelihood,
    sign_weighted_residual,
    temper_pilot_posterior,
)
from trade_learning.model import ACTIONS, regime_mean_rho, regime_rho
from trade_learning.numerics import stable_argmax
from trade_learning.policies import (
    CANDIDATE_KAPPA,
    CANDIDATE_THETA,
    AdaptiveGridPolicy,
    BeliefUCBPolicy,
    GridPolicy,
    OneStepVOIPolicy,
    PeriodicProbePolicy,
    TableBank,
    interpolate_scores,
)
from trade_learning.protocol import default_configuration, resolve_protocol
from trade_learning.statistics import (
    bootstrap_clustered_ci,
    bootstrap_stratified_ci,
    clustered_estimate,
    paired_bootstrap_ci,
    rao_blackwell_paired_estimate,
)
from trade_learning.theory import (
    ACTIONS as THEORY_ACTIONS,
    CP as THEORY_CP,
    CT as THEORY_CT,
    DEPTH as THEORY_DEPTH,
    H as THEORY_H,
    SIGMA as THEORY_SIGMA,
    action_table,
    channel_capacity,
    conditional_log_likelihood,
    reset_model_regret,
    switching_regret_bound,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


class _FixedModelFit:
    def __init__(self, theta: float, kappa: float):
        idx = int(np.where((CANDIDATE_THETA == theta) & (CANDIDATE_KAPPA == kappa))[0][0])
        lw = np.full(len(CANDIDATE_THETA), -1e9, dtype=float)
        lw[idx] = 0.0
        self.log_weights = lw


def _rollout(tapes, qmax, policy):
    env = BatchedEnvironment(tapes, qmax=qmax)
    for _ in range(tapes.horizon):
        obs = env.observe()
        actions = policy.choose(obs)
        assert np.all(obs.admissible_actions[np.arange(tapes.episodes), actions])
        feedback = env.step(actions)
        policy.update(feedback)
    return env.finalize()


class TestControlSolverUpgrades(unittest.TestCase):
    def test_chebyshev_grid_geometry_and_validation(self):
        grid = make_belief_grid(161, grid="chebyshev", mode="active")
        self.assertEqual(grid.shape, (161,))
        self.assertEqual(grid[0], 0.0)
        self.assertEqual(grid[-1], 1.0)
        self.assertEqual(grid[80], 0.5)
        self.assertTrue(np.all(np.diff(grid) > 0.0))
        np.testing.assert_allclose(grid + grid[::-1], 1.0, atol=1e-15)
        # Quadratic clustering near boundaries relative to midpoint spacing.
        self.assertLess(grid[1] - grid[0], 0.02 * (grid[81] - grid[80]))
        for bad_n in (0, 1, True, False, 3.5):
            with self.assertRaises(ValueError):
                make_belief_grid(bad_n)
        with self.assertRaises(ValueError):
            make_belief_grid(11, grid="invalid")

    def test_chebyshev_accuracy_and_nonuniform_convexity(self):
        sol_cheb = solve_control(0.65, 0.002, 20, 3, 65, 31, "active", belief_grid="chebyshev")
        sol_unif = solve_control(0.65, 0.002, 20, 3, 161, 41, "active", belief_grid="uniform")
        self.assertLess(abs(sol_cheb.initial_value() - sol_unif.initial_value()), 5e-3)
        # Verify convexity on non-uniform Chebyshev grid via exact divided differences.
        b = sol_cheb.beliefs
        db = np.diff(b)
        v = sol_cheb.values[20]
        slopes = np.diff(v, axis=-1) / db[None, None, :]
        second_diff = np.diff(slopes, axis=-1)
        self.assertGreaterEqual(float(np.min(second_diff)), -1e-6)

    def test_turnpike_compression_and_roundtrip(self):
        full_sol = solve_control(0.35, 0.08, 120, 3, 41, 25, "active", turnpike_tol=None)
        comp_sol = solve_control(0.35, 0.08, 120, 3, 41, 25, "active", turnpike_tol=1e-4)
        self.assertIsNotNone(comp_sol.turnpike_horizon)
        self.assertLess(comp_sol.stored_horizon, 120)
        self.assertLess(abs(comp_sol.initial_value() - full_sol.initial_value()), 1e-2)
        np.testing.assert_array_equal(
            stable_argmax(comp_sol.q_at(120)),
            stable_argmax(full_sol.q_at(120)),
        )
        with tempfile.TemporaryDirectory() as tmp:
            save_control(tmp + "/comp", comp_sol)
            restored = load_control(tmp + "/comp")
            self.assertEqual(restored.turnpike_horizon, comp_sol.turnpike_horizon)
            self.assertAlmostEqual(restored.turnpike_gain, comp_sol.turnpike_gain, places=15)
            np.testing.assert_allclose(restored.q_at(120), comp_sol.q_at(120), atol=1e-14)
            # Verify TableBank + interpolate_scores transparently reconstructs compressed horizon.
            bank = TableBank(tmp + "/bank", 120, 3, 41, 25, turnpike_tol=1e-4)
            tbl = bank.table(0.35, 0.08, "active")
            scores = interpolate_scores(tbl, 120, np.array([0]), np.array([0]), np.array([0.5]), 3)
            np.testing.assert_allclose(scores[0], comp_sol.q_at(120)[3, 1, 20], atol=1e-12)

    def test_scalar_noinfo_matches_full_belief_kernel(self):
        beliefs = make_belief_grid(21, grid="chebyshev")
        sol = solve_control(0.65, 0.02, 10, 2, 21, 31, "noinfo")
        nodes, weights = roots_hermitenorm(31)
        weights = weights / np.sqrt(2.0 * np.pi)
        valid = model.admissible(np.arange(-2, 3), 2)
        rewards = _expected_rewards(0.65, 2, beliefs, valid)
        # Check exact transition row for action 4 (two-sided) at x=0 against _belief_kernel(active=False).
        kernels = {}
        for dq, log_lm, log_lp in _observation_log_outcomes(0, 4, 0.65, nodes):
            k = _belief_kernel(beliefs, 0.02, log_lm, log_lp, weights, active=False)
            kernels[dq] = kernels[dq] + k if dq in kernels else k
        # Confirm solution's Bellman Q at remaining=5, q=0, x=0 matches exact full-kernel backup.
        cont = np.einsum("xy,qyb->qxb", model.K, sol.values[4])[:, 1, :]
        expected_cont = sum(kernels[dq] @ cont[2 + dq] for dq in (-1, 0, 1))
        expected_q = rewards[2, 1, :, 4] + expected_cont
        np.testing.assert_allclose(sol.q_values[5, 2, 1, :, 4], expected_q, atol=1e-12)

    def test_extreme_theta_log_ndtr_stability(self):
        sol = solve_control(0.95, 0.02, 6, 2, 21, 31, "active")
        self.assertTrue(np.all(np.isfinite(sol.values)))
        self.assertLess(sol.metadata["max_transition_mass_error"], 1e-11)


class TestStatisticsUpgrades(unittest.TestCase):
    def test_clustered_estimate_variance_floor(self):
        # Construct 6 pilots with identical pilot means (zero observed between-pilot variance)
        # but substantial within-pilot episode variance.
        rows = []
        for p in range(6):
            vals = np.linspace(-2.0, 2.0, 20)
            for ep, v in enumerate(vals):
                rows.append({"pilot": p, "episode": ep, "val": float(v)})
        df = pd.DataFrame(rows)
        unfloored = clustered_estimate(df, "val", variance_floor=False)
        floored = clustered_estimate(df, "val", variance_floor=True)
        self.assertAlmostEqual(unfloored["se"], 0.0, places=15)
        self.assertTrue(floored["variance_floored"])
        self.assertGreater(floored["se"], 0.1)
        self.assertAlmostEqual(floored["se"], floored["within_mc_se"], places=12)

    def test_bootstrap_cis_deterministic_and_well_ordered(self):
        rng = np.random.default_rng(42)
        diffs = rng.normal(1.2, 0.5, size=200)
        b1 = paired_bootstrap_ci(diffs, n_resamples=500, seed=7)
        b2 = paired_bootstrap_ci(diffs, n_resamples=500, seed=7)
        self.assertEqual(b1, b2)
        self.assertLess(b1["low"], b1["mean"])
        self.assertLess(b1["mean"], b1["high"])

        proto = resolve_protocol(default_configuration(), "smoke")
        rows = []
        for p in range(proto["pilots"]):
            for ep in range(proto["test_episodes"]):
                rows.append({
                    "environment": "theta0.35_kappa0.02",
                    "pilot": p,
                    "episode": ep,
                    "difference": float(rng.normal(0.5, 0.2)),
                })
        df = pd.DataFrame(rows)
        cb = bootstrap_clustered_ci(df, "difference", n_resamples=300, seed=11)
        sb = bootstrap_stratified_ci(df, "difference", protocol=proto, n_resamples=300, seed=11)
        self.assertLessEqual(cb["low"], cb["mean"])
        self.assertLessEqual(cb["mean"], cb["high"])
        self.assertLessEqual(sb["low"], sb["mean"])
        self.assertLessEqual(sb["mean"], sb["high"])

    def test_rao_blackwell_unbiasedness_and_variance_reduction(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = TableBank(tmp, 20, 3, 65, 31, turnpike_tol=None)
            fit = _FixedModelFit(0.35, 0.02)
            tapes = generate_exogenous(1500, 20, 0.35, 0.02, 202601)
            m_act = _rollout(tapes, 3, GridPolicy("active", fit, 1500, bank))
            m_noi = _rollout(tapes, 3, GridPolicy("noinfo", fit, 1500, bank))
            sol = solve_control(0.35, 0.02, 20, 3, 65, 31, "active")
            v_plan = sol.initial_value()
            rb_mean = float(np.mean(m_act["rao_blackwell_objective"]))
            rb_se = float(np.std(m_act["rao_blackwell_objective"], ddof=1) / np.sqrt(1500))
            self.assertLess(abs(rb_mean - v_plan), 3.5 * rb_se)
            cv_mean = float(np.mean(m_act["martingale_control_variate"]))
            cv_se = float(np.std(m_act["martingale_control_variate"], ddof=1) / np.sqrt(1500))
            self.assertLess(abs(cv_mean), 3.5 * cv_se)
            est = rao_blackwell_paired_estimate(m_act, m_noi, n_resamples=500, seed=3)
            self.assertGreater(est["variance_reduction_factor"], 3.0)
            self.assertGreater(est["se_reduction_factor"], 1.7)


class TestTheoryLowerBound(unittest.TestCase):
    def test_deduplicated_constants_match_model(self):
        self.assertIs(THEORY_ACTIONS, model.ACTIONS)
        self.assertEqual(THEORY_CP, model.CP)
        self.assertEqual(THEORY_CT, model.CT)
        self.assertEqual(THEORY_DEPTH, model.DEPTH)
        self.assertEqual(THEORY_H, model.H)
        self.assertEqual(THEORY_SIGMA, model.SIGMA)

    def test_switching_regret_bound_validity_and_monotonicity(self):
        self.assertEqual(channel_capacity(0.35, 0), 0.0)
        self.assertGreater(channel_capacity(0.65, 4), channel_capacity(0.35, 4))
        for theta in (0.35, 0.65):
            prev_lb = 0.0
            for kappa in (0.002, 0.02, 0.08):
                bound = switching_regret_bound(theta, kappa, horizon=60)
                lb = bound["regret_lower_bound"]
                self.assertGreater(lb, prev_lb)
                prev_lb = lb
                sol_full = solve_control(theta, kappa, 60, 4, 21, 31, "full")
                sol_act = solve_control(theta, kappa, 60, 4, 81, 41, "active")
                exact_regret = sol_full.initial_value() - sol_act.initial_value()
                self.assertLessEqual(lb, exact_regret + 1e-6)
        b_short = switching_regret_bound(0.35, 0.02, horizon=30)["regret_lower_bound"]
        b_long = switching_regret_bound(0.35, 0.02, horizon=120)["regret_lower_bound"]
        self.assertGreater(b_long, b_short)
        for bad in ((0.0, 0.02, 30), (0.35, 0.0, 30), (0.35, 0.5, 30), (0.35, 0.02, 0), (0.35, 0.02, True)):
            with self.assertRaises(ValueError):
                switching_regret_bound(*bad)

    def test_reset_model_regret_matches_grid_free_short_horizons(self):
        """T=1 and T=2 have exact answers that need no belief grid.

        Failure modes covered here and below: a wrong prior or benchmark (T=1), a
        wrong posterior or switching step (T=2), interpolation bias of the wrong
        sign, underflow at extreme quadrature nodes, and unchecked inputs.
        """
        # A fine trapezoid resolves the kink where the best action changes. The
        # solver's 81 Gauss-Hermite nodes leave an error of up to 5e-5 there.
        nodes = np.linspace(-9.0, 9.0, 20_001)
        weights = np.exp(-nodes * nodes / 2.0) / np.sqrt(2.0 * np.pi) * (nodes[1] - nodes[0])
        for theta, kappa in ((0.15, 0.20), (0.35, 0.02), (0.65, 0.002)):
            rows = action_table(theta)
            bad = np.array([row["reward_bad"] for row in rows])
            good = np.array([row["reward_good"] for row in rows])
            gap_bad, gap_good = (bad.max() - bad)[:, None], (good.max() - good)[:, None]
            first = 0.5 * (gap_bad + gap_good)[:, 0]
            self.assertAlmostEqual(reset_model_regret(theta, kappa, 1), first.min(), delta=1e-12)
            totals = []
            for action, (bid, ask) in enumerate(ACTIONS):
                depths = (bid, ask) if action < 9 else (-1, -1)
                future = 0.0
                for fills in itertools.product(*[(0, 1) if d >= 0 else (-1,) for d in depths]):
                    toxic, benign = (
                        np.exp(conditional_log_likelihood(theta, h, 0, nodes, depths, fills)) for h in (1, -1)
                    )
                    joint_bad = 0.5 * ((1.0 - kappa) * toxic + kappa * benign)
                    joint_good = 0.5 * (kappa * toxic + (1.0 - kappa) * benign)
                    future += weights @ np.min(gap_bad * joint_bad + gap_good * joint_good, axis=0)
                totals.append(first[action] + future)
            self.assertAlmostEqual(reset_model_regret(theta, kappa, 2), min(totals), delta=6e-5)

    def test_reset_model_regret_numerics_and_validation(self):
        coarse, medium, fine = (reset_model_regret(0.65, 0.002, 60, points, 41) for points in (41, 81, 161))
        self.assertLessEqual(coarse, medium + 1e-12)
        self.assertLessEqual(medium, fine + 1e-12)
        self.assertLess(fine - medium, medium - coarse)
        self.assertTrue(np.isfinite(reset_model_regret(0.65, 0.02, 3, 41, 321)))
        self.assertGreater(reset_model_regret(0.35, 0.02, 60), reset_model_regret(0.35, 0.02, 30))
        for bad in ((0.0, 0.02, 30), (0.35, 0.0, 30), (0.35, 0.5, 30), (0.35, 0.02, 0), (0.35, 0.02, True)):
            with self.assertRaises(ValueError):
                reset_model_regret(*bad)
        for points, quadrature in ((2, 81), (321, 0)):
            with self.assertRaises(ValueError):
                reset_model_regret(0.35, 0.02, 30, points, quadrature)

    def test_switching_bound_holds_for_the_exact_reset_model(self):
        """Compare the bound with DP regret in the reset model for which it is proven."""
        for theta, kappa in itertools.product((0.15, 0.35, 0.50, 0.65), (0.002, 0.02, 0.10, 0.20)):
            bound = switching_regret_bound(theta, kappa, 300)["regret_lower_bound"]
            self.assertGreater(bound, 0.0)
            self.assertLessEqual(bound, reset_model_regret(theta, kappa, 300))

    def test_published_reset_model_tightness_is_reproducible(self):
        evidence = json.loads((REPO_ROOT / "results/core_benchmarks.json").read_text(encoding="utf-8"))
        rows = evidence["theory_switching_bounds"]
        self.assertEqual(len(rows), 9)
        for row in rows:
            cell = (row["theta"], row["kappa"], row["horizon"])
            bound = switching_regret_bound(*cell)["regret_lower_bound"]
            regret = reset_model_regret(*cell)
            self.assertAlmostEqual(row["regret_lower_bound"], bound, delta=6e-6, msg=cell)
            self.assertAlmostEqual(row["reset_model_dp_regret"], regret, delta=6e-7, msg=cell)
            self.assertAlmostEqual(row["reset_model_tightness_ratio"], bound / regret, delta=6e-7, msg=cell)
        omitted = [
            100.0 * switching_regret_bound(0.15, kappa, 300)["regret_lower_bound"] / reset_model_regret(0.15, kappa, 300)
            for kappa in sorted({row["kappa"] for row in rows})
        ]
        appendix = (REPO_ROOT / "docs/mathematical_appendix.md").read_text(encoding="utf-8")
        self.assertIn(f"{min(omitted):.1f}%–{max(omitted):.1f}% of reset-model regret", appendix)


class TestRegimeModeAndExplorationBaselines(unittest.TestCase):
    def test_benign_toxic_mapping_likelihood_and_mc_equivalence(self):
        np.testing.assert_allclose(regime_rho([-1, 1], 0.5, "symmetric"), [-0.5, 0.5])
        np.testing.assert_allclose(regime_rho([-1, 1], 0.5, "benign_toxic"), [0.0, 0.5])
        np.testing.assert_allclose(regime_mean_rho([0.0, 0.5, 1.0], 0.5, "benign_toxic"), [0.0, 0.25, 0.5])
        for action in (1, 3, 4, 8):
            sub_b, sub_a = ACTIONS[action] >= 0
            opts_b = (0, 1) if sub_b else (-1,)
            opts_a = (0, 1) if sub_a else (-1,)
            lls = [
                observation_log_likelihood([1], [0.2], [action], [[fb, fa]], [0.65], regime_mode="benign_toxic")
                for fb in opts_b
                for fa in opts_a
            ]
            np.testing.assert_allclose(logsumexp(np.stack(lls, axis=0), axis=0), 0.0, atol=1e-12)
        with tempfile.TemporaryDirectory() as tmp:
            bank = TableBank(tmp, 25, 3, 65, 31, regime_mode="benign_toxic")
            sol_bt = solve_control(0.65, 0.02, 25, 3, 65, 31, "active", regime_mode="benign_toxic")
            fit = _FixedModelFit(0.65, 0.02)
            tapes = generate_exogenous(1000, 25, 0.65, 0.02, 5555, regime_mode="benign_toxic")
            m = _rollout(tapes, 3, GridPolicy("active", fit, 1000, bank))
            rb_mean = float(np.mean(m["rao_blackwell_objective"]))
            rb_se = float(np.std(m["rao_blackwell_objective"], ddof=1) / np.sqrt(1000))
            self.assertLess(abs(rb_mean - sol_bt.initial_value()), 3.5 * rb_se)
        # Benign-toxic collapses the planning active-noinfo gap relative to symmetric.
        sym_gap = (
            solve_control(0.65, 0.002, 80, 4, 65, 31, "active", regime_mode="symmetric").initial_value()
            - solve_control(0.65, 0.002, 80, 4, 65, 31, "noinfo", regime_mode="symmetric").initial_value()
        )
        bt_gap = (
            solve_control(0.65, 0.002, 80, 4, 65, 31, "active", regime_mode="benign_toxic").initial_value()
            - solve_control(0.65, 0.002, 80, 4, 65, 31, "noinfo", regime_mode="benign_toxic").initial_value()
        )
        self.assertLess(bt_gap, 0.25 * sym_gap)

    def test_intermediate_exploration_baselines_and_voi1_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            sol_voi = solve_control(0.65, 0.002, 60, 4, 41, 25, "voi1", turnpike_tol=1e-4)
            save_control(tmp + "/voi", sol_voi)
            restored = load_control(tmp + "/voi")
            np.testing.assert_array_equal(restored.q_values, sol_voi.q_values)

            bank = TableBank(tmp + "/bank", 80, 4, 41, 25, turnpike_tol=1e-4)
            fit = _FixedModelFit(0.65, 0.002)
            tapes = generate_exogenous(200, 80, 0.65, 0.002, 8888)
            base = _rollout(tapes, 4, GridPolicy("noinfo", fit, 200, bank))
            for pol in (
                PeriodicProbePolicy(fit, 200, bank, probe_gap=10),
                BeliefUCBPolicy(fit, 200, bank, ucb_coef=0.5),
                OneStepVOIPolicy(fit, 200, bank),
                GridPolicy("active", fit, 200, bank),
            ):
                m = _rollout(tapes, 4, pol)
                est = rao_blackwell_paired_estimate(m, base, n_resamples=300, seed=5)
                self.assertGreater(est["mean"], 0.0)


class TestAdaptiveFilteringAndStressRecovery(unittest.TestCase):
    def test_temper_pilot_posterior_and_adaptive_filter_step(self):
        raw_lw = np.array([-400.0, -300.0, -250.0, -60.0, 0.0, -30.0, -500.0, -450.0, -420.0])
        tempered = temper_pilot_posterior(
            raw_lw,
            floor_eps=0.05,
            reset_kappa=True,
            candidate_theta=CANDIDATE_THETA,
            candidate_kappa=CANDIDATE_KAPPA,
        )
        self.assertAlmostEqual(float(np.sum(np.exp(tempered))), 1.0, places=12)
        self.assertGreaterEqual(float(np.min(np.exp(tempered))), 0.05 / 9.0 - 1e-12)
        self.assertAlmostEqual(float(tempered[3]), float(tempered[4]), places=12)
        self.assertAlmostEqual(float(tempered[4]), float(tempered[5]), places=12)

        beliefs = np.full((4, 9), 0.5)
        lw = np.broadcast_to(tempered, (4, 9)).copy()
        sig = np.array([0, 1, -1, 0], dtype=np.int8)
        ret = np.array([0.1, -0.2, 0.3, -0.05])
        acts = np.array([4, 8, 2, 0], dtype=np.int8)
        fills = np.array([[1, 0], [0, 1], [-1, 1], [-1, -1]], dtype=np.int8)
        b1, w1, p1 = filter_step(beliefs, lw, sig, ret, acts, fills, CANDIDATE_THETA, CANDIDATE_KAPPA)
        b2, w2, p2 = adaptive_filter_step(
            beliefs, lw, sig, ret, acts, fills, CANDIDATE_THETA, CANDIDATE_KAPPA,
            model_drift=0.0, state_slope=0.0,
        )
        np.testing.assert_allclose(b1, b2, atol=1e-14)
        np.testing.assert_allclose(w1, w2, atol=1e-14)
        np.testing.assert_allclose(p1, p2, atol=1e-14)

        _, w_drift, _ = adaptive_filter_step(
            beliefs, lw, sig, ret, acts, fills, CANDIDATE_THETA, CANDIDATE_KAPPA,
            model_drift=0.09,
        )
        self.assertGreaterEqual(float(np.min(np.exp(w_drift))), 0.09 / 9.0 - 1e-12)

    def test_sign_weighted_residual_and_stress_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = TableBank(tmp, 120, 4, 41, 25, turnpike_tol=1e-4)
            pilot = generate_uniform_pilot(
                episodes=40, horizon=120, theta=0.35, kappa=0.002, seed=401, policy_seed=402, qmax=4,
            )
            fit = fit_grid_posterior(pilot, CANDIDATE_THETA, CANDIDATE_KAPPA)
            # Fixed-duration stress: uniform_kappa escapes pilot kappa lock-in decisively.
            tapes_fd = generate_exogenous(200, 120, 0.35, 0.002, 701, variant="fixed_duration")
            m_raw = _rollout(tapes_fd, 4, GridPolicy("active", fit, 200, bank))
            m_uk = _rollout(
                tapes_fd, 4,
                AdaptiveGridPolicy("active", fit, 200, bank, prior_mode="uniform_kappa", floor_eps=0.02),
            )
            est_fd = rao_blackwell_paired_estimate(m_uk, m_raw, n_resamples=300, seed=9)
            self.assertGreater(est_fd["mean"], 0.4)
            self.assertGreater(est_fd["low"], 0.0)

            # State-dependence stress: sign-weighted residual detects positive slope cleanly.
            fit_sd = _FixedModelFit(0.65, 0.02)
            tapes_sd = generate_exogenous(200, 120, 0.65, 0.02, 702, variant="state_dependence")
            env = BatchedEnvironment(tapes_sd, qmax=4)
            pol = AdaptiveGridPolicy(
                "active", fit_sd, 200, bank, prior_mode="raw", adapt_signal_slope=True, slope_ridge=10.0,
            )
            pos_res, neg_res = [], []
            for _ in range(120):
                obs = env.observe()
                pre_rho = pol.predict_rho()
                fb = env.step(pol.choose(obs))
                sr = sign_weighted_residual(fb.signal, fb.return_, fb.action, fb.fills, pre_rho)
                mp = (fb.signal == 1) & (sr["submitted_sides"] > 0)
                mm = (fb.signal == -1) & (sr["submitted_sides"] > 0)
                if np.any(mp):
                    pos_res.append(float(np.mean(sr["signed_residual"][mp])))
                if np.any(mm):
                    neg_res.append(float(np.mean(sr["signed_residual"][mm])))
                pol.update(fb)
            env.finalize()
            self.assertGreater(float(np.mean(pos_res)), 0.03)
            self.assertLess(float(np.mean(neg_res)), -0.03)
            self.assertGreater(float(np.mean(pol.gamma_hat)), 0.03)


if __name__ == "__main__":
    unittest.main()
