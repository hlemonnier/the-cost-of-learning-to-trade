"""Mathematical, structural, compactness, and statistical tests for bayes_adaptive."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.special import ndtr, ndtri, roots_hermitenorm

from trade_learning.bayes_adaptive import (
    BELIEF_GEOMETRIES,
    REGIME_MODES,
    CompactPolicyTable,
    JointSolverSpec,
    coordinates_to_joint,
    filter_step_general,
    grid_axes,
    grid_coordinates,
    joint_to_coordinates,
    observation_log_likelihood_general,
    solve_bayes_adaptive,
    solve_known_model,
    update_joint,
)
from trade_learning.bayes_adaptive import phase_boundary
from trade_learning.bayes_adaptive.phase_boundary import (
    default_phase_boundary_cases,
    evaluate_policies_rb,
    run_phase_boundary,
)
from trade_learning.bayes_adaptive.solver import _corners, _regime_rhos
from trade_learning.control import solve_control
from trade_learning.model import (
    ACTIONS,
    CP,
    CT,
    DEPTH,
    LAMBDA,
    MU,
    SIGMA,
    H,
    K,
    admissible,
    fill_probability,
)
from trade_learning.numerics import stable_argmax


def _selected_outcomes(action: int) -> list[tuple[int, int]]:
    if action >= 9:
        return [(-1, -1)]
    bid_d, ask_d = int(ACTIONS[action, 0]), int(ACTIONS[action, 1])
    bid_vals = (-1,) if bid_d < 0 else (0, 1)
    ask_vals = (-1,) if ask_d < 0 else (0, 1)
    return [(bf, af) for bf in bid_vals for af in ask_vals]


def _oracle_likelihood(
    x: int,
    z: np.ndarray,
    action: int,
    fills: tuple[int, int],
    thetas: tuple[float, float],
    regime_mode: str,
) -> np.ndarray:
    """Direct 4-state emission probabilities shape (len(z), 4)."""
    out = np.ones((len(z), 4), dtype=np.float64)
    if action >= 9:
        return out
    for side_idx, side in enumerate((1, -1)):
        depth = int(ACTIONS[action, side_idx])
        if depth < 0:
            continue
        thr = float(ndtri(fill_probability(x, side, depth)))
        direction = 1.0 if fills[side_idx] == 1 else -1.0
        for m in (0, 1):
            rm, rp = _regime_rhos(thetas[m], regime_mode)
            for hi, rho in enumerate((rm, rp)):
                scale = np.sqrt(1.0 - rho * rho)
                out[:, 2 * m + hi] *= ndtr(direction * (thr - rho * side * z) / scale)
    return out


def _oracle_direct_q1(
    q: int,
    x: int,
    joint: np.ndarray,
    qmax: int,
    thetas: tuple[float, float],
    regime_mode: str,
    gh_order: int = 81,
) -> np.ndarray:
    """Direct Gaussian quadrature 1-step Bellman Q-vector."""
    nodes, weights = roots_hermitenorm(gh_order)
    weights = weights / np.sqrt(2.0 * np.pi)
    legal = admissible(np.array([q]), qmax)[0]
    res = np.full(11, -np.inf, dtype=np.float64)
    for action in np.flatnonzero(legal):
        total = 0.0
        for fills in _selected_outcomes(int(action)):
            lik = _oracle_likelihood(x, nodes, int(action), fills, thetas, regime_mode)
            mass = lik @ joint
            if action >= 9:
                side = 1 if action == 9 else -1
                dq = side
                cash = -(H + CT)
            else:
                dq = 0
                cash = 0.0
                for si, side in enumerate((1, -1)):
                    if fills[si] == 1:
                        dq += side
                        cash += H + DEPTH * int(ACTIONS[action, si]) - CP
            ret = MU * x + SIGMA * nodes
            payoff = cash + (q + dq) * ret - LAMBDA * q * q - (H + CT) * abs(q + dq)
            total += float(np.sum(weights * mass * payoff))
        res[action] = total
    return res


def _oracle_direct_q2(
    q: int,
    x: int,
    joint: np.ndarray,
    qmax: int,
    thetas: tuple[float, float],
    kappas: tuple[float, float],
    regime_mode: str,
    gh_order: int = 41,
) -> np.ndarray:
    """Direct 2-step Bellman Q-vector by nested exact quadrature."""
    nodes, weights = roots_hermitenorm(gh_order)
    weights = weights / np.sqrt(2.0 * np.pi)
    legal = admissible(np.array([q]), qmax)[0]
    res = np.full(11, -np.inf, dtype=np.float64)
    t_mat = np.zeros((4, 4), dtype=np.float64)
    for m, kappa in enumerate(kappas):
        t_mat[2 * m : 2 * m + 2, 2 * m : 2 * m + 2] = [
            [1.0 - kappa, kappa],
            [kappa, 1.0 - kappa],
        ]
    for action in np.flatnonzero(legal):
        total = 0.0
        for fills in _selected_outcomes(int(action)):
            lik = _oracle_likelihood(x, nodes, int(action), fills, thetas, regime_mode)
            if action >= 9:
                side = 1 if action == 9 else -1
                dq = side
                cash = -(H + CT)
            else:
                dq = 0
                cash = 0.0
                for si, side in enumerate((1, -1)):
                    if fills[si] == 1:
                        dq += side
                        cash += H + DEPTH * int(ACTIONS[action, si]) - CP
            q_next = q + dq
            for z_val, w_val, lik_row in zip(nodes, weights, lik):
                unnorm = joint * lik_row
                mass = float(unnorm.sum())
                if mass <= 0.0:
                    continue
                next_joint = (unnorm / mass) @ t_mat
                ret = MU * x + SIGMA * float(z_val)
                step_r = cash + q_next * ret - LAMBDA * q * q
                cont = 0.0
                for next_xi, next_x in enumerate((-1, 0, 1)):
                    q1_next = _oracle_direct_q1(
                        q_next, next_x, next_joint, qmax, thetas, regime_mode, gh_order=41
                    )
                    cont += float(K[x + 1, next_xi]) * float(np.max(q1_next))
                total += float(w_val) * mass * (step_r + cont)
        res[action] = total
    return res


@pytest.mark.parametrize("regime_mode", REGIME_MODES)
def test_likelihood_mass_conservation_and_benign_independence(regime_mode: str) -> None:
    thetas = (0.15, 0.75)
    max_err = 0.0
    for x in (-1, 0, 1):
        for action in range(11):
            outcomes = _selected_outcomes(action)
            for z in (-2.4, 0.0, 1.7):
                r = MU * x + SIGMA * z
                total = np.zeros((2, 2), dtype=np.float64)
                for fills in outcomes:
                    ll = observation_log_likelihood_general(
                        np.array([x]),
                        np.array([r]),
                        np.array([action]),
                        np.array([fills]),
                        thetas,
                        regime_mode=regime_mode,
                    )[0]
                    total += np.exp(ll)
                max_err = max(max_err, float(np.max(np.abs(total - 1.0))))
    assert max_err < 1e-14

    if regime_mode == "benign_toxic":
        # Benign state (H=-1, index 0) must have rho=0, hence likelihood independent of z
        r_lo = MU * 1 + SIGMA * (-2.0)
        r_hi = MU * 1 + SIGMA * (2.0)
        ll_lo = observation_log_likelihood_general(
            np.array([1]), np.array([r_lo]), np.array([4]), np.array([[1, 0]]),
            thetas, regime_mode="benign_toxic",
        )[0, :, 0]
        ll_hi = observation_log_likelihood_general(
            np.array([1]), np.array([r_hi]), np.array([4]), np.array([[1, 0]]),
            thetas, regime_mode="benign_toxic",
        )[0, :, 0]
        np.testing.assert_allclose(ll_lo, ll_hi, atol=1e-15)


@pytest.mark.parametrize("regime_mode", REGIME_MODES)
def test_joint_filter_exactness_and_invariances(regime_mode: str) -> None:
    thetas = (0.20, 0.65)
    kappas = (0.002, 0.15)
    t_mat = np.zeros((4, 4), dtype=np.float64)
    for m, k in enumerate(kappas):
        t_mat[2 * m : 2 * m + 2, 2 * m : 2 * m + 2] = [[1.0 - k, k], [k, 1.0 - k]]

    joints = np.array(
        [
            [0.25, 0.25, 0.25, 0.25],
            [0.12, 0.38, 0.31, 0.19],
            [0.20, 0.80, 0.0, 0.0],
            [0.0, 0.0, 0.70, 0.30],
        ]
    )
    for joint in joints:
        for action in (0, 1, 4, 8, 9, 10):
            for fills in _selected_outcomes(action):
                x, z = 1, 0.85
                r = MU * x + SIGMA * z
                got = update_joint(
                    joint[None, :],
                    np.array([x]),
                    np.array([r]),
                    np.array([action]),
                    np.array([fills]),
                    thetas=thetas,
                    kappas=kappas,
                    mode="bayes",
                    regime_mode=regime_mode,
                )[0]
                lik = _oracle_likelihood(x, np.array([z]), action, fills, thetas, regime_mode)[0]
                expected = ((joint * lik) / float(np.sum(joint * lik))) @ t_mat
                np.testing.assert_allclose(got, expected, atol=1e-13)
                # Verify no-feedback actions preserve model weights identically
                if action in (0, 9, 10):
                    assert abs(float(got[:2].sum() - joint[:2].sum())) < 1e-15

    # Equal-theta cold start has strictly zero first-step model information
    cold = np.array([[0.25, 0.25, 0.25, 0.25]])
    eq_updated = update_joint(
        cold,
        np.array([0]),
        np.array([0.45]),
        np.array([4]),
        np.array([[1, 0]]),
        thetas=(0.35, 0.35),
        kappas=(0.002, 0.10),
        regime_mode=regime_mode,
    )[0]
    assert abs(float(eq_updated[:2].sum()) - 0.5) < 1e-15

    # Unequal-theta cold start has strictly positive first-step model update
    neq_updated = update_joint(
        cold,
        np.array([0]),
        np.array([0.75]),
        np.array([4]),
        np.array([[1, 0]]),
        thetas=(0.05, 0.75),
        kappas=(0.002, 0.10),
        regime_mode=regime_mode,
    )[0]
    assert abs(float(neq_updated[:2].sum()) - 0.5) > 1e-3

    # Verify filter_step_general agrees with update_joint
    p_init = np.array([[0.15, 0.35, 0.30, 0.20]])
    c = joint_to_coordinates(p_init)
    w_init = np.column_stack((c[:, 0], 1.0 - c[:, 0]))
    next_b, next_lw, _ = filter_step_general(
        c[:, 1:],
        np.log(w_init),
        np.array([-1]),
        np.array([0.22]),
        np.array([5]),
        np.array([[1, 1]]),
        thetas,
        kappas,
        regime_mode=regime_mode,
    )
    next_w = np.exp(next_lw)
    via_filter = np.stack((next_w * (1.0 - next_b), next_w * next_b), axis=-1).reshape(1, 4)
    via_joint = update_joint(
        p_init,
        np.array([-1]),
        np.array([0.22]),
        np.array([5]),
        np.array([[1, 1]]),
        thetas=thetas,
        kappas=kappas,
        regime_mode=regime_mode,
    )
    np.testing.assert_allclose(via_filter, via_joint, atol=1e-13)


@pytest.mark.parametrize(
    ("thetas", "regime_mode"),
    [
        ((0.35, 0.35), "symmetric"),
        ((0.10, 0.70), "symmetric"),
        ((0.15, 0.65), "benign_toxic"),
    ],
)
def test_one_step_and_two_step_direct_quadrature_oracle(
    thetas: tuple[float, float], regime_mode: str
) -> None:
    kappas = (0.002, 0.12)
    target = np.array([0.15, 0.35, 0.35, 0.15])
    two_step_errors = []
    # The nested-quadrature oracle does not depend on the solver grid. Solve it once.
    exp2 = _oracle_direct_q2(0, 0, target, 2, thetas, kappas, regime_mode)
    for wp, bp, gh in ((5, 9, 15), (9, 17, 25)):
        spec = JointSolverSpec(
            thetas=thetas,
            kappas=kappas,
            horizon=2,
            qmax=2,
            weight_points=wp,
            belief_points=bp,
            quadrature_points=gh,
            known_belief_points=65,
            known_quadrature_points=41,
            belief_geometry="endpoint_sine",
            regime_mode=regime_mode,
        )
        res = solve_bayes_adaptive(spec, retain_q=True)
        tol1 = 1e-10 if gh >= 25 else 5e-7
        for q, x in ((0, 0), (2, 1), (-2, -1)):
            got1 = res.q_values("bayes", 1, q, x, target)
            exp1 = _oracle_direct_q1(q, x, target, 2, thetas, regime_mode)
            legal = admissible(np.array([q]), 2)[0]
            assert np.isneginf(got1[~legal]).all()
            np.testing.assert_allclose(got1[legal], exp1[legal], atol=tol1, rtol=0.0)

        got2 = res.q_values("bayes", 2, 0, 0, target)
        legal0 = admissible(np.array([0]), 2)[0]
        two_step_errors.append(float(np.max(np.abs(got2[legal0] - exp2[legal0]))))
    assert two_step_errors[1] < 0.0015
    assert two_step_errors[1] < two_step_errors[0]

    # Sign symmetry check: (q, x) <-> (-q, -x) swaps bid/ask depths & market buy/sell
    swap = {
        i: next(
            j
            for j in range(9)
            if ACTIONS[j, 0] == ACTIONS[i, 1] and ACTIONS[j, 1] == ACTIONS[i, 0]
        )
        for i in range(9)
    }
    swap.update({9: 10, 10: 9})
    left = _oracle_direct_q1(1, 1, target, 2, thetas, regime_mode)
    right = _oracle_direct_q1(-1, -1, target, 2, thetas, regime_mode)
    for a in range(11):
        if np.isfinite(left[a]):
            assert abs(float(left[a] - right[swap[a]])) < 1e-12


def test_grid_geometries_and_multilinear_interpolation() -> None:
    rng = np.random.default_rng(42)
    pts = np.concatenate(
        (
            rng.uniform(size=(200, 3)),
            np.stack(
                np.meshgrid([0.0, 0.5, 1.0], [0.0, 0.5, 1.0], [0.0, 0.5, 1.0], indexing="ij"),
                axis=-1,
            ).reshape(-1, 3),
        )
    )

    def poly(c: np.ndarray) -> np.ndarray:
        w, b0, b1 = c[:, 0], c[:, 1], c[:, 2]
        return 1.0 + 2.0 * w - 3.0 * b0 + 0.5 * b1 + 1.2 * w * b0 - 0.4 * w * b1 + 0.7 * b0 * b1

    for geom in BELIEF_GEOMETRIES:
        spec = JointSolverSpec(
            weight_points=7, belief_points=11, quadrature_points=15, belief_geometry=geom
        )
        axes = grid_axes(spec)
        for ax in axes:
            assert ax[0] == 0.0 and ax[-1] == 1.0 and ax[len(ax) // 2] == 0.5
            assert np.all(np.diff(ax) > 0.0)
        nodal = poly(grid_coordinates(spec))
        interp = np.zeros(len(pts))
        mass = np.zeros(len(pts))
        for col, wt in _corners(pts, axes):
            assert float(np.min(wt)) >= -1e-15
            interp += wt * nodal[col]
            mass += wt
        np.testing.assert_allclose(mass, 1.0, atol=1e-14)
        np.testing.assert_allclose(interp, poly(pts), atol=1e-14)


def test_structural_reductions_and_known_model_agreement() -> None:
    # 1. Duplicate models collapse to scalar known-model optimum
    dup_spec = JointSolverSpec(
        thetas=(0.35, 0.35),
        kappas=(0.02, 0.02),
        horizon=5,
        qmax=2,
        weight_points=7,
        belief_points=15,
        quadrature_points=15,
        known_belief_points=65,
        known_quadrature_points=41,
        belief_geometry="chebyshev",
    )
    dup_res = solve_bayes_adaptive(dup_spec, retain_q=True)
    cold = np.array([0.25, 0.25, 0.25, 0.25])
    q_ba = dup_res.q_values("bayes", 5, 0, 0, cold)
    q_km = dup_res.known_q_values(0, 5, 0, 0, cold)
    np.testing.assert_allclose(q_ba, q_km, atol=3e-3)

    # Equal conditional beliefs -> weighted_q matches known_q to machine precision
    same_cond = coordinates_to_joint(np.array([0.3, 0.65, 0.65]))
    np.testing.assert_allclose(
        dup_res.q_values("weighted_q", 5, 1, -1, same_cond),
        dup_res.known_q_values(0, 5, 1, -1, same_cond),
        atol=1e-12,
    )

    # 2. Zero theta makes bayes == frozen_model == no_feedback identically
    z_spec = JointSolverSpec(
        thetas=(0.0, 0.0),
        kappas=(0.002, 0.10),
        horizon=5,
        qmax=2,
        weight_points=5,
        belief_points=9,
        quadrature_points=15,
        known_belief_points=33,
        known_quadrature_points=21,
    )
    z_res = solve_bayes_adaptive(z_spec, retain_q=True)
    for mode in ("frozen_model", "no_feedback"):
        np.testing.assert_allclose(
            z_res.value_tables["bayes"], z_res.value_tables[mode], atol=1e-12
        )
        legal = np.isfinite(z_res.q_tables["bayes"])
        np.testing.assert_allclose(
            z_res.q_tables["bayes"][legal], z_res.q_tables[mode][legal], atol=1e-12
        )

    # 3. Singleton model weight (w=1) agrees with scalar known-model value
    sing_res = solve_bayes_adaptive(
        JointSolverSpec(
            thetas=(0.35, 0.35),
            kappas=(0.002, 0.10),
            horizon=6,
            qmax=2,
            weight_points=7,
            belief_points=17,
            quadrature_points=17,
            known_belief_points=97,
            known_quadrature_points=41,
        )
    )
    sing_joint = coordinates_to_joint(np.array([1.0, 0.5, 0.2]))
    v_ba_sing = float(sing_res.values("bayes", 6, 0, 0, sing_joint))
    v_u0_sing = float(sing_res.revelation_value(0, 6, 0, 0, sing_joint))
    assert abs(v_ba_sing - v_u0_sing) < 2e-3

    # 4. Our Chebyshev scalar solver matches core trade_learning.control.solve_control
    ours = solve_known_model(0.35, 0.02, 10, 2, belief_points=161, quadrature_points=61)
    core = solve_control(0.35, 0.02, 10, 2, belief_points=321, quadrature_points=81, mode="active")
    assert abs(float(ours.values[10, 2, 1, 80]) - float(core.values[10, 2, 1, 160])) < 5e-4


def test_delayed_revelation_hierarchy_and_bellman_optimality() -> None:
    spec = JointSolverSpec(
        thetas=(0.75, 0.75),
        kappas=(0.002, 0.25),
        horizon=12,
        qmax=2,
        weight_points=11,
        belief_points=21,
        quadrature_points=17,
        known_belief_points=129,
        known_quadrature_points=51,
        belief_geometry="endpoint_sine",
    )
    res = solve_bayes_adaptive(spec, eval_policies=True)

    # Exact algebraic dominance on ALL grid nodes for all horizons:
    # V_BA >= V_FM_eval, V_WQ_eval, V_NF_eval (same operator & terminal value!)
    for eval_key in ("weighted_q_eval", "frozen_model_eval", "no_feedback_eval"):
        diff = res.value_tables["bayes"] - res.eval_value_tables[eval_key]
        assert float(np.min(diff)) >= -1e-11

    # Cold-start delayed-revelation hierarchy U0 >= U1 >= U2 >= U3 >= V_BA >= V_WQ, V_FM, V_NF
    cold = res.cold_start_summary()
    tol = 5e-4
    assert cold["U0"] >= cold["U1"] - tol
    assert cold["U1"] >= cold["U2"] - tol
    assert cold["U2"] >= cold["U3"] - tol
    assert cold["U3"] >= cold["V_BA"] - tol
    assert cold["V_BA"] >= cold["V_FM_eval"] - 1e-11
    assert cold["V_BA"] >= cold["V_WQ_eval"] - 1e-11
    assert cold["V_BA"] >= cold["V_NF_eval"] - 1e-11

    # Short-horizon exact identity: U^d_n == V^BA_n when d >= n
    cold_p = np.array([0.25, 0.25, 0.25, 0.25])
    for n in (1, 2, 3):
        u_n = float(res.revelation_value(n, n, 0, 0, cold_p))
        v_n = float(res.values("bayes", n, 0, 0, cold_p))
        assert abs(u_n - v_n) < 5e-4


def test_compact_int8_policy_and_turnpike_equivalence() -> None:
    spec = JointSolverSpec(
        thetas=(0.35, 0.35),
        kappas=(0.002, 0.10),
        horizon=25,
        qmax=2,
        weight_points=7,
        belief_points=13,
        quadrature_points=15,
        known_belief_points=65,
        known_quadrature_points=31,
    )
    res_comp = solve_bayes_adaptive(spec, retain_q=True, turnpike_compress=True)
    res_full = solve_bayes_adaptive(spec, retain_q=False, turnpike_compress=False)

    coords = grid_coordinates(spec)
    joints = coordinates_to_joint(coords)

    for kind in ("bayes", "frozen_model", "no_feedback"):
        pt_comp = res_comp.policy_tables[kind]
        pt_full = res_full.policy_tables[kind]
        assert pt_comp.actions.dtype == np.int8
        assert pt_comp.compression_ratio >= 88.0
        for rem in range(1, spec.horizon + 1):
            # Compressed turnpike slice equals uncompressed slice identically
            np.testing.assert_array_equal(pt_comp.slice_at(rem), pt_full.slice_at(rem))
            # Compact int8 actions equal stable_argmax(dense float64 Q) on 100% of grid nodes
            expected = stable_argmax(res_comp.q_tables[kind][rem], axis=-1).astype(np.int8)
            np.testing.assert_array_equal(pt_comp.slice_at(rem), expected)

    # Verify on-the-fly bellman_q agrees with retained q_tables at grid states
    sample_idx = np.array([0, 40, len(coords) // 2, len(coords) - 1])
    got_bq = res_comp.bellman_q("bayes", 10, 0, 0, joints[sample_idx])
    ref_q = res_comp.q_tables["bayes"][10, spec.qmax, 1, sample_idx]
    np.testing.assert_allclose(got_bq, ref_q, atol=1e-12)

    # Explicitly check CompactPolicyTable turnpike clamping on a synthetic stationary array
    synth = np.zeros((10, 5, 3, 4), dtype=np.int8)
    synth[0] = 1
    synth[1] = 2
    synth[2:] = 4
    table = CompactPolicyTable.from_full_actions(synth, qmax=2, compress=True)
    assert table.turnpike_horizon == 3
    for rem in range(1, 11):
        np.testing.assert_array_equal(table.slice_at(rem), synth[rem - 1])


@pytest.mark.parametrize("regime_mode", REGIME_MODES)
def test_rao_blackwell_unbiasedness_and_variance_reduction(regime_mode: str) -> None:
    spec = JointSolverSpec(
        thetas=(0.35, 0.35),
        kappas=(0.002, 0.10),
        horizon=15,
        qmax=2,
        weight_points=9,
        belief_points=17,
        quadrature_points=15,
        known_belief_points=81,
        known_quadrature_points=31,
        belief_geometry="endpoint_sine",
        regime_mode=regime_mode,
    )
    res = solve_bayes_adaptive(spec, eval_policies=True)
    mc = evaluate_policies_rb(
        res,
        replicates_per_model=10,
        episodes_per_replicate=200,
        root_seed=123456,
        use_compact_policy=True,
    )
    cold = res.cold_start_summary()

    # 1. Raw, CV, and RB means agree within sampling uncertainty (unbiasedness)
    for pol in ("bayes", "weighted_q", "frozen_model", "no_feedback", "known_parameter"):
        raw = mc["policy_means"][pol]["raw"]
        cv = mc["policy_means"][pol]["cv"]
        rb = mc["policy_means"][pol]["rb"]
        assert abs(raw["mean"] - rb["mean"]) <= 3.5 * raw["se"] + 1e-6
        assert abs(raw["mean"] - cv["mean"]) <= 3.5 * raw["se"] + 1e-6
        assert rb["se"] < raw["se"]

    # 2. Substantial variance reduction on paired contrasts (symmetric regime)
    if regime_mode == "symmetric":
        c = mc["contrasts"]["bayes_minus_weighted_q"]
        assert c["se_reduction_rb"] >= 2.0
        assert c["variance_reduction_rb"] >= 4.0
        # RB realized policy means match exact DP cold-start values closely
        ba_rb = mc["policy_means"]["bayes"]["rb"]
        wq_rb = mc["policy_means"]["weighted_q"]["rb"]
        assert abs(ba_rb["mean"] - cold["V_BA"]) <= 4.0 * ba_rb["se"] + 0.015
        assert abs(wq_rb["mean"] - cold["V_WQ_eval"]) <= 4.0 * wq_rb["se"] + 0.015


def test_rao_blackwell_mixture_follows_prior_weight() -> None:
    """The simulated model mixture must match the prior that the policies assume."""
    spec = JointSolverSpec(
        thetas=(0.75, 0.75),
        kappas=(0.002, 0.25),
        horizon=12,
        qmax=2,
        weight_points=11,
        belief_points=13,
        quadrature_points=11,
        known_belief_points=81,
        known_quadrature_points=31,
    )
    res = solve_bayes_adaptive(spec, eval_policies=True)
    for w0 in (0.5, 0.9):
        mc = evaluate_policies_rb(
            res, replicates_per_model=6, episodes_per_replicate=500, prior_weight0=w0
        )
        joint = np.array([w0, w0, 1.0 - w0, 1.0 - w0]) / 2.0
        for policy, table in (("bayes", "bayes"), ("weighted_q", "weighted_q_eval")):
            rb = mc["policy_means"][policy]["rb"]
            exact = float(res.values(table, spec.horizon, 0, 0, joint))
            assert abs(rb["mean"] - exact) <= 4.0 * rb["se"] + 0.015


def test_phase_boundary_default_output_is_not_curated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _stop(*args: object, **kwargs: object) -> None:
        raise RuntimeError("stop before solving")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(phase_boundary, "run_phase_boundary", _stop)
    for argv in (["prog", "--smoke"], ["prog"]):
        monkeypatch.setattr("sys.argv", argv)
        with pytest.raises(RuntimeError, match="stop before solving"):
            phase_boundary.main()
    assert not (tmp_path / "results").exists()
    assert (tmp_path / "outputs" / "reproduction").is_dir()


def test_phase_boundary_smoke_runner() -> None:
    cases = default_phase_boundary_cases(smoke=True)[:1]
    rows = run_phase_boundary(
        cases,
        weight_points=5,
        belief_points=9,
        quadrature_points=15,
        known_belief_points=41,
        known_quadrature_points=21,
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["V_BA"] >= row["V_WQ_eval"] - 1e-11
    assert row["compression_ratio_bayes"] >= 88.0
