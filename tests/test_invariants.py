"""Mechanical invariants for core model, boundaries, numerics, protocol, statistics, and frozen identities."""
from __future__ import annotations

from copy import deepcopy
import dataclasses
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from trade_learning import run
from trade_learning.control import CacheIntegrityError, load_control, save_control, solve_control
from trade_learning.environment import (
    BatchedEnvironment,
    ExogenousBatch,
    generate_exogenous,
    generate_uniform_pilot,
)
from trade_learning.filtering import filter_step, observation_log_likelihood
from trade_learning.model import (
    ACTIONS,
    CP,
    CT,
    DEPTH,
    H,
    K,
    LAMBDA,
    MU,
    SIGMA,
    admissible,
    fill_probability,
)
from trade_learning.numerics import (
    CONTROL_FORMAT_VERSION,
    TIE_ABSOLUTE_TOLERANCE,
    artifact_fingerprint,
    numerical_contract,
    stable_argmax,
)
from trade_learning.policies import CANDIDATE_KAPPA, CANDIDATE_THETA, POLICIES, TableBank
from trade_learning.protocol import (
    load_configuration,
    resolve_protocol,
    validate_configuration,
    validate_inference_support,
    validate_protocol,
)
from trade_learning.statistics import clustered_estimate, stratified_estimate, validate_campaign


REPO_ROOT = Path(__file__).resolve().parents[1]
RETIRED_MASTER_SEED = 260924137
CORE_SEED_NAMESPACES = frozenset({11, 12, 21, 22, 23})


def _forced_batch(episodes: int = 1, horizon: int = 1, z: float = 0.5, ub: float = -100.0, ua: float = -100.0):
    return ExogenousBatch(
        x=np.zeros((episodes, horizon + 1), dtype=np.int8),
        h=np.ones((episodes, horizon), dtype=np.int8),
        z=np.full((episodes, horizon), z, dtype=np.float64),
        u_bid=np.full((episodes, horizon), ub, dtype=np.float64),
        u_ask=np.full((episodes, horizon), ua, dtype=np.float64),
        theta=0.35,
        kappa=0.02,
        variant="nominal",
    )


class TestModelConstantsAndAdmissibility(unittest.TestCase):
    def test_frozen_constants_and_immutability(self):
        self.assertEqual(H, 0.025)
        self.assertEqual(DEPTH, 0.025)
        self.assertEqual(CP, 0.001)
        self.assertEqual(CT, 0.002)
        self.assertEqual(LAMBDA, 0.002)
        self.assertEqual(MU, 0.03)
        self.assertEqual(SIGMA, 0.30)

        self.assertEqual(K.shape, (3, 3))
        self.assertEqual(K.dtype, np.float64)
        self.assertFalse(K.flags.writeable)
        np.testing.assert_allclose(K.sum(axis=1), np.ones(3), atol=1e-15)

        expected_actions = np.asarray(
            list(itertools.product((-1, 0, 1), repeat=2)) + [(-2, -2)] * 2,
            dtype=np.int8,
        )
        self.assertEqual(ACTIONS.shape, (11, 2))
        self.assertFalse(ACTIONS.flags.writeable)
        np.testing.assert_array_equal(ACTIONS, expected_actions)

    def test_simultaneous_fill_admissibility_safety(self):
        for qmax in (1, 2, 5):
            for q in range(-qmax, qmax + 1):
                expected = []
                for action_id, depths in enumerate(ACTIONS):
                    if action_id < 9:
                        choices = [(0, 1) if int(d) >= 0 else (0,) for d in depths]
                        safe = all(abs(q + fb - fa) <= qmax for fb, fa in itertools.product(*choices))
                    else:
                        safe = abs(q + (1 if action_id == 9 else -1)) <= qmax
                    expected.append(safe)
                actual = admissible(q, qmax)
                np.testing.assert_array_equal(actual, expected)
                self.assertTrue(actual[0], "Abstain must always be admissible")
            # At +qmax, even a two-sided quote submitting a bid must be rejected.
            at_upper = admissible(qmax, qmax)
            self.assertFalse(np.any(at_upper[:9] & (ACTIONS[:9, 0] >= 0)))
            self.assertFalse(at_upper[9])
            # At -qmax, even a two-sided quote submitting an ask must be rejected.
            at_lower = admissible(-qmax, qmax)
            self.assertFalse(np.any(at_lower[:9] & (ACTIONS[:9, 1] >= 0)))
            self.assertFalse(at_lower[10])

    def test_admissible_rejects_invalid_inputs(self):
        for bad_qmax in (0, -1, 1.5, True, False):
            with self.assertRaises(ValueError):
                admissible(0, bad_qmax)
        for bad_q in (6, -6, 0.5, np.nan):
            with self.assertRaises(ValueError):
                admissible(bad_q, 5)

    def test_fill_probability_formula_and_monotonicity(self):
        for x in (-1, 0, 1):
            for side in (1, -1):
                p0 = float(fill_probability(x, side, 0))
                p1 = float(fill_probability(x, side, 1))
                self.assertTrue(0.0 < p1 < p0 < 1.0)
                expected0 = 1.0 / (1.0 + np.exp(0.3 + 0.2 * side * x))
                expected1 = 1.0 / (1.0 + np.exp(1.0 + 0.2 * side * x))
                self.assertAlmostEqual(p0, expected0, places=15)
                self.assertAlmostEqual(p1, expected1, places=15)


class TestNumericalContractAndControl(unittest.TestCase):
    def test_tie_tolerance_and_stable_argmax(self):
        self.assertEqual(TIE_ABSOLUTE_TOLERANCE, 1e-12)
        self.assertEqual(CONTROL_FORMAT_VERSION, 3)
        contract = numerical_contract()
        self.assertEqual(contract["score_dtype"], "float64")
        self.assertEqual(contract["tie_absolute_tolerance"], 1e-12)
        self.assertEqual(contract["tie_relative_tolerance"], 0.0)

        self.assertEqual(int(stable_argmax(np.array([1.0, 1.0, 0.0]))), 0)
        self.assertEqual(int(stable_argmax(np.array([1.0, 1.0 + 5e-13, 0.0]))), 0)
        self.assertEqual(int(stable_argmax(np.array([1.0, 1.0 + 2e-12, 0.0]))), 1)
        self.assertEqual(int(stable_argmax(np.array([1e6, 1e6 + 1e-7]))), 1)
        self.assertEqual(
            int(stable_argmax(np.array([9.0, 1.0, 1.0]), np.array([False, True, True]))),
            1,
        )

        for bad in (
            np.array([-np.inf, -np.inf]),
            np.array([0.0, np.nan]),
            np.array([0.0, np.inf]),
            np.array([]),
        ):
            with self.assertRaises(ValueError):
                stable_argmax(bad)

    def test_solve_control_dtypes_bellman_consistency_and_modes(self):
        sol = solve_control(0.35, 0.02, horizon=4, qmax=2, belief_points=9, quadrature_points=15, mode="active")
        self.assertEqual(sol.beliefs.dtype, np.float64)
        self.assertEqual(sol.values.dtype, np.float64)
        self.assertEqual(sol.q_values.dtype, np.float64)
        self.assertTrue(np.all(np.isneginf(sol.q_values[0])))

        terminal = -(H + CT) * np.abs(np.arange(-2, 3))[:, None, None]
        np.testing.assert_array_equal(sol.values[0], np.broadcast_to(terminal, sol.values[0].shape))

        chosen = stable_argmax(sol.q_values[1:])
        expected_v = np.take_along_axis(sol.q_values[1:], chosen[..., None], axis=-1)[..., 0]
        np.testing.assert_array_equal(sol.values[1:], expected_v)

        full_sol = solve_control(0.35, 0.02, horizon=2, qmax=2, belief_points=9, quadrature_points=15, mode="full")
        np.testing.assert_array_equal(full_sol.beliefs, np.array([0.0, 1.0], dtype=np.float64))

        taker_sol = solve_control(0.35, 0.02, horizon=2, qmax=2, belief_points=9, quadrature_points=15, mode="taker")
        self.assertTrue(np.all(np.isneginf(taker_sol.q_values[1:, ..., 1:9])))

    def test_quick_control_verifier_passes_on_the_default_grid(self):
        """The documented standalone verifier must hold on nonuniform belief grids."""
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                [sys.executable, str(REPO_ROOT / "verification" / "verify_control.py"),
                 "--quick", "--output", str(Path(tmp) / "reduced_control.json")],
                cwd=REPO_ROOT, capture_output=True, text=True,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class TestInformationBoundaryAndEnvironment(unittest.TestCase):
    def test_public_observation_and_feedback_isolation(self):
        tape = generate_exogenous(8, 12, 0.65, 0.02, seed=117)
        env = BatchedEnvironment(tape, qmax=2)
        obs = env.observe()

        self.assertEqual(
            {f.name for f in dataclasses.fields(obs)},
            {"t", "horizon", "qmax", "price", "signal", "cash", "inventory", "admissible_actions"},
        )
        forbidden_tokens = ("theta", "kappa", "seed", "regime", "hidden", "u_bid", "u_ask", "counterfactual", "tapes")
        for field_name in (f.name for f in dataclasses.fields(obs)):
            self.assertFalse(any(tok in field_name.lower() for tok in forbidden_tokens))

        for arr in (obs.price, obs.signal, obs.cash, obs.inventory, obs.admissible_actions):
            self.assertFalse(arr.flags.writeable)

        # Forcing a caller copy writable must not mutate internal evaluator state.
        obs.inventory.setflags(write=True)
        obs.inventory[:] = 2
        np.testing.assert_array_equal(env.observe().inventory, np.zeros(8))

        with self.assertRaises(dataclasses.FrozenInstanceError):
            obs.t = 5  # type: ignore[misc]

        feedback = env.step(np.zeros(8, dtype=np.int64))
        for field_name in (f.name for f in dataclasses.fields(feedback)):
            self.assertFalse(any(tok in field_name.lower() for tok in forbidden_tokens))
        for arr in (
            feedback.action,
            feedback.signal,
            feedback.return_,
            feedback.submitted,
            feedback.fills,
            feedback.execution_prices,
            feedback.executed_quantities,
            feedback.fees,
        ):
            self.assertFalse(arr.flags.writeable)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            feedback.t = 99  # type: ignore[misc]

    def test_fill_encoding_atomic_rejection_and_terminal_liquidation(self):
        # Submitted non-fill -> 0, unsubmitted side -> -1, market order -> [-1, -1] with CT fee.
        env_nofill = BatchedEnvironment(_forced_batch(episodes=2, horizon=1, ub=100.0, ua=100.0), qmax=2)
        fb_nofill = env_nofill.step(np.array([3, 9]))
        np.testing.assert_array_equal(fb_nofill.fills, np.array([[0, -1], [-1, -1]], dtype=np.int8))
        np.testing.assert_allclose(fb_nofill.fees, np.array([0.0, CT]), atol=1e-12)

        # Submitted fill -> 1, unsubmitted side -> -1, with CP fee.
        env_fill = BatchedEnvironment(_forced_batch(episodes=1, horizon=1, ub=-100.0, ua=-100.0), qmax=2)
        fb_fill = env_fill.step(np.array([3]))
        np.testing.assert_array_equal(fb_fill.fills, np.array([[1, -1]], dtype=np.int8))
        np.testing.assert_allclose(fb_fill.fees, np.array([CP]), atol=1e-12)

        # Atomic rejection at q == qmax preserves exact state.
        env_bound = BatchedEnvironment(_forced_batch(episodes=1, horizon=3, z=1.0), qmax=2)
        env_bound.step(np.array([9]))
        env_bound.step(np.array([9]))
        pre = env_bound.observe()
        for illegal in (3, 4, 9, -1, 11, 1.5):
            with self.assertRaises((ValueError, TypeError)):
                env_bound.step(np.array([illegal]))
            after = env_bound.observe()
            self.assertEqual(after.t, pre.t)
            np.testing.assert_array_equal(after.inventory, pre.inventory)
            np.testing.assert_array_equal(after.cash, pre.cash)

        env_bound.step(np.array([0]))
        metrics = env_bound.finalize()
        np.testing.assert_array_equal(env_bound.observe().inventory, np.array([0]))
        np.testing.assert_allclose(metrics["reconciliation_error"], 0.0, atol=1e-12)
        np.testing.assert_allclose(metrics["objective"], metrics["pnl"] - metrics["risk_penalty"], atol=1e-12)
        with self.assertRaises(RuntimeError):
            env_bound.finalize()
        with self.assertRaises(RuntimeError):
            env_bound.step(np.array([0]))

    def test_pilot_public_boundary_and_filter_stability(self):
        pilot = generate_uniform_pilot(
            episodes=8, horizon=12, theta=0.65, kappa=0.02, seed=117, policy_seed=119, qmax=2
        )
        data = pilot.as_dict()
        forbidden = ("theta", "kappa", "seed", "regime", "hidden", "u_bid", "u_ask", "counterfactual")
        self.assertFalse(any(word in key.lower() for key in data for word in forbidden))
        self.assertTrue(all(not value.flags.writeable for value in data.values()))
        np.testing.assert_array_equal(pilot.fills == -1, ~pilot.submitted)

        theta = np.array([0.15, 0.35, 0.65])
        kappa = np.array([0.10, 0.02, 0.002])
        missing_ll = observation_log_likelihood(
            np.array([0]), np.array([100.0]), np.array([0]), np.array([[-1, -1]]), theta
        )
        np.testing.assert_allclose(missing_ll, 0.0, atol=1e-15)

        _, lw, ll = filter_step(
            np.full((2, 3), 0.5),
            np.broadcast_to([-2000.0, -1000.0, 0.0], (2, 3)),
            np.array([0, 0]),
            np.array([-100.0, 100.0]),
            np.array([4, 4]),
            np.array([[1, 1], [0, 0]]),
            theta,
            kappa,
        )
        self.assertTrue(np.isfinite(lw).all() and np.isfinite(ll).all())
        np.testing.assert_allclose(logsumexp(lw, axis=1), 0.0, atol=1e-10)


class TestControlCacheIntegrity(unittest.TestCase):
    def test_roundtrip_and_tampered_metadata_or_arrays_raise(self):
        sol = solve_control(0.35, 0.02, horizon=4, qmax=2, belief_points=9, quadrature_points=15, mode="active")
        with tempfile.TemporaryDirectory(prefix="trade-learning-invariants-cache-") as tmp:
            scratch = Path(tmp)
            standalone = scratch / "standalone"
            save_control(standalone, sol)
            restored = load_control(standalone)
            np.testing.assert_array_equal(restored.values, sol.values)
            np.testing.assert_array_equal(restored.q_values, sol.q_values)
            np.testing.assert_array_equal(restored.beliefs, sol.beliefs)
            self.assertFalse(restored.q_values.flags.writeable)

            with self.assertRaises(CacheIntegrityError):
                save_control(standalone, sol)
            with self.assertRaises(CacheIntegrityError):
                load_control(standalone, mmap_mode="r+")

            valid_root = scratch / "valid"
            bank = TableBank(valid_root, 4, 2, 9, 15)
            table = bank.table(0.35, 0.02, "active")
            key = table.metadata["key"]
            artifact_dir = valid_root / key

            def resign(directory: Path):
                meta_path = directory / "complete.json"
                meta = json.loads(meta_path.read_text())
                for name, rec in meta["arrays"].items():
                    arr_path = directory / f"{name}.npy"
                    arr = np.load(arr_path, allow_pickle=False)
                    rec.update(
                        shape=list(arr.shape),
                        dtype=arr.dtype.str,
                        bytes=arr_path.stat().st_size,
                        sha256=hashlib.sha256(arr_path.read_bytes()).hexdigest(),
                    )
                meta["artifact_sha256"] = artifact_fingerprint(meta)
                meta_path.write_text(json.dumps(meta))

            def mutate_array(directory: Path, name: str, fn):
                arr_path = directory / f"{name}.npy"
                arr = np.load(arr_path, allow_pickle=False)
                out = fn(arr)
                np.save(arr_path, arr if out is None else out, allow_pickle=False)

            def mutate_meta(directory: Path, fn):
                meta_path = directory / "complete.json"
                meta = json.loads(meta_path.read_text())
                fn(meta)
                meta["artifact_sha256"] = artifact_fingerprint(meta)
                meta_path.write_text(json.dumps(meta))

            def set_item(arr, idx, val):
                arr[idx] = val

            cases = [
                (
                    "byte_corruption",
                    lambda d: mutate_array(d, "q_values", lambda a: set_item(a, (1, 2, 1, 4, 0), 0.12345)),
                    False,
                ),
                (
                    "resigned_nan",
                    lambda d: mutate_array(d, "q_values", lambda a: set_item(a, (1, 2, 1, 4, 0), np.nan)),
                    True,
                ),
                ("wrong_dtype", lambda d: mutate_array(d, "q_values", lambda a: a.astype(np.float32)), True),
                ("wrong_shape", lambda d: mutate_array(d, "q_values", lambda a: a[:-1]), True),
                ("nonuniform_beliefs", lambda d: mutate_array(d, "beliefs", lambda a: set_item(a, 4, 0.5001)), True),
                (
                    "illegal_finite_q",
                    lambda d: mutate_array(d, "q_values", lambda a: set_item(a, (1, 4, 1, 4, 9), 0.0)),
                    True,
                ),
                (
                    "bellman_mismatch",
                    lambda d: mutate_array(d, "values", lambda a: set_item(a, (2, 2, 1, 4), 1.0)),
                    True,
                ),
                ("stale_source", lambda d: mutate_meta(d, lambda m: set_item(m["source"], "sha256", "0" * 64)), False),
                ("stale_build", lambda d: mutate_meta(d, lambda m: set_item(m["build"], "sha256", "0" * 64)), False),
                (
                    "stale_contract",
                    lambda d: mutate_meta(
                        d, lambda m: set_item(m["numerical_contract"], "tie_absolute_tolerance", 1e-4)
                    ),
                    False,
                ),
                (
                    "settings_mismatch",
                    lambda d: mutate_meta(d, lambda m: set_item(m["specification"], "theta", 0.15)),
                    False,
                ),
                ("stale_format", lambda d: mutate_meta(d, lambda m: set_item(m, "format_version", 1)), False),
                ("missing_metadata", lambda d: (d / "complete.json").unlink(), False),
                ("missing_array", lambda d: (d / "values.npy").unlink(), False),
            ]
            for name, mutator, should_resign in cases:
                with self.subTest(case=name):
                    target = scratch / name / key
                    shutil.copytree(artifact_dir, target)
                    mutator(target)
                    if should_resign:
                        resign(target)
                    with self.assertRaises(CacheIntegrityError):
                        TableBank(target.parent, 4, 2, 9, 15).table(0.35, 0.02, "active")

            # Post-load mutation must be detected by verify_loaded_tables().
            warm = scratch / "warm" / key
            shutil.copytree(artifact_dir, warm)
            warm_bank = TableBank(warm.parent, 4, 2, 9, 15)
            warm_bank.table(0.35, 0.02, "active")
            mutate_array(warm, "q_values", lambda a: a.__setitem__((1, 2, 1, 4, 0), 0.12345))
            with self.assertRaises(CacheIntegrityError):
                warm_bank.verify_loaded_tables()


class TestProtocolAndConfigurationFailClosed(unittest.TestCase):
    def setUp(self):
        self.raw = load_configuration(REPO_ROOT / "configs/protocol.json")

    def test_valid_protocol_and_override_parity(self):
        validated = validate_configuration(self.raw)
        self.assertEqual(validated["master_seed"], 260924138)
        self.assertNotEqual(validated["master_seed"], RETIRED_MASTER_SEED)
        self.assertEqual(validated["belief_points"], 321)
        self.assertEqual(validated["quadrature_points"], 81)
        self.assertEqual(validated["belief_overrides"], {})

        full = resolve_protocol(self.raw, "full")
        smoke = resolve_protocol(self.raw, "smoke")
        self.assertEqual(len(full["environments"]), 9)
        self.assertEqual(full["belief_overrides"], {})
        self.assertEqual(smoke["environments"], [[0.35, 0.02]])
        self.assertEqual(smoke["master_seed"], 260924136)
        self.assertEqual(smoke["belief_overrides"], {})
        self.assertNotEqual(smoke["deployment_population"], full["deployment_population"])

        validate_inference_support(full, CANDIDATE_THETA, CANDIDATE_KAPPA, POLICIES)
        wrong_theta = CANDIDATE_THETA.copy()
        wrong_theta[0] = 0.27
        with self.assertRaises(ValueError):
            validate_inference_support(full, wrong_theta, CANDIDATE_KAPPA, POLICIES)
        with self.assertRaises(ValueError):
            validate_inference_support(full, CANDIDATE_THETA, CANDIDATE_KAPPA, ("abstain",))

    def test_uniform_reference_freezes_resolution_without_changing_the_benchmark(self):
        full = run.make_protocol("full")
        reference = run.make_protocol("full", uniform_reference=True)
        self.assertEqual(full, resolve_protocol(self.raw, "full"))
        self.assertEqual((full["belief_points"], full["quadrature_points"]), (321, 81))
        self.assertEqual(reference, dict(full, grid_preset="uniform-reference", belief_points=641,
                                        quadrature_points=161, belief_overrides={"0.65,0.002": 1281}))
        for label, value in [("grid_preset", "typo"), ("belief_points", 321),
                             ("quadrature_points", 81), ("belief_overrides", {})]:
            with self.subTest(field=label), self.assertRaises(ValueError):
                validate_protocol(dict(reference, **{label: value}))
        for field in ("belief_points", "quadrature_points"):
            with self.assertRaises(ValueError):
                run.make_protocol("full", uniform_reference=True, **{field: 15})

    def test_reference_and_default_smoke_share_cache_without_reusing_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            args = [sys.executable, "-m", "trade_learning.run", "--profile", "smoke", "--cache", "cache"]
            for extra in ([], ["--uniform-reference"]):
                subprocess.run([*args, *extra], cwd=directory, check=True, stdout=subprocess.DEVNULL)

            def manifest(path):
                record = json.loads((directory / path / "manifest.json").read_text())
                self.assertEqual(record["status"], "complete")
                self.assertEqual(record["rows"], 672)
                self.assertEqual(len(record["control_artifacts"]), 21)
                return record

            standard = manifest("outputs/smoke")
            reference = manifest("outputs/reproduction/uniform_reference/smoke")
            self.assertNotEqual(standard["protocol_sha256"], reference["protocol_sha256"])
            self.assertEqual(reference["protocol"], dict(standard["protocol"], grid_preset="uniform-reference"))
            keys = {item["key"] for item in standard["control_artifacts"]}
            for item in reference["control_artifacts"]:
                self.assertNotIn(item["key"], keys)
                self.assertEqual(item["specification"]["belief_grid"], "uniform")
                self.assertIsNone(item["specification"]["turnpike_tol"])
            for item in standard["control_artifacts"]:
                spec = item["specification"]
                if spec["mode"] == "active":
                    self.assertEqual(spec["belief_grid"], "chebyshev")
                    self.assertEqual(spec["turnpike_tol"], 1e-5)

    def test_fail_closed_on_retired_seed_and_malformed_configs(self):
        mutations = {
            "retired_seed": ("master_seed", RETIRED_MASTER_SEED),
            "boolean_seed": ("master_seed", True),
            "boolean_belief_points": ("belief_points", True),
            "zero_belief_points": ("belief_points", 0),
            "float_quadrature": ("quadrature_points", 1.5),
            "unknown_field": ("unexpected_extra_key", 123),
            "mutated_theta_grid": ("theta_grid", [0.27]),
            "reordered_policies": ("policies", list(reversed(self.raw["policies"]))),
            "duplicate_grid": ("theta_grid", [0.15, 0.35, 0.35]),
            "unsupported_override": ("belief_overrides", {"0.35,0.02": 1281}),
            "mutated_horizon": ("horizon", 301),
            "mutated_pilots": ("pilots", 1),
        }
        for label, (field, value) in mutations.items():
            with self.subTest(case=label):
                bad = deepcopy(self.raw)
                bad[field] = value
                with self.assertRaises(ValueError):
                    validate_configuration(bad)

        missing = deepcopy(self.raw)
        del missing["policies"]
        with self.assertRaises(ValueError):
            validate_configuration(missing)

        with self.assertRaises(ValueError):
            resolve_protocol(self.raw, "unknown_profile")

        with tempfile.TemporaryDirectory(prefix="trade-learning-bad-cfg-") as tmp:
            dup_path = Path(tmp) / "dup.json"
            dup_path.write_text(json.dumps(self.raw)[:-1] + ', "policies": ["abstain"]}')
            with self.assertRaises(ValueError):
                load_configuration(dup_path)

            nan_path = Path(tmp) / "nan.json"
            nan_path.write_text(json.dumps(self.raw).replace("260924138", "NaN"))
            with self.assertRaises(ValueError):
                load_configuration(nan_path)

    def test_execute_fails_closed_before_creating_output_dir(self):
        bad = resolve_protocol(self.raw, "full")
        bad["pilots"] = 1
        with self.assertRaises(ValueError):
            validate_protocol(bad)
        with tempfile.TemporaryDirectory(prefix="trade-learning-preflight-") as tmp:
            destination = Path(tmp) / "must_not_exist"
            with (
                patch.object(run, "TableBank", side_effect=AssertionError("table built before validation")),
                patch.object(run, "generate_exogenous", side_effect=AssertionError("simulation ran before validation")),
            ):
                with self.assertRaises(ValueError):
                    run.execute(bad, destination, Path(tmp) / "cache")
            self.assertFalse(destination.exists())


class TestStatisticsFailClosed(unittest.TestCase):
    def test_clustered_and_stratified_reject_malformed_evidence(self):
        valid = pd.DataFrame({"pilot": [0, 0, 1, 1], "episode": [0, 1, 0, 1], "v": [0.0, 2.0, 3.0, 5.0]})
        zero = valid.copy()
        zero["v"] = 2.0
        self.assertEqual(clustered_estimate(zero, "v")["se"], 0.0)

        bad_frames = [
            ("single_pilot", pd.DataFrame({"pilot": [0, 0, 0], "episode": [0, 1, 2], "v": [0.0, 10.0, 20.0]})),
            ("empty", valid.iloc[:0]),
            ("one_episode_per_pilot", valid.iloc[[0, 2]]),
            ("unbalanced_pilots", valid.iloc[:-1]),
            ("duplicate_key", pd.concat([valid, valid.iloc[[0]]], ignore_index=True)),
            ("missing_episode_col", valid.drop(columns="episode")),
        ]
        for label, frame in bad_frames:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    clustered_estimate(frame, "v")

        for label, bad_val in [
            ("nan", np.nan),
            ("pos_inf", np.inf),
            ("neg_inf", -np.inf),
            ("overflow", 1e308),
            ("text", "1.0"),
            ("complex", 1 + 1j),
            ("bool", True),
        ]:
            with self.subTest(case=f"outcome_{label}"):
                bad = valid.copy()
                bad["v"] = bad_val
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    with self.assertRaises(ValueError):
                        clustered_estimate(bad, "v")

        for bad_alpha in (0, 1, -0.1, np.nan, np.inf):
            with self.subTest(case=f"alpha_{bad_alpha}"):
                with self.assertRaises(ValueError):
                    clustered_estimate(valid, "v", bad_alpha)

        mixed = valid.copy()
        mixed["environment"] = ["a", "b", "a", "b"]
        with self.assertRaises(ValueError):
            clustered_estimate(mixed, "v")
        with self.assertRaises(ValueError):
            stratified_estimate(mixed, "v", protocol=run.make_protocol("full"))

    def test_validate_campaign_smoke_fixture_and_negative_probes(self):
        smoke_protocol = run.make_protocol("smoke", belief_points=9, quadrature_points=15)
        with tempfile.TemporaryDirectory(prefix="trade-learning-smoke-fixture-") as tmp:
            scratch = Path(tmp)
            data = run.execute(smoke_protocol, scratch / "out", scratch / "cache")

        validated = validate_campaign(data, smoke_protocol)
        self.assertEqual(validated["profile"], "smoke")

        corruptions = [
            ("missing_policy", data[data.policy != "noinfo"]),
            ("missing_variant", data[data.variant != "fixed_duration"]),
            ("missing_pilot", data[data.pilot != 1]),
            ("missing_episode", data.iloc[:-1]),
            ("duplicate_key", pd.concat([data, data.iloc[[0]]], ignore_index=True)),
        ]
        for label, bad in corruptions:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    validate_campaign(bad, smoke_protocol)

        for col, val in [("objective", np.nan), ("pnl", np.inf), ("inventory_penalty", -np.inf)]:
            with self.subTest(case=f"nonfinite_{col}"):
                bad = data.copy()
                bad.loc[0, col] = val
                with self.assertRaises(ValueError):
                    validate_campaign(bad, smoke_protocol)

        bad_pilot_mismatch = data.copy()
        bad_pilot_mismatch.loc[0, "pilot_data_hash"] = "0" * 64
        with self.assertRaises(ValueError):
            validate_campaign(bad_pilot_mismatch, smoke_protocol)

        bad_pilot_reused = data.copy()
        bad_pilot_reused["pilot_data_hash"] = "0" * 64
        with self.assertRaises(ValueError):
            validate_campaign(bad_pilot_reused, smoke_protocol)

        bad_posterior = data.copy()
        first_active = bad_posterior.index[bad_posterior.policy == "active"][0]
        bad_posterior.loc[first_active, "starting_posterior_hash"] = "0" * 64
        with self.assertRaises(ValueError):
            validate_campaign(bad_posterior, smoke_protocol)


class TestSeedDisjointnessAndPackagedConfig(unittest.TestCase):
    def test_disjoint_seed_roots_and_namespaces(self):
        core_cfg = json.loads((REPO_ROOT / "configs/protocol.json").read_text())
        mech_cfg = json.loads((REPO_ROOT / "configs/mechanism_study.json").read_text())
        smoke_proto = run.make_protocol("smoke")

        roots = {
            "core_full": core_cfg["master_seed"],
            "core_smoke": smoke_proto["master_seed"],
            "retired_core": RETIRED_MASTER_SEED,
            "mechanism_study": mech_cfg["seed"],
        }
        self.assertEqual(
            len(set(roots.values())),
            len(roots),
            f"Seed roots must be pairwise disjoint: {roots}",
        )

    def test_non_editable_packaged_config_fallback(self):
        with tempfile.TemporaryDirectory(prefix="trade-learning-no-repo-") as tmp:
            empty_root = Path(tmp)
            with (
                patch.object(run, "ROOT", empty_root),
                patch.object(Path, "cwd", return_value=empty_root),
            ):
                proto = run.make_protocol("smoke", belief_points=9, quadrature_points=15)
                self.assertEqual(proto["profile"], "smoke")
                self.assertEqual(len(run.source_hash()), 64)
                out_dir = empty_root / "out"
                cache_dir = empty_root / "cache"
                frame = run.execute(proto, out_dir, cache_dir)
                self.assertEqual(len(frame), 672)


if __name__ == "__main__":
    unittest.main()
