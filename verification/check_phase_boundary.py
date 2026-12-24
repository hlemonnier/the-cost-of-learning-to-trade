"""Simulate the headline Bayes-adaptive gains that the phase boundary gets from DP.

The phase-boundary table reports planning-grid values. This check plays the
compact policies in the environment on a coarse-grid regime and compares the
Rao-Blackwellized gain over ``weighted_q`` with the DP value.

    python verification/check_phase_boundary.py --out outputs/reproduction/phase_boundary_monte_carlo.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from trade_learning.bayes_adaptive import JointSolverSpec, solve_bayes_adaptive
from trade_learning.bayes_adaptive.phase_boundary import (
    default_phase_boundary_cases,
    evaluate_policies_rb,
)

REGIMES = ("kappa_theta75_k10_T30", "kappa_theta75_k25_T60", "bt_uncertain_theta_T30")


def check(job: tuple[str, int, int]) -> dict[str, object]:
    name, replicates, episodes = job
    case = next(c for c in default_phase_boundary_cases() if c.name == name)
    spec = JointSolverSpec(
        thetas=case.thetas,
        kappas=case.kappas,
        horizon=case.horizon,
        qmax=2,
        weight_points=13,
        belief_points=25,
        quadrature_points=19,
        known_belief_points=161,
        known_quadrature_points=61,
        regime_mode=case.regime_mode,
    )
    solution = solve_bayes_adaptive(spec)
    simulated = evaluate_policies_rb(
        solution, replicates_per_model=replicates, episodes_per_replicate=episodes
    )
    gain = simulated["contrasts"]["bayes_minus_weighted_q"]["rb"]
    return {
        "name": name,
        "paired_trajectories": simulated["paired_trajectories"],
        "dp_gain": solution.cold_start_summary()["BA_minus_WQ"],
        "simulated_gain": gain["mean"],
        "simulated_ci95": [gain["low"], gain["high"]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=Path("outputs/reproduction/phase_boundary_monte_carlo.json")
    )
    parser.add_argument("--replicates", type=int, default=20)
    parser.add_argument("--episodes", type=int, default=1_000)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(check, [(name, args.replicates, args.episodes) for name in REGIMES]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    for row in rows:
        low, high = row["simulated_ci95"]
        print(
            f"{row['name']:24s} DP {row['dp_gain']:+.5f}  "
            f"simulated {row['simulated_gain']:+.5f} [{low:+.5f}, {high:+.5f}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
