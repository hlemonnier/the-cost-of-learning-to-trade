"""Exact value of execution feedback and of cheap exploration rules on 18 cells.

``solve_control`` returns the planning value of ``noinfo``. The deployed policy
does better than that, because it keeps filtering its fills. This script values
each deployed policy exactly: its action table is run through the active Bellman
operator, so its beliefs move with every fill. No simulation is involved.

    python verification/exploration_map.py --out outputs/reproduction/exploration_map.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from trade_learning.control import _bellman_step, _build_operator, solve_control
from trade_learning.numerics import stable_argmax

THETAS = (0.15, 0.35, 0.65)
KAPPAS = (0.002, 0.02, 0.10)
FLOW_MODES = ("symmetric", "benign_toxic")
UCB_COEF = 0.5


def _interpolate(table: np.ndarray, grid: np.ndarray, beliefs: np.ndarray) -> np.ndarray:
    """Interpolate action values in belief. Inadmissible actions stay at -inf."""
    upper = np.clip(np.searchsorted(grid, beliefs, side="right"), 1, len(grid) - 1)
    lower = upper - 1
    weight = ((beliefs - grid[lower]) / (grid[upper] - grid[lower]))[None, None, :, None]
    low, high = table[:, :, lower], table[:, :, upper]
    blocked = np.isneginf(low)
    low, high = np.where(blocked, 0.0, low), np.where(blocked, 0.0, high)
    return np.where(blocked, -np.inf, low + (high - low) * weight)


def evaluate_cell(cell: tuple[float, float, str, int, int, int, int]) -> dict[str, object]:
    """Value ``active``, ``noinfo``, ``belief_ucb`` and ``voi1`` from ``b = 1/2``."""
    theta, kappa, flow, horizon, qmax, belief_points, quadrature_points = cell
    args = (theta, kappa, horizon, qmax, belief_points, quadrature_points)
    active = solve_control(*args, "active", regime_mode=flow)
    noinfo = solve_control(*args, "noinfo", regime_mode=flow)
    grid = active.beliefs
    transition, rewards, _ = _build_operator(
        theta, kappa, qmax, grid, quadrature_points, "active", regime_mode=flow
    )
    cautious = np.clip(grid - UCB_COEF * np.sqrt(grid * (1.0 - grid)), 0.0, 1.0)

    def ucb_scores(remaining: int) -> np.ndarray:
        table = noinfo.q_at(remaining)
        return table if remaining == 1 else _interpolate(table, grid, cautious)

    policies = {
        "noinfo": noinfo.q_at,
        "belief_ucb": ucb_scores,
        "voi1": lambda n: _bellman_step(transition, rewards, noinfo.value_at(n - 1)),
    }
    values = {"active": active.initial_value()}
    for name, scores in policies.items():
        value = active.values[0].copy()
        for remaining in range(1, horizon + 1):
            action = stable_argmax(scores(remaining))
            q_values = _bellman_step(transition, rewards, value)
            value = np.take_along_axis(q_values, action[..., None], -1)[..., 0]
        values[name] = float(np.interp(0.5, grid, value[qmax, 1]))
    base = values["noinfo"]
    return {
        "flow": flow,
        "theta": theta,
        "kappa": kappa,
        "values": values,
        "gain_vs_noinfo": {k: values[k] - base for k in ("active", "belief_ucb", "voi1")},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("outputs/reproduction/exploration_map.json"))
    parser.add_argument("--horizon", type=int, default=300)
    parser.add_argument("--qmax", type=int, default=5)
    parser.add_argument("--belief-points", type=int, default=321)
    parser.add_argument("--quadrature-points", type=int, default=81)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    grid = (args.horizon, args.qmax, args.belief_points, args.quadrature_points)
    cells = [(theta, kappa, flow, *grid) for flow in FLOW_MODES for theta in THETAS for kappa in KAPPAS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(evaluate_cell, cells))
    payload = {
        "protocol": {
            "horizon": args.horizon,
            "qmax": args.qmax,
            "belief_grid": "chebyshev_lobatto",
            "belief_points": args.belief_points,
            "quadrature_points": args.quadrature_points,
            "ucb_coef": UCB_COEF,
            "parameters": "known to every policy",
        },
        "cells": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    for row in rows:
        gains = "  ".join(f"{k} {v:+.4f}" for k, v in row["gain_vs_noinfo"].items())
        print(f"{row['flow']:12s} theta={row['theta']:<4} kappa={row['kappa']:<5} {gains}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
