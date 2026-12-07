"""Compact generalized Bayes-adaptive joint-belief market-making solver.

Extends the hidden-regime market-making problem to genuine two-model parameter
uncertainty over arbitrary pairs ``(theta_0, kappa_0)`` vs ``(theta_1, kappa_1)``
under either symmetric (``rho in {-theta, +theta}``) or asymmetric benign-vs-toxic
(``rho in {0, +theta}``) execution selection.
"""
from __future__ import annotations

from .solver import (
    BELIEF_GEOMETRIES,
    REGIME_MODES,
    UPDATE_MODES,
    BayesAdaptiveResult,
    BeliefOperator,
    CompactPolicyTable,
    JointSolverSpec,
    coordinates_to_joint,
    expected_rewards,
    filter_step_general,
    grid_axes,
    grid_coordinates,
    joint_to_coordinates,
    observation_log_likelihood_general,
    solve_bayes_adaptive,
    solve_known_model,
    update_joint,
)

__all__ = [
    "BELIEF_GEOMETRIES",
    "REGIME_MODES",
    "UPDATE_MODES",
    "BayesAdaptiveResult",
    "BeliefOperator",
    "CompactPolicyTable",
    "JointSolverSpec",
    "coordinates_to_joint",
    "expected_rewards",
    "filter_step_general",
    "grid_axes",
    "grid_coordinates",
    "joint_to_coordinates",
    "observation_log_likelihood_general",
    "solve_bayes_adaptive",
    "solve_known_model",
    "update_joint",
]
