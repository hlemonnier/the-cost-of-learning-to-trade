"""Public constants and admissible actions for the specified synthetic market."""
from __future__ import annotations

import itertools
import numpy as np
from scipy.special import expit

K = np.array([[.75, .20, .05], [.10, .80, .10], [.05, .20, .75]], dtype=float)
ACTIONS = np.array(list(itertools.product((-1, 0, 1), repeat=2)) + [(-2, -2)] * 2,
                   dtype=np.int8)
K.setflags(write=False)
ACTIONS.setflags(write=False)
H = .025
DEPTH = .025
CP = .001
CT = .002
LAMBDA = .002
MU = .03
SIGMA = .30
REGIME_MODES = frozenset(("symmetric", "benign_toxic"))


def regime_rho(hidden_sign, theta, regime_mode="symmetric"):
    """Map latent regime sign H in {-1, +1} to adverse-selection correlation rho.

    - 'symmetric': H=-1 -> -theta (favorable mean-reversion), H=+1 -> +theta (toxic).
    - 'benign_toxic': H=-1 -> 0 (uninformed/benign flow), H=+1 -> +theta (toxic).
    """
    if regime_mode not in REGIME_MODES:
        raise ValueError(f"Unknown regime_mode {regime_mode!r}; expected one of {sorted(REGIME_MODES)}")
    sign = np.asarray(hidden_sign, dtype=float)
    if regime_mode == "symmetric":
        return sign * theta
    return np.where(sign > 0, 1.0, 0.0) * theta


def regime_mean_rho(belief, theta, regime_mode="symmetric"):
    """Expected correlation E[rho | P(H=+1)=belief] under the declared regime mode."""
    if regime_mode not in REGIME_MODES:
        raise ValueError(f"Unknown regime_mode {regime_mode!r}; expected one of {sorted(REGIME_MODES)}")
    b = np.asarray(belief, dtype=float)
    if regime_mode == "symmetric":
        return (2.0 * b - 1.0) * theta
    return b * theta


def admissible(q, qmax=5):
    """Mask all fill-subset-safe actions, broadcasting over integer inventory.

    At the upper boundary *any* submitted bid is inadmissible, including a
    paired quote whose ask would offset it if that ask also filled.
    """
    q = np.asarray(q)
    if isinstance(qmax, (bool, np.bool_)) or int(qmax) != qmax or qmax < 1:
        raise ValueError("qmax must be a positive integer")
    if not np.all(np.isfinite(q)) or np.any(q != np.floor(q)) or np.any(abs(q) > qmax):
        raise ValueError("inventory must be an integer within the configured bound")
    result = np.ones(q.shape + (11,), dtype=bool)
    result[..., :9] &= ~((q[..., None] >= qmax) & (ACTIONS[:9, 0] >= 0))
    result[..., :9] &= ~((q[..., None] <= -qmax) & (ACTIONS[:9, 1] >= 0))
    result[..., 9] = q < qmax
    result[..., 10] = q > -qmax
    return result


def fill_probability(x, side, depth):
    """Specified marginal fill probability, with ordinary NumPy broadcasting."""
    return expit(-.3 - .7 * np.asarray(depth) - .2 * np.asarray(side) * np.asarray(x))
