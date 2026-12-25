"""The eight checks of post_mortem/, and the paper's agreement with its result files."""

import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1] / "post_mortem"
sys.path.insert(0, str(ROOT))
import battery as b  # noqa: E402
import build  # noqa: E402


def test_the_protocol_and_the_checks_are_the_frozen_ones():
    for line in (ROOT / "FROZEN_SHA256.txt").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name


def test_the_paper_prints_the_numbers_of_its_result_files():
    assert (ROOT / "paper.md").read_text() == build.fill((ROOT / "paper.template.md").read_text())


def test_newey_west_without_lags_is_the_usual_t():
    x = np.array([1.0, 2.0, 0.5, 3.0, -1.0])
    t, _, _ = b.newey_west_t(x, lags=0)
    assert t == pytest.approx(x.mean() / (x.std() / math.sqrt(5)))


def test_newey_west_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    x = np.random.default_rng(1).standard_normal(500).cumsum() * 0.01 + 0.1
    t, _, lag = b.newey_west_t(x)
    fit = sm.OLS(x, np.ones(500)).fit(cov_type="HAC", cov_kwds={"maxlags": lag, "use_correction": False})
    assert t == pytest.approx(fit.tvalues[0])


def test_deflated_sharpe_falls_with_the_number_of_trials():
    x = np.random.default_rng(2).normal(0.1, 1, 1000)
    values = [b.deflated_sharpe(x, n) for n in (1, 10, 100)]
    assert values == sorted(values, reverse=True)


def test_deflated_sharpe_of_one_trial_on_noise_is_uniform():
    rng = np.random.default_rng(3)
    values = [b.deflated_sharpe(rng.standard_normal(250), 1) for _ in range(2000)]
    assert np.mean(np.array(values) > 0.95) == pytest.approx(0.05, abs=0.015)


def test_block_share_and_decay():
    assert b.best_block_share([1.0] * 100) == pytest.approx(0.1)
    assert b.best_block_share([1.0, 1.0, 8.0]) == pytest.approx(0.8)
    assert b.best_block_share([-1.0, 0.5]) == math.inf
    x = np.tile([1.0, 2.0], 50)
    assert b.decay_ratio(x) == pytest.approx(1.0)


def test_block_bootstrap_covers_the_mean():
    rng = np.random.default_rng(4)
    hits = 0
    for seed in range(300):
        low, high = b.block_bootstrap_mean_ci(rng.standard_normal(200), samples=500, seed=seed)
        hits += low <= 0 <= high
    assert hits / 300 == pytest.approx(0.95, abs=0.04)


def test_a_missing_input_needs_a_reason():
    with pytest.raises(ValueError, match="C1"):
        b.run_battery(np.arange(20.0), n_trials=1)


def test_battery_flags():
    x = np.random.default_rng(5).normal(1.0, 1.0, 200)
    out = b.run_battery(
        x,
        n_trials=5,
        net_double_cost=-1.0,
        rival=x + 0.01,
        next_data_net=-3.0,
        max_fill_over_volume=250.0,
    )
    assert [k for k, v in out.items() if v["flag"]] == ["C1", "C6", "C7", "C8"]
