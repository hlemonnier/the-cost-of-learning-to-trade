"""CSCV on cases with a known answer: noise gives about one half, a dominant configuration gives zero."""

import numpy as np
import pytest

from cscv import probability_of_overfitting


def test_noise_is_a_coin_toss() -> None:
    rng = np.random.default_rng(0)
    pbo = [probability_of_overfitting(rng.normal(size=(365, 36)), blocks=12)["pbo"] for _ in range(60)]
    assert np.mean(pbo) == pytest.approx(0.5, abs=0.06)


def test_noise_with_equal_totals_overfits_almost_surely() -> None:
    # If every configuration earns the same in total, the best half is followed by the worst half
    noise = np.random.default_rng(1).normal(size=(384, 36))
    assert probability_of_overfitting(noise - noise.mean(axis=0), blocks=16)["pbo"] > 0.95


def test_a_dominant_configuration_is_always_chosen_and_stays_first() -> None:
    returns = np.random.default_rng(2).normal(size=(384, 36))
    returns[:, 7] += 1.0
    result = probability_of_overfitting(returns, blocks=16)
    assert result["pbo"] == 0.0
    assert result["median_test_rank_of_selected"] == pytest.approx(36 / 37)


def test_split_statistics_match_a_direct_computation() -> None:
    returns = np.random.default_rng(3).normal(size=(40, 3))
    # Two blocks give two splits: train on one half, test on the other
    first, second = returns[:20], returns[20:]
    below = []
    for train, test in ((first, second), (second, first)):
        best = (train.mean(axis=0) / train.std(axis=0)).argmax()
        test_sharpe = test.mean(axis=0) / test.std(axis=0)
        below.append((test_sharpe <= test_sharpe[best]).sum() / 4 <= 0.5)
    assert probability_of_overfitting(returns, blocks=2)["pbo"] == np.mean(below)


def test_rejects_an_odd_number_of_blocks() -> None:
    with pytest.raises(ValueError, match="even"):
        probability_of_overfitting(np.zeros((100, 3)), blocks=5)
