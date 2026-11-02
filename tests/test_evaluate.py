"""Scoring functions behind the holdout validation table, checked on hand-computed cases."""

import numpy as np
import pytest

from fourthdown import evaluate as E


def test_brier_and_log_loss_by_hand():
    assert E.brier([0.2, 0.9], [0, 1]) == pytest.approx((0.04 + 0.01) / 2)
    assert E.log_loss([0.5, 0.5], [0, 1]) == pytest.approx(np.log(2))
    assert np.isfinite(E.log_loss([0.0, 1.0], [1, 0]))   # clipped, never infinite


def test_ece_zero_when_each_bin_is_calibrated():
    p = [0.25] * 4 + [0.75] * 4
    y = [1, 0, 0, 0] + [1, 1, 1, 0]
    assert E.ece(p, y) == pytest.approx(0.0)
    assert E.ece([0.25] * 4, [1] * 4) == pytest.approx(0.75)


def test_calibration_table_bins_cover_every_prediction():
    rng = np.random.default_rng(0)
    p = rng.random(1000)
    y = (rng.random(1000) < p).astype(float)
    t = E.calibration_table(p, y)
    assert t["n"].sum() == 1000
    assert (t["lo"] <= t["observed"]).all() and (t["observed"] <= t["hi"]).all()


def test_calibration_slope_detects_overconfidence():
    rng = np.random.default_rng(3)
    z = rng.normal(size=40000)
    y = (rng.random(40000) < 1 / (1 + np.exp(-z))).astype(float)
    a, b = E.calibration_slope_intercept(1 / (1 + np.exp(-z)), y)
    assert abs(a) < 0.05 and abs(b - 1) < 0.05
    _, b_over = E.calibration_slope_intercept(1 / (1 + np.exp(-2 * z)), y)   # twice too sure
    assert abs(b_over - 0.5) < 0.05


def test_clustered_interval_resamples_games_not_plays():
    rng = np.random.default_rng(4)
    p_game = rng.random(60)
    y_game = (rng.random(60) < p_game).astype(float)
    # ten identical plays per game: a play-level bootstrap would treat them as independent
    p, y = np.repeat(p_game, 10), np.repeat(y_game, 10)
    games = np.repeat(np.arange(60), 10)
    lo_g, hi_g = E.clustered_interval(games, E.brier, [p, y], n_boot=500)
    lo_p, hi_p = E.clustered_interval(np.arange(600), E.brier, [p, y], n_boot=500)
    assert lo_g <= E.brier(p, y) <= hi_g
    assert hi_g - lo_g > 2 * (hi_p - lo_p)


def test_clustered_interval_single_game_collapses_to_point():
    p, y = np.array([0.2, 0.7, 0.9]), np.array([0, 1, 1])
    lo, hi = E.clustered_interval(np.zeros(3), E.brier, [p, y], n_boot=50)
    assert lo == pytest.approx(E.brier(p, y)) and hi == pytest.approx(E.brier(p, y))


def test_summarise_skill_against_itself_is_zero():
    rng = np.random.default_rng(5)
    p = rng.random(400)
    y = (rng.random(400) < p).astype(float)
    out = E.summarise(p, y, np.arange(400) // 4, baseline=p, n_boot=50)
    assert out["n"] == 400 and out["brier_baseline"] == pytest.approx(out["brier"])
    assert out["brier_skill"] == pytest.approx(0.0)
    assert out["brier_skill_ci"] == pytest.approx([0.0, 0.0])
