import pickle

import numpy as np
import pytest

from riftwatch.web.honours import honours
from riftwatch.winprob import model as wp
from riftwatch.winprob.calibration import SharedSpline, SmoothSpline, SplineCalibration


def teams():
    return [dict(participant_id=i, win=i <= 5, team_id=100 if i <= 5 else 200,
                 duration_s=1800, gold=14000, kills=2, assists=3, deaths=3, damage=10000, cs=120,
                 vision_score=20, team_kills=20) for i in range(1, 11)]


def test_honours_for_both_teams_are_explainable_and_stable():
    rows = teams()
    rows[0].update(vision_score=80, assists=15, kills=1)
    rows[1].update(damage=30000, kills=11)
    rows[5].update(cs=280, assists=6, deaths=0)
    rows[7].update(assists=14)
    scores = {i: 7.0 for i in range(1, 11)}
    awarded = honours(rows, scores)
    assert awarded == honours(rows[::-1], scores)
    assert [badge for badge, tags in awarded.values() if badge] == ["MVP", "ACE"]
    assert [t["label"] for t in awarded[1][1]] == ["Vision leader", "Playmaker"]
    assert "80" in awarded[1][1][0]["why"]
    assert [t["label"] for t in awarded[2][1]] == ["Damage carry", "Finisher"]
    assert [t["label"] for t in awarded[6][1]] == ["Untouchable", "Farm leader"]
    assert awarded[8][1][1]["label"] == "Always there"
    assert all((badge or tags) and len(tags) <= 2 for badge, tags in awarded.values())


def test_no_awards_on_remakes_incomplete_games_or_empty_stats():
    rows = teams()
    scores = {i: 5.0 for i in range(1, 11)}
    assert all(v == (None, []) for v in honours(rows[:-1], scores).values())
    for p in rows:
        p.update(team_kills=0, damage=0, kills=0, deaths=0, assists=0, vision_score=0, cs=0)
    assert all(not tags or tags[0]["label"].startswith("Team #") for _, tags in honours(rows, scores).values())
    rows[0]["remake"] = True
    assert all(v == (None, []) for v in honours(rows, scores).values())


@pytest.mark.parametrize("curve", [SplineCalibration, SmoothSpline, SharedSpline])
def test_spline_order_time_bounds_and_serialization(curve):
    rng = np.random.default_rng(8)
    raw = rng.random(4000)
    y = rng.binomial(1, raw)
    cal = curve().fit(raw, y, rng.uniform(0, 50, len(y)))
    grid = np.linspace(0, 1, 201)
    for minute in [0, 2, 4.5, 10, 15, 30, 45, 80]:
        p = cal.predict(grid, minute)
        assert (np.diff(p) > 0).all() and p.min() > 0 and p.max() < 1
    np.testing.assert_allclose(cal.predict(grid, 45), pickle.loads(pickle.dumps(cal)).predict(grid, 80))
    np.testing.assert_allclose(cal.predict(grid, 20 - 1e-7), cal.predict(grid, 20 + 1e-7), atol=1e-6)


def test_curve_selection_uses_out_of_fold_scores_and_honours_override():
    rng = np.random.default_rng(4)
    games = np.repeat(np.arange(1200), 2)
    raw = rng.uniform(.01, .99, len(games))
    y = rng.binomial(1, raw)
    minute = rng.uniform(0, 36, len(raw))
    model, held, losses = wp._choose_calibration(raw, y, games, minute)
    assert set(losses) == {"PhasePlatt", "SplineCalibration", "SmoothSpline"}
    assert losses[type(model).__name__] == min(losses.values())
    assert held[1].sum() == len(raw)
    for forced, n in [(wp.PhasePlatt, 2400), (None, 600)]:
        fitted, _, scores = wp._choose_calibration(raw[:n], y[:n], games[:n], minute[:n], forced)
        assert isinstance(fitted, wp.PhasePlatt) and len(scores) == 1


def test_calibration_fallback_on_optimizer_failure(monkeypatch):
    raw = np.tile([0.3, 0.7], 1000)
    y = np.tile([0, 1], 1000)
    games = np.repeat(np.arange(1000), 2)

    def fail(*args):
        raise RuntimeError("failed fit")

    monkeypatch.setattr(SplineCalibration, "fit", fail)
    curve, _, scores = wp._choose_calibration(raw, y, games, np.ones_like(raw))
    assert isinstance(curve, wp.PhasePlatt)
    assert list(scores) == ["PhasePlatt"]
