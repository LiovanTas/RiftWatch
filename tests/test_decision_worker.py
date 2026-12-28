import numpy as np
import pandas as pd
import pytest

from riftwatch.ml.advisor import Advisor, Option
from riftwatch.ml.history import enrich
from riftwatch.ml.monitor import report
from riftwatch.ml.train import _matrix
from riftwatch.web.mapview import compare_actions
from tests.fixtures import build_game
from tools import decision_worker as worker


def test_history_excludes_future_and_other_players():
    rows = pd.DataFrame(dict(match_id=["a","a","b","a","a"], participant_id=[1,2,1,1,1],
                             minute=[3,2,2,2,4], f_prev1_farm=[0,0,0,1,0], f_cs=[10,50,12,5,19]))
    result = enrich(rows)
    assert result.f_history_cs_1.iloc[0] == 5
    assert result.f_history_cs_1.iloc[1:4].isna().all()
    assert 0 < result.f_history_rate_farm.iloc[0] < 1
    rows.loc[4, ["f_cs", "f_prev1_farm"]] = [200,1]
    pd.testing.assert_frame_equal(result.iloc[:4], enrich(rows).iloc[:4])
    with pytest.raises(ValueError):
        enrich(pd.concat([rows,rows]))


def test_signed_features_and_legacy_models():
    frame = pd.DataFrame(dict(f_gap=[-1], champion_id=[2]))
    assert np.isnan(_matrix(frame, ["f_gap"], [1])).all()
    signed = _matrix(frame, ["f_gap"], [1], signed=True)
    assert signed[0,0] == -1 and np.isnan(signed[0,1])


def test_monitor_weights_matches_and_requires_support():
    patches = report([1,1,2,3,4,5], ["a","a","a","b","b","c"], [1,1,3,5,5,6], min_games=2)
    assert patches[0]["mean_game_loss"] == 2
    assert patches[1]["status"] == "review"
    assert patches[2]["status"] == "insufficient"


def test_supported_pair():
    a, b = Option("base", .22,.3,.2,-100), Option("farm",.65,.5,.21,123)
    result = compare_actions([b,a], a)
    assert result[0]["gold"] == -100 and result[1]["objective"] == 50
    assert not compare_actions([b], b)
    a.share = .01
    assert not compare_actions([b,a], b)
    assert not compare_actions([b,a], a)


def test_trigger_counts_distinct_games():
    assert not worker.due([1]*5000, [])
    assert worker.due(range(1000), [])
    assert not worker.due(range(249,1249), range(1000))
    assert worker.due(range(250,1250), range(1000))


def test_train_and_reload_worker(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from riftwatch.db import repo, connection

    class Fake:
        def execute(self, sql, *args):
            assert "read_only" in sql

    games = {f"NA1_{9000+i}": build_game(f"NA1_{9000+i}", cs_bonus=i*.05) for i in range(40)}
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    monkeypatch.setattr(worker, "STATUS", tmp_path / "status.json")
    monkeypatch.setattr(worker, "STOP", tmp_path / "stop")
    monkeypatch.setattr(worker, "ROLES", ("JUNGLE",))
    monkeypatch.setattr(worker, "MIN_GAMES", 40)
    monkeypatch.setattr(connection, "connect", lambda url: nullcontext(Fake()))
    monkeypatch.setattr(worker, "recent", lambda c: [(mid, "16.1", i) for i,mid in enumerate(games)])
    monkeypatch.setattr(repo, "get_match", lambda c,mid: games[mid][0])
    monkeypatch.setattr(repo, "get_timeline", lambda c,mid: games[mid][1])
    worker.run("offline")
    import json
    version = json.loads((tmp_path / "latest.json").read_text())["version"]
    adviser = Advisor(tmp_path / version)
    model = adviser.model("JUNGLE")
    assert model.metrics["history"] and model.metrics["test_games"] == 8
    assert model.metrics["patch_monitor"][0]["games"] == 8
    assert model.metrics["last_minute"] == 22
    match, timeline = build_game("NA1_9999")
    puuid = next(p["puuid"] for p in match["info"]["participants"] if p["teamPosition"]=="JUNGLE")
    assert adviser.review(match, timeline, puuid).minutes == 21
    worker.run("offline")
    assert "Waiting" in (tmp_path / "status.json").read_text()
