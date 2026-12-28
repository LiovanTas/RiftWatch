from datetime import datetime
import random
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from riftwatch.baselines import crawl
from riftwatch.web import riftscore as rs
from tools.attention_pilot import Attention, windows


def test_recent_apex_eligibility():
    seen = []
    def execute(sql, params):
        seen.append(sql)
        return [("newly_sampled",)]
    api = SimpleNamespace(league_entries=lambda *a, page: [
        {"puuid":"old"}, {"puuid":"newly_sampled"}] if page == 1 else [])
    db = SimpleNamespace(execute=execute)
    assert set(crawl.HIGH_ELO_TIERS) <= set(crawl.DEFAULT_TIERS)
    assert len(set(crawl.DEFAULT_TIERS)) == len(crawl.DEFAULT_TIERS)
    for tier in ["CHALLENGER","GRANDMASTER","GOLD"]:
        picks = crawl._fresh_players(db,api,"na1",tier,"I",2,random.Random(3))
        assert picks == [{"puuid":"old"}]
        assert ("24 hours" in seen[-1]) == (tier != "GOLD")


def test_attention_masks_future_and_others():
    frame = pd.DataFrame(dict(match_id=["a","a","a","b"],participant_id=[1,2,1,1],minute=[1,1,2,1]))
    idx = windows(frame)
    assert idx[2].tolist() == [-1,-1,-1,0,2]
    x = np.random.default_rng(7).normal(size=(5,4)).astype("f")
    net = Attention(4,3)
    a = net.forward(x,idx)
    x[2:] += 100
    np.testing.assert_allclose(net.forward(x,idx)[:2],a[:2])
    np.testing.assert_allclose(a.sum(axis=1),1,atol=1e-6)


def sample():
    metrics = dict(cs_min=(4,6,8,500),kp=(.3,.5,.7,500),deaths_10=(1,2,3,500),
                   dmg_min=(300,500,700,500),vision_min=(.5,1,1.5,500))
    table = {(tier,role):metrics for tier in ["GOLD","PLATINUM","ALL","champ:12"]
             for role in ("TOP","UTILITY")}
    row = dict(position="TOP",duration_s=1200,champion_id=12,team_kills=20,kills=4,assists=6,
               deaths=4,vision_score=20,damage=10000,cs=120,game_start=datetime.now(),win=True,name="Sample")
    return table, [dict(row,age_days=i) for i in range(20)]


def test_week_and_rank():
    table, rows = sample()
    report = rs.summarize(rows,table,"GOLD")
    assert report["week"] == report["last"] == report["score"] == 50
    assert report["next"] == dict(tier="Platinum",score=50)
    assert report["adjusted"] == 20
    assert not rs.summarize(rows[:2],table,"GOLD")
    assert not rs.summarize(rows,{},"GOLD")
    assert rs.summarize(rows,table,"ALL")["next"] is None
    del table["PLATINUM","TOP"]
    assert rs.summarize(rows,table,"GOLD")["next"] is None


def test_support_and_death_direction():
    table,rows = sample()
    r = rs.rate(dict(rows[0],position="UTILITY",deaths=2,team_kills=0),table,"GOLD")
    assert r["parts"]["deaths_10"] == 80
    assert "cs_min" not in r["parts"] and "kp" not in r["parts"]


def test_dashboard_snapshot_and_restore(tmp_path, monkeypatch):
    import json
    from tools import training_status as ops

    monkeypatch.setattr(ops, "OUT", tmp_path)
    monkeypatch.setattr(ops, "WORKER", tmp_path/"worker")
    monkeypatch.setattr(ops, "BACKUPS", tmp_path/"backups")
    models = tmp_path/"models"
    models.mkdir()
    for role in ops.ROLES:
        (models/f"{role}.joblib").write_bytes(b"model")
        (models/f"{role}.metrics.json").write_text(json.dumps(dict(test_games=100, last_minute=35,
            decision=dict(accuracy=.51,top2_accuracy=.7,baseline_by_minute_accuracy=.43))))
    log = tmp_path/"ranked-collection.log"
    log.write_text("49,000/200,000 ranked timelines\nRiotAuthError: hidden-test-value")
    html = ops.dashboard(models)
    assert "49,000" in html and "hidden-test-value" not in html and "rejected" in html
    version = ops.snapshot(models).name
    (models/"TOP.joblib").write_bytes(b"modified")
    ops.restore(models,version)
    assert (models/"TOP.joblib").read_bytes() == b"model"
    assert len(list(ops.BACKUPS.iterdir())) == 2
    with pytest.raises(ValueError):
        ops.restore(models, "../other")


def test_team_comparison_uses_games_apart():
    from riftwatch.web.views import played_with
    def execute(sql,params):
        assert "queue_id=420" in sql and "NOT remake" in sql
        return SimpleNamespace(fetchall=lambda: [(None, "Test", None, 10, 7, 20, 12), (None, "Few", None, 2, 2, 20, 12)])
    rows = played_with(SimpleNamespace(execute=execute),"p","na")
    assert rows[0]["diff"] == 20 and rows[1]["diff"] is None
