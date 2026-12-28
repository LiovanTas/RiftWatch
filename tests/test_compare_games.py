import numpy as np
from tests.test_riftscore import sample
from riftwatch.web.riftscore import comparison, summarize
from tools.attention_pilot import limited_power


def test_role_metrics():
    table, rows = sample()
    r = dict(rows[0], cs=200, duration_s=1200, deaths=3, kills=3, assists=4, team_kills=10)
    stats = comparison(r)
    assert stats["CS / min"] == 10 and stats["Deaths / 10 min"] == 1.5
    assert stats["Kill participation"] == 70
    support = comparison(dict(r, team_kills=0, position="UTILITY"))
    assert support["CS / min"] is None and support["Kill participation"] is None
    assert summarize([dict(r, match_id=str(i)) for i in range(4)], table, "GOLD")["points"][-1]["match"] == "0"


def test_power_selection_keeps_validation_accuracy():
    prob = np.array([[.95,.05],[.8,.2],[.52,.48],[.6,.4]])
    freq = np.array([.92,.08])
    y = np.array([0,0,1,0])
    p = limited_power(prob, y, freq, budget=0)
    assert np.array_equal((prob / freq**p).argmax(axis=1), y)
    assert limited_power(prob, np.zeros(4), freq, budget=0) == 0


def test_same_game_comparison():
    from types import SimpleNamespace
    import pandas as pd
    from riftwatch.ml.monitor import paired_decisions

    n = 55
    prev = SimpleNamespace(role="TOP", champions=[1], features=["f_cs"],
                           metrics={"holdout_from": "2026-01-02", "history": True},
                           decision_model=SimpleNamespace(classes_=["a","b"],
                               predict_proba=lambda x: np.tile([.5,.5], (len(x),1))))
    held = pd.DataFrame(dict(match_id=range(n), champion_id=1, f_cs=5, decision="a"))
    new = pd.DataFrame(dict(b=[.1]*n,a=[.9]*n))
    report = paired_decisions(prev, "TOP", held, "2026-02-01", new)
    assert report["status"] == "Lower loss" and report["games"] == n
    assert np.isclose(report["reduction"], np.log(.9/.5))
    assert paired_decisions(prev, "TOP", held, "2025-12-01", new)["status"].startswith("Overlapping")
    assert paired_decisions(prev, "TOP", held, "2026-02-01", new.rename(columns={"b":"c"}))["status"] == "Different actions"
    more = pd.concat([held, held.iloc[:10]])
    probs = pd.concat([new, new.iloc[:10]])
    assert paired_decisions(prev, "TOP", more, "2026-02-01", probs)["games"] == n


def test_training_report(tmp_path, monkeypatch):
    import json
    from tools import training_status as ui

    monkeypatch.setattr(ui, "WORKER", tmp_path)
    monkeypatch.setattr(ui, "OUT", tmp_path)
    monkeypatch.setattr(ui, "installed", lambda path: [])
    version = "20261223-030405"
    (tmp_path / version).mkdir()
    (tmp_path / "latest.json").write_text(json.dumps({"version":version}))
    action = dict(examples=80,predictions=40,precision=.7,recall=.35)
    report = dict(TOP=dict(actions={"<example>":action}, macro_f1=.25,
        comparison=dict(status="Lower loss", interval=[.01,.03], reduction=.02)))
    (tmp_path / version / "report.json").write_text(json.dumps(report))
    page = ui.dashboard(tmp_path)
    assert "&lt;example&gt;" in page and "Lower loss" in page and "35.0%" in page
