from types import SimpleNamespace

import pandas as pd

from tests.fixtures import build_game
from tests.test_match_honours import teams
from tests.test_riftscore import rs, sample
from riftwatch.web.honours import honours
from tools.attention_pilot import game_split
from tools.decision_worker import quality_issue


def test_role_impact_is_bounded_and_optional():
    table, rows = sample()
    assert rs.rate(rows[0], table, "GOLD")["impact"] is None
    for gap, expected in [(-500, 40), (0, 50), (500, 60)]:
        rated = rs.rate(dict(rows[0], swing_gap=gap), table, "GOLD")
        assert rated["score"] == expected and rated["base"] == 50


def test_profile_champion_lookup(monkeypatch):
    table, rows = sample()
    fields = "champion_id position duration_s team_kills kills assists deaths vision_score damage cs game_start win age_days".split()
    data = [(str(i), 1, *(row[k] for k in fields)) for i, row in enumerate(rows)]
    conn = SimpleNamespace(execute=lambda *args: data)
    monkeypatch.setattr(rs.insights, "baselines", lambda c: table)
    gd = SimpleNamespace(champion=lambda cid: {12: SimpleNamespace(name="Test")}[cid])
    assert rs.build(conn, gd, "test", "GOLD")["points"][0]["name"] == "Test"


def test_replay_validation():
    match, timeline = build_game("NA1_9040")
    assert quality_issue("NA1_9040", match, timeline) is None
    assert quality_issue("NA1_1", match, timeline) == "Mismatched match ID"
    timeline["info"]["frames"].pop(3)
    assert "gap" in quality_issue("NA1_9040", match, timeline)
    match["info"]["participants"][0]["teamPosition"] = ""
    assert quality_issue("NA1_9040", match, timeline) == "Incomplete roles"


def test_temporal_split():
    df = pd.DataFrame({"match_id": list(range(100))*2, "game_start": list(range(100))*2})
    a, b, c = [df.iloc[i].game_start for i in game_split(df)]
    assert a.max() < b.min() and b.max() < c.min()


def test_additional_tags():
    players = teams()
    players[0].update(damage_taken=20000, kills=4)
    players[1].update(wards_killed=9)
    players[2].update(gold=5000, damage=14000)
    players[5].update(kills=8, assists=8)
    result = honours(players, {i: 6 for i in range(1, 11)})
    for pid, tag in [(1, "Raid boss"), (2, "Vision denial"), (3, "Gold efficient"), (6, "Last stand")]:
        assert tag in [t["label"] for t in result[pid][1] if t["why"]]
