from types import SimpleNamespace
from tests.test_draft import draft, Draft, evidence
from tests.test_riftscore import sample, rs
from riftwatch.web.performance import lane_report


def test_count_role_games_and_suppress_tiny_counters():
    pool = {1:dict(games=100,role_games=1,role_wins=0), 2:dict(games=8,role_games=8,role_wins=4)}
    ev=evidence(lane_opponent=8,lane={1:(29,0),2:(100,10)},player=dict(champs=pool))
    result=draft.score(Draft(role="MIDDLE"),ev)
    assert [p["champion_id"] for p in result["yours"]]==[2]
    assert [p["champion_id"] for p in result["avoid"]]==[2]
    row=next(p for p in result["picks"] if p["champion_id"]==1)
    assert not any(x["key"]=="lane" for x in row["reasons"])


def test_matchup_symmetry_thresholds():
    rows=[("a",1,2,100,220.,-90.,150,160)]*5
    result=lane_report(rows,str)
    assert result["mean"]==-210 and result["ahead"]==0
    assert lane_report([("b",2,1,-100,-90.,220.,160,150)]*5,str)["mean"]==210
    assert lane_report(rows[:4],str)["mean"] is None
    assert lane_report([("c",1,2,300,1,0,149,500)],str) is None


def test_champion_drills_are_role_specific():
    table,rows=sample()
    for i,r in enumerate(rows):
        r.update(match_id=str(i),cs=0 if i==0 else 50)
    p=rs.summarize(rows,table,"GOLD",section="performance")
    assert p["pool"][0]["focus"]=="Farm" and p["pool"][0]["review"]=="0"
    for r in rows[7:]:
        r["position"]="UTILITY"
    assert not rs.summarize(rows,table,"GOLD",section="performance",selected="TOP")["pool"]


def draft_fixture():
    from unittest.mock import patch
    gd=SimpleNamespace(champion=lambda c:SimpleNamespace(id=c,name="Champ "+str(c),slug=str(c)),
                       champion_icon=lambda c:"/static/icon-32.png")
    ev=evidence(lane_opponent=8,lane={1:(100,60),2:(10,6)})
    with patch.object(draft,"gather",return_value=ev):
        return draft.suggest(None,gd,Draft(role="MIDDLE"),{})


def test_public_payload_includes_coverage():
    picks={p["id"]:p for p in draft_fixture()["picks"]}
    assert picks[2]["limited_lane"] and not picks[1]["limited_lane"]
    assert picks[1]["lane_games"]==100


def test_lane_validation_holds_out_both_sides():
    from tools.lane_validation import paired, evaluate
    a = dict(minute=15, match_id="A", team_id=100, champion_id=1, f_total_gold=5000)
    b = dict(a, team_id=200, champion_id=2, f_total_gold=4500)
    assert not list(paired([a, a, b]))
    assert not list(paired([a, dict(b, f_total_gold=float("nan"))]))
    games = list(paired([b, a]))
    assert games[0][1:] == (1, 2, 500)
    assert evaluate(games, minimum=1) == (0, ())
    assert evaluate([(i, 1, 2, 500) for i in range(5)], minimum=4) == (5, (500, 425.9))


def test_patch_draft_check_uses_only_prior_encounters():
    from riftwatch.web.draft_check import compare
    rows=[("TOP",1,2,False,40,32),("TOP",1,3,False,40,8),
          ("TOP",1,2,True,10,9),("TOP",1,4,True,20,10),("TOP",4,1,True,50,15)]
    r=compare(rows)["TOP"]
    assert (r["games"],r["eligible"],r["supported"]) == (80,30,10)
    assert r["adjusted"]<r["base"]==.25
    assert compare(rows[::-1])["TOP"]==r
    assert compare(rows[2:])["TOP"]["base"] is None


def test_head_to_head_context_cannot_change_order_or_win_estimate():
    def rank(wins):
        ev=evidence(lane_opponent=8,lane={1:(200,wins),2:(200,200-wins)})
        rows=draft.score(Draft(role="MIDDLE"),ev)["picks"]
        assert all(x["key"]!="lane" for p in rows for x in p["reasons"])
        return [(p["champion_id"],p["win"],p["total"]) for p in rows]
    assert rank(0)==rank(200)
    data=draft_fixture()
    assert not data["avoid"]
    assert all(x["key"]!="lane" for p in data["picks"] for x in p["parts"])
    assert next(p for p in data["picks"] if p["id"]==1)["lane_wins"]==60
