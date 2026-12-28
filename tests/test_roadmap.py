from types import SimpleNamespace
from tests.fixtures import build_game
from tests.test_riftscore import sample, rs
from tests.test_match_honours import teams
from riftwatch.web import mapview
from riftwatch.web.honours import honours


def test_week_and_pool_require_support():
    table, rows = sample()
    rows = [dict(rows[0], age_days=i) for i in range(14)]
    report = rs.summarize(rows, table, "GOLD")["review"]
    assert report["skills"] and report["pool"][0]["games"] == 14
    assert all(s["delta"] == 0 for s in report["skills"])
    assert not rs.summarize(rows[:7], table, "GOLD")["review"]["pool"]
    assert not rs.summarize(rows[:11], table, "GOLD")["review"]["skills"]


def test_review_omits_adjacent_and_missing():
    minutes = [dict(minute=i, state=dict(chance=None), advice=dict(kind="moment", best="Ward",
               best_share=90-i, did_share=10)) for i in range(10)]
    assert [s["minute"] for s in mapview.review_stops(minutes)] == [0,2,4]
    assert mapview.review_stops([]) == []


def replay_fixture():
    mid = "NA1_55555"
    match,timeline = build_game(mid)
    p = match["info"]["participants"][6]
    timeline["info"]["frames"][2]["events"].append(dict(type="ITEM_PURCHASED", timestamp=90000,
                                                participantId=p["participantId"],itemId=1001))
    conn = SimpleNamespace(execute=lambda *a: SimpleNamespace(fetchone=lambda: (match,timeline,[[0,50],[60,75]])))
    gd = SimpleNamespace(champion=lambda c: SimpleNamespace(name="Test"),champion_icon=lambda c:"/static/icon-32.png",
                         version="test",item=lambda i: SimpleNamespace(name="Boots"))
    mapview.clear_cache()
    return mapview.map_state(conn, gd, None, mid, p["puuid"])


def test_red_team_replay():
    game = replay_fixture()
    assert game["minutes"][1]["state"]["chance"] == 25
    assert game["stops"][0]["minute"] == 0
    assert game["items"][0]["minute"] == 1 and "Boots" in game["items"][0]["label"]
    assert len(game["junglers"]) == 2


def test_tags_give_evidence():
    rows = teams()
    rows[1].update(damage=34000,deaths=8)
    rows[2].update(gold=6000,kills=6,assists=8)
    tags = honours(rows,{i:6 for i in range(1,11)})
    for pid,label in [(2,"Glass cannon"),(3,"Team backbone")]:
        assert label in [t["label"] for t in tags[pid][1] if t["why"]]


def test_draft_plan_uses_known_classes():
    from tests.test_draft import evidence, draft, Draft
    d = Draft(role="TOP", allies=[(4,None),(3,None)], enemies=[(5,None)])
    tips = draft.needs(d,evidence())
    assert any("front to back" in t["text"] for t in tips)
    assert any("assassin" in t["text"] for t in tips)


def test_policy_support_and_grouping():
    import numpy as np
    import pandas as pd
    from tools.policy_pilot import evaluate, split
    n = 100
    df = pd.DataFrame(dict(match_id=list(range(n))*2, game_start=list(range(n))*2))
    a,b,method = split(df)
    assert method=="time" and a.game_start.max()<b.game_start.min()
    assert set(a.match_id).isdisjoint(b.match_id)
    p = np.tile([.95,.05], (n,1))
    reward = np.tile([10,500], (n,1))
    result = evaluate(p,reward,np.zeros(n,dtype=int),np.full(n,10),np.arange(n))
    assert result["estimated_gold_change"]==0
    assert evaluate(p*0,reward,np.zeros(n,dtype=int),np.full(n,10),np.arange(n))["status"]=="insufficient support"


def test_dashboard_coverage(tmp_path, monkeypatch):
    from tools import training_status as ui
    monkeypatch.setattr(ui, "OUT", tmp_path)
    monkeypatch.setattr(ui, "WORKER", tmp_path)
    monkeypatch.setattr(ui, "installed", lambda path: [])
    snap = dict(total=76000, size=5*1024**3, patch="16.2", regions=[("NA1",600)],
                counts=[("TOP",200,7,45,3)])
    page = ui.dashboard(tmp_path, snap)
    assert "3/45" in page and "7/200" in page and "24,000 to go" in page


def test_response_timing():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from riftwatch.web.app import SecurityHeaders
    server = FastAPI()
    server.add_middleware(SecurityHeaders)
    resp = TestClient(server).get("/missing?private=hidden")
    value = resp.headers["server-timing"]
    assert value.startswith("app;dur=") and "hidden" not in value


def test_preparation_features_ignore_future_and_gaps():
    import pandas as pd
    from riftwatch.ml.history import enrich
    df = pd.DataFrame(dict(match_id=["a"]*3,participant_id=[1]*3,minute=[1,2,4],
        f_total_gold=[500,900,1000],f_current_gold=[200,100,200],
        f_u=[0.,.3,.6],f_v=[0.,.4,.9],f_dragon_up_in=[2,1,-1],f_in_river=[0,1,0]))
    assert "f_history_net_spend" not in enrich(df)
    features = enrich(df, experimental=True)
    assert features.f_history_displacement_1.iloc[1] == .5
    assert features.f_history_net_spend.iloc[1] == 500
    assert features.f_history_dragon_gold.tolist()==[0,100,0]
    assert pd.isna(features.f_history_net_spend.iloc[2])
    pd.testing.assert_frame_equal(features.iloc[:2], enrich(df.iloc[:2], experimental=True))


def test_timeline_tags_need_evidence():
    from riftwatch.web.honours import timeline_tags
    player = teams()[0]
    lane = {10:{"gold":800},15:{"gold":1500}}
    assert timeline_tags(player,[],lane,None,None)[0]["label"] == "Lane kingdom"
    tags = timeline_tags(player,[],{},-4000,dict(total=15,draft=2,objectives=7))
    assert [t["label"] for t in tags] == ["Comeback king","Objective king"]
    assert timeline_tags(player,[],{},-4000,dict(total=15,draft=9)) == []
    assert timeline_tags(player,[],{},None,dict(best=[dict(swing=14)]))[0]["label"] == "Clutch"


def test_fights_require_both_time_and_space():
    teams = {i:100 if i<=5 else 200 for i in range(1,11)}
    champions = {i:str(i) for i in teams}
    def kill(t,x,k,v,a):
        return dict(type="CHAMPION_KILL",timestamp=t,position=dict(x=x,y=200),
                    killerId=k,victimId=v,assistingParticipantIds=a,shutdownBounty=200)
    events = [kill(60000,200,1,6,[2,3]),kill(63000,11000,5,10,[4]),
              kill(68000,300,7,3,[8]),kill(110000,300,8,1,[])]
    fights = mapview.fight_windows(events, teams, champions, 100)
    assert len(fights)==1 and fights[0]["shutdown"]==200
    assert fights[0]["allies"] == ["1","2","3"] and fights[0]["enemies"] == ["6","7","8"]
    assert "1-1" in fights[0]["label"]


def test_fight_objectives_use_latest_prior_fight_only():
    from riftwatch.web import mapview
    teams={1:100,2:100,3:100,6:200,7:200,8:200}
    def kill(t):
        return dict(type="CHAMPION_KILL",timestamp=t,position=dict(x=100,y=100),
                    killerId=1,victimId=6,assistingParticipantIds=[2,3])
    def dragon(t,side=100):
        return dict(type="ELITE_MONSTER_KILL",timestamp=t,killerTeamId=side,monsterType="DRAGON")
    events=[]
    for start in (60000,90000):
        events.extend([kill(start),dict(kill(start+1000),killerId=7,victimId=3,
                                       assistingParticipantIds=[8])])
    events.extend([dragon(92000),dragon(93000,None),dragon(151000,200),dragon(151001)])
    fights=mapview.fight_windows(events,teams,{k:str(k) for k in teams},100)
    assert fights[0]["followups"]==[]
    assert len(fights[1]["followups"])==2
    assert "Your team" in fights[1]["followups"][0] and "enemy" in fights[1]["followups"][1]


def test_dashboard_flags_stale_logs_and_compares_brier_scores(tmp_path):
    import json
    from tools import training_status as ui
    log=tmp_path/"ranked-collection.log"
    log.write_text("75,553/200,000 ranked timelines")
    assert "paused" in ui.collection_state(log,log.stat().st_mtime+600)
    assert "Recent" in ui.collection_state(log,log.stat().st_mtime)
    data=dict(test="16.24",roles={"TOP":dict(eligible=50,base=.25,adjusted=.26)})
    (tmp_path/"draft-holdout.json").write_text(json.dumps(data))
    panel=ui.validation_panel(tmp_path)
    assert "0.25000" in panel and "0.26000" in panel and "16.24" in panel


def test_policy_requires_independent_effective_matches():
    import numpy as np
    from tools.policy_pilot import evaluate
    p=np.tile([.8,.2],(100,1))
    reward=np.tile([20.,10.],(100,1))
    chosen=np.ones(100,dtype=int)
    chosen[0]=0
    result=evaluate(p,reward,chosen,np.ones(100),np.arange(100))
    assert result["status"]=="insufficient support"
    assert result["matched_games"]==result["effective_games"]==1
    p[0]=[.1,.9]
    result=evaluate(p,reward,np.zeros(100,dtype=int),np.ones(100),np.arange(100))
    assert result["matched_games"]==100 and 50<result["effective_games"]<100


def test_policy_purges_matches_crossing_cutoff():
    import pandas as pd
    import pytest
    from tools.policy_pilot import split
    df=pd.DataFrame(dict(match_id=range(10),game_start=range(10),game_end=range(1,11)))
    train,test,_=split(df)
    assert train.game_end.max()<test.game_start.min()
    df.loc[2,"game_start"]=None
    with pytest.raises(ValueError,match="Incomplete"):
        split(df)


def test_policy_dashboard_handles_withheld_estimates(tmp_path):
    import json
    from tools.training_status import validation_panel
    report=dict(signal="insufficient support",games=80,effective_games=4.5)
    (tmp_path/"policy-TOP.json").write_text(json.dumps(report))
    page=validation_panel(tmp_path)
    assert "Unavailable" in page and "4.5" in page and "insufficient support" in page
