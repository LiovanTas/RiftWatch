from tests.test_riftscore import sample, rs
from riftwatch.web.performance import phase_changes, phases


def test_phase_boundaries_and_draft():
    line = [3.0] * 15 + [10.] * 10 + [6.] * 6
    segments = phase_changes(line, 1., 1800)
    assert segments == {"Early":(2,15),"Mid":(7,10),"Late":(-4,5)}
    assert sum(gain for gain, _ in segments.values()) == line[-1]-1
    assert "Late" not in phase_changes(line[:27],1,1600)
    assert not phase_changes(line[:15],1,1800)
    assert not phase_changes([float("nan")]*31,1,1800)


def test_sample_and_phase_normalization():
    class DB:
        def execute(self, sql, params):
            assert params[2]=="v1" and len(params[0])==5
            return [(i,[2.]*15+[4.]*6,0) for i in range(5)]
    games = [dict(match_id=i,participant_id=1,duration_s=1200) for i in range(5)]
    stats = phases(DB(),games,"v1")
    assert [s["value"] for s in stats]==[1.3,4,None]
    assert [s["games"] for s in stats]==[5,5,0]
    assert phases(None,games,None)==[]


def test_role_isolation_and_progress():
    table, rows = sample()
    for i,row in enumerate(rows):
        row.update(match_id=str(i),participant_id=1)
    report=rs.summarize(rows,table,"GOLD",section="progress")
    assert report["change"]==0 and len(report["blocks"])==4
    assert report["spread"]==0 and report["best"]["match_id"]=="0"
    for row in rows[:7]:
        row.update(position="UTILITY")
    report=rs.summarize(rows,table,"GOLD",section="performance",selected="UTILITY")
    assert report["total"]==7 and len(report["blocks"])==1
    assert all(s["key"]!="cs_min" for s in report["skills"])
    assert report["change"] is None and report["phases"]==[]
    assert rs.summarize(rows,table,"GOLD",section="progress",selected="invalid")["role"]=="TOP"
    assert rs.summarize(rows[:2],table,"GOLD",section="progress") is None


def test_death_rewind_uses_only_earlier_position():
    from riftwatch.web.mapview import death_review
    events = [dict(type="CHAMPION_KILL",victimId=1,timestamp=120000),
              dict(type="ELITE_MONSTER_KILL",killerTeamId=200,timestamp=151000,monsterType="DRAGON")]
    frames = [dict(timestamp=i*60000) for i in range(3)]
    minutes = [dict(state=dict(unspent=g),pos={"1":{}}) for g in (0,1750,2500)]
    rows=death_review(events,minutes,frames,1,100,"JUNGLE")
    assert len(rows)==1 and rows[0]["minute"]==1
    assert "1,750" in rows[0]["facts"][0] and "dragon" in rows[0]["facts"][1]
    assert "Smite" in rows[0]["prompt"]
    minutes[1]["state"]["dead"]=True
    assert not death_review(events,minutes,frames,1,100,"JUNGLE")


def test_before_action_matrix_never_reads_outcomes():
    import pandas as pd
    from tools.death_risk import inputs
    df=pd.DataFrame(dict(match_id=["a","a"],participant_id=[1,1],minute=[2,3],
        f_cs=[10,15], decision=["farm","base"], o_player_died=[1,0]))
    base=inputs(df)
    df["decision"]="roam"
    df["o_player_died"]=0
    pd.testing.assert_frame_equal(base,inputs(df))
    assert all(key.startswith("f_") for key in base)


def test_death_labels_start_at_current_minute_and_never_cross_players():
    import pandas as pd
    from tools.death_risk import align_outcomes
    df = pd.DataFrame(dict(match_id=["a"]*5+["b"],participant_id=[1,1,1,2,2,1],
        minute=[3,2,5,2,3,4],o_player_died=[0,1,1,0,1,0]))
    data = align_outcomes(df)
    assert data.minute.tolist() == [3,3]
    assert data.o_player_died.tolist() == [1,0]
