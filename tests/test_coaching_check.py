from riftwatch.web.performance import practice_check
from riftwatch.web.rating_check import auc, compare
from tests.test_riftscore import sample, rs


def test_auc_ties_and_empty_class():
    assert auc([(1,True),(1,False)]) == .5
    assert auc([(2,True),(1,False)]) == 1
    assert auc([(1,True)]) is None
    table,rows=sample()
    rows[0].update(cs=200,tier="GOLD",next_win=True)
    rows[1].update(cs=90,tier="GOLD",next_win=False)
    assert compare(rows[:2],table)["TOP"] == dict(n=2, weighted=1, equal=1)


def test_death_target_is_lower_and_uses_prior_games():
    table,rows=sample()
    for i,r in enumerate(rows):
        r.update(match_id=str(i),deaths=i if i<5 else 2)
        r.update(rs.rate(r,table,"GOLD"))
    assert practice_check(rows[:9],"deaths_10") is None
    goal=practice_check(rows,"deaths_10")
    assert goal["hits"]==3 and goal["prior"]==1 and goal["example"]=="0"
    assert goal["direction"]=="at most"


def test_coach_only_uses_valid_champion_observations():
    table,rows=sample()
    for i,r in enumerate(rows):
        r.update(match_id=str(i),cs=40+i)
    pool=rs.summarize(rows,table,"GOLD",section="performance")["pool"]
    assert pool[0]["check"]["prior"]==2.35
    assert pool[0]["check"]["hits"]==0
    assert pool[0]["check"]["example"]=="4"
    rows[9]["champion_id"]=30
    assert rs.summarize(rows[:10],table,"GOLD",section="performance")["pool"][0]["check"] is None


def test_bottom_practice_and_zero_farm_target():
    table,rows=sample()
    table["GOLD","BOTTOM"]=table["GOLD","TOP"]
    for row in rows:
        row.update(position="BOTTOM",cs=0)
    champ=rs.summarize(rows,table,"GOLD",section="performance")["pool"][0]
    assert "first recall" in champ["advice"]
    assert champ["check"] is None


def test_fixed_goal_keeps_the_original_benchmark():
    rows=[dict(duration_s=1200, cs=cs, parts={"cs_min":1})
          for cs in [100]*5+[140]*5+[120]*5]
    result=practice_check(rows,"cs_min")
    assert result["prior"]==7
    assert result["retention"]==dict(target=6,before=5,after=0,label="Slipped")
    assert practice_check(rows[:14],"cs_min")["retention"] is None
    for g in rows:
        g.update(deaths=2,parts={"deaths_10":1})
    assert practice_check(rows,"deaths_10")["retention"]["label"]=="Maintained"


def test_recurring_counts_games_and_isolates_roles():
    from tests.test_plan import game
    from riftwatch.web.plan import recurring, review_url
    rows=[game(i,while_dead=(4, 10.0) if i>=7 else (0,0)) for i in range(10)]
    rows[-1]["deaths"]=[({"t":123456,"clock":"2:03"},2,["while_dead"])]
    rows.append(game(10,role="TOP"))
    found=recurring(rows,"JUNGLE","na/Me 2-tag")
    assert found[0]["now"]==3 and found[0]["before"]==0
    assert found[0]["url"]=="/games/NA1_9?as=na/Me%202-tag#death-123456"
    assert not recurring(rows[:9],"JUNGLE","x")
    assert "#" not in review_url(rows[0],"x",{"t":"invalid"})


def test_action_balance_no_game_leakage_and_accuracy_guard():
    import numpy as np
    from riftwatch.ml.action_balance import split_groups,choose,scores
    ids=np.repeat(np.arange(100),3)
    fit,tune,test=split_groups(ids)
    assert np.all(fit.astype(int)+tune.astype(int)+test.astype(int)==1)
    assert not set(ids[fit]) & set(ids[tune])
    assert not set(ids[test]) & set(ids[fit|tune])
    base=dict(accuracy=.60,macro=.32,alpha=0)
    safe=dict(accuracy=.59,macro=.36,alpha=.1)
    assert choose([base,safe,dict(accuracy=.55,macro=.5,alpha=.4)]) is safe
    p=np.array([[.6,.4]])
    assert scores(np.array([1]),p,np.array([.9,.1]),.5)["accuracy"]==1
    assert p.tolist()==[[.6,.4]]


def test_patch_pilot_rejects_overlap_and_keeps_tuning_separate():
    import pandas as pd
    import pytest
    from riftwatch.ml.action_balance import evaluate_frame
    patches=["16.22","16.23","16.24"]
    df=pd.DataFrame([dict(match_id=str(i),participant_id=1,minute=2,patch=patches[i//50],
                          game_start=i*100,game_end=i*100+90,f_minute=2,decision="base" if i%4 else "farm")
                     for i in range(150)])
    result=evaluate_frame(df,patches=patches)
    assert result["games"]==50
    assert sum(result["baseline"]["examples"])==50
    df.loc[49,"game_end"]=5000
    with pytest.raises(ValueError,match="Overlapping"):
        evaluate_frame(df,patches=patches)
    df.loc[100,"participant_id"]=2
    df.loc[100,"match_id"]="1"
    with pytest.raises(ValueError,match="distinct patches"):
        evaluate_frame(df,patches=patches)


def test_action_pilot_is_opt_in_and_only_stores_aggregate(tmp_path,monkeypatch):
    import json
    from riftwatch.web import action_check
    patches=["16.21","16.22","16.23","16.24"]
    called=[]
    def run(pool, sample):
        called.append(sample)
        return dict(status="finished",games=123)
    monkeypatch.setattr(action_check,"run",run)
    action_check.requested_pilot(None,tmp_path,patches)
    assert not called
    (tmp_path/"run-action-pilot").touch()
    action_check.requested_pilot(None,tmp_path,patches)
    action_check.requested_pilot(None,tmp_path,patches)
    assert called==[patches[-3:]]
    assert json.loads((tmp_path/"action-pilot.json").read_text())["games"]==123


def test_calibration_uses_only_tune_labels_and_weights_test_games_equally():
    import numpy as np
    from riftwatch.ml.action_balance import calibration,rescale
    p=np.array([[.7,.3],[.7,.3],[.1,.9]])
    labels=np.array([0,0,1])
    args=(labels,p)
    game=np.array([1,1,2])
    a=calibration(*args,labels,p,game)
    b=calibration(*args,1-labels,p,game)
    assert a["temperature"]==b["temperature"]<1
    assert a["games"]==2 and a["reduction"]>0>b["reduction"]
    assert np.isclose(a["raw"],(-np.log(.7)-np.log(.9))/2)
    adjusted=rescale(p,a["temperature"])
    assert np.allclose(adjusted.sum(axis=1),1)
    assert np.array_equal(adjusted.argmax(axis=1),p.argmax(axis=1))
