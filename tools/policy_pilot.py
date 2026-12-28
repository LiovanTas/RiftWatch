"""Offline contextual bandit research. Never modifies the serving models.

Study a small shift from observed action frequencies toward actions associated
with higher three-minute gold changes. Estimates depend on measured context
and estimated propensities. Hidden factors can change the direction of results.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.model_selection import GroupShuffleSplit


def split(df):
    if df.match_id.isna().any() or df.match_id.nunique()<2:
        raise ValueError("Need distinct matches with IDs")
    if "game_start" in df:
        if df.game_start.isna().any():
            raise ValueError("Incomplete timestamps")
        if df.groupby("match_id").game_start.nunique().max() != 1:
            raise ValueError("Conflicting match timestamps")
        starts = df.drop_duplicates("match_id").game_start.sort_values()
        cutoff = starts.iloc[int(.8*len(starts))]
        train = df[df.game_start < cutoff]
        if "game_end" in df:
            if df.game_end.isna().any() or (df.game_end<df.game_start).any():
                raise ValueError("Invalid game end")
            train = train[train.groupby("match_id").game_end.transform("max") < cutoff]
        if train.empty:
            raise ValueError("No non-overlapping training matches")
        return train, df[df.game_start >= cutoff], "time"
    idx, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=73)
                     .split(df, groups=df.match_id))
    return df.iloc[idx], df.iloc[test], "match"


def evaluate(prob, reward, chosen, observed, games, *, floor=.10):
    """Doubly robust estimate of a 10% shift. Each held-out match gets one vote."""
    prob, reward = np.asarray(prob,float), np.asarray(reward,float)
    chosen, observed, games = map(np.asarray,(chosen,observed,games))
    if (prob.ndim!=2 or not prob.size or prob.shape!=reward.shape
            or any(x.shape!=(len(prob),) for x in (chosen,observed,games))
            or not np.issubdtype(chosen.dtype,np.integer)
            or (chosen<0).any() or (chosen>=prob.shape[1]).any()
            or not 0<floor<=1 or (prob<0).any() or (prob.sum(axis=1)>1.000001).any()
            or pd.isna(games).any()
            or not all(np.isfinite(x).all() for x in (prob,reward,observed))):
        raise ValueError("Invalid policy evidence")
    # Columns for underrepresented training actions have already been zeroed.
    preferred = np.where(prob>=floor,reward,-np.inf).argmax(axis=1)
    idx = np.arange(len(chosen))
    propensity = prob[idx,preferred]
    supported = propensity>=floor
    matched = supported & (chosen==preferred)
    weight = np.where(matched,1/propensity.clip(floor),0)
    value = reward[idx,preferred] + weight*(observed-reward[idx,chosen])
    change = .1*np.where(supported,value-observed,0)
    grouped = pd.DataFrame(dict(game=games,change=change,weight=weight)).groupby("game").mean()
    mass = grouped.weight.to_numpy()
    ess = float(mass.sum()**2/(mass@mass)) if mass.any() else 0.
    info = dict(games=len(grouped), decisions=len(chosen), minimum_probability=floor,
                matched_games=int((mass>0).sum()),effective_games=round(ess,1),
                supported_fraction=float(supported.mean()),matched_fraction=float(matched.mean()))
    if ess+1e-9<50:
        return dict(status="insufficient support",**info)
    avg = float(grouped.change.mean())
    margin = 1.96*float(grouped.change.sem())
    return dict(status="research only",estimated_gold_change=avg,
                approximate_interval=[avg-margin,avg+margin],**info)


def experiment(dataset):
    df = pd.read_parquet(dataset)
    # Restrict the pilot to early play in the ranked 15+ minute cohort.
    df = df[df.minute.between(2,10)].dropna(subset=["o_gold_swing","decision"]).copy()
    if df.role.nunique()!=1 or df.duplicated(["match_id","participant_id","minute"]).any():
        raise ValueError("Expected unique snapshots for one role")
    train, test, method = split(df)
    if train.match_id.nunique()<250 or test.match_id.nunique()<50:
        raise ValueError("Insufficient independent games")
    features = [c for c in df if c.startswith("f_")]
    x = train[features].astype(float).replace([np.inf,-np.inf],np.nan)
    med = x.median().fillna(0)
    xt = test[features].astype(float).replace([np.inf,-np.inf],np.nan).fillna(med).to_numpy()
    x = x.fillna(med).to_numpy()
    settings = dict(n_estimators=36, min_samples_leaf=20, max_depth=12, random_state=73, n_jobs=1)
    policy = ExtraTreesClassifier(**settings).fit(x, train.decision)
    actions = pd.Index(policy.classes_)
    chosen = actions.get_indexer(test.decision)
    if (chosen<0).any():
        raise ValueError("Previously unseen actions")
    prob = policy.predict_proba(xt)
    reward = np.zeros_like(prob)
    for col, action in enumerate(actions):
        mask = (train.decision == action).to_numpy()
        if train.loc[mask,"match_id"].nunique() < 50:
            prob[:,col] = 0
            continue
        model = ExtraTreesRegressor(**settings).fit(x[mask],train.loc[mask,"o_gold_swing"])
        reward[:,col] = model.predict(xt)
    args=(prob,reward,chosen,test.o_gold_swing.to_numpy(),test.match_id)
    primary=evaluate(*args)
    checks=[evaluate(*args,floor=floor) for floor in (.05,.15,.20)]
    intervals=[r.get("approximate_interval") for r in [primary,*checks]]
    signal="insufficient support"
    if all(intervals):
        signal=("positive" if all(lo>0 for lo,hi in intervals) else
                "negative" if all(hi<0 for lo,hi in intervals) else "inconclusive")
    return dict(role=str(df.role.iloc[0]),split=method,train_games=train.match_id.nunique(),
                sensitivity=checks,signal=signal,**primary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    print(json.dumps(experiment(parser.parse_args().dataset),allow_nan=False))
