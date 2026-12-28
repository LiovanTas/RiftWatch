"""Offline action ranking experiment. Never changes stored probabilities or model files."""
import argparse
from pathlib import Path

import numpy as np


def split_groups(ids):
    """Make disjoint fit, tuning and test game sets. No chronology in legacy files."""
    keys = np.unique(ids)
    if len(keys)<20:
        raise ValueError("Need at least 20 games")
    np.random.default_rng(27).shuffle(keys)
    n = len(keys)//5
    return tuple(np.isin(ids, s) for s in (keys[2*n:],keys[n:2*n],keys[:n]))


def scores(y, probabilities, prior, alpha):
    from sklearn.metrics import precision_recall_fscore_support
    predicted = np.argmax(probabilities / prior**alpha, axis=1)
    _, recall, f1, support = precision_recall_fscore_support(
        y, predicted, labels=np.arange(len(prior)), zero_division=0)
    return dict(alpha=alpha, accuracy=float(np.mean(predicted==y)),
                macro=float(np.mean(f1)), recall=recall.tolist(), examples=support.tolist())


def choose(rows):
    # Predeclare a two percentage point tuning loss limit.
    valid = [r for r in rows if r["accuracy"]>=rows[0]["accuracy"]-.02]
    return max(valid,key=lambda r:(r["macro"],r["accuracy"],-r["alpha"]))


def rescale(probabilities, temperature):
    """Temperature scaling preserves the highest-probability class."""
    p=np.asarray(probabilities,dtype=float)
    if (not np.isfinite(temperature) or temperature<=0 or p.ndim!=2 or not len(p)
            or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(axis=1),1)):
        raise ValueError("Invalid probability matrix or temperature")
    logits=np.log(p.clip(1e-12,1))/temperature
    values=np.exp(logits-logits.max(axis=1,keepdims=True))
    return values/values.sum(axis=1,keepdims=True)


def calibration(y_tune, tune, y_test, test, games):
    """Fit on tuning games only and compare paired losses across whole test games."""
    def loss(y,p):
        return -np.log(p[np.arange(len(y)),y].clip(1e-12,1))
    temperatures=(1.,.65,.75,.85,.95,1.1,1.25,1.5,2.)
    temp=min(temperatures,key=lambda t:loss(y_tune,rescale(tune,t)).mean())
    scaled=rescale(test,temp)
    _,idx=np.unique(games,return_inverse=True)
    def per_game(values):
        return np.bincount(idx,weights=values)/np.bincount(idx)
    def gap(p):
        conf=p.max(axis=1)
        hits=(p.argmax(axis=1)==y_test)
        bins=np.minimum(9,(conf*10).astype(int))
        return float(np.abs(np.bincount(bins,weights=hits-conf)).sum()/len(hits))
    raw=per_game(loss(y_test,test))
    adjusted=per_game(loss(y_test,scaled))
    delta=raw-adjusted
    margin=float(1.96*delta.std(ddof=1)/np.sqrt(len(delta))) if len(delta)>1 else None
    return dict(temperature=temp,raw=float(raw.mean()),scaled=float(adjusted.mean()),
                gap_before=gap(test),gap_after=gap(scaled),
                reduction=float(delta.mean()),margin=margin,games=len(delta))


def evaluate_frame(frame, *, patches=None):
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.impute import SimpleImputer
    from riftwatch.ml.train import _features
    from riftwatch.ml.history import enrich
    df = enrich(frame)
    if patches is None:
        fit, tune, test = split_groups(df.match_id.to_numpy())
    else:
        if len(patches)!=3 or len(set(patches))!=3 or df.groupby("match_id").patch.nunique().max()!=1:
            raise ValueError("Expected three distinct patches and one patch per game")
        fit,tune,test = [df.patch.eq(p).to_numpy() for p in patches]
        if min(df.match_id[rows].nunique() for rows in (fit,tune,test))<50:
            raise ValueError("Too few eligible matches")
        if not (df.game_end[fit].max()<df.game_start[tune].min() and
                df.game_end[tune].max()<df.game_start[test].min()):
            raise ValueError("Overlapping patch samples")
    features = df[_features(df)]
    clean = SimpleImputer(strategy="median").fit(features[fit])
    x = clean.transform(features)
    labels = df.decision.to_numpy()
    forest = ExtraTreesClassifier(n_estimators=40,min_samples_leaf=12,
                                  max_features="sqrt",n_jobs=1,random_state=27)
    forest.fit(x[fit],labels[fit])
    if not np.isin(labels,forest.classes_).all():
        raise ValueError("Action absent from training")
    y = np.searchsorted(forest.classes_,labels)
    prior = np.bincount(y[fit])/fit.sum()
    p = forest.predict_proba(x[tune])
    selected = choose([scores(y[tune],p,prior,a) for a in (0,.1,.2,.3,.4,.5,.6)])
    held = forest.predict_proba(x[test])
    return dict(actions=forest.classes_.tolist(), games=len(np.unique(df.match_id[test])),
                calibration=calibration(y[tune],p,y[test],held,df.match_id[test].to_numpy()),
                baseline=scores(y[test],held,prior,0),
                adjusted=scores(y[test],held,prior,selected["alpha"]))
