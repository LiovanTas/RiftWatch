"""Evaluate early three-minute death risk before the next action. No production writes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from riftwatch.ml.history import enrich

if __package__:
    from .attention_pilot import game_split
else:
    from attention_pilot import game_split


def inputs(df):
    """Exclude the action being judged, IDs and all future outcome columns."""
    frame = enrich(df)
    return frame.filter(regex=r"^f_").astype(float).replace([np.inf, -np.inf], np.nan)


def align_outcomes(df):
    """Existing row t predicts (t+1, t+4]. Shift the label onto snapshot t+1."""
    keys = ["match_id","participant_id"]
    if df.duplicated(keys+["minute"]).any():
        raise ValueError("Duplicate player-minute")
    data = df.sort_values(keys+["minute"]).copy()
    grouped = data.groupby(keys,sort=False)
    previous = grouped.minute.shift(1)
    data["o_player_died"] = grouped.o_player_died.shift(1)
    return data[data.minute.sub(previous).eq(1)].reset_index(drop=True)


def evaluate(df):
    # All source matches in the ranked cohort run at least 15 minutes.
    df = align_outcomes(df)
    df = df[df.minute.between(3,10)].reset_index(drop=True)
    if df.role.nunique() != 1 or df.match_id.nunique() < 250:
        raise ValueError("Need at least 250 games for a single role")
    tr,val,te = game_split(df)
    x = inputs(df).to_numpy()
    if not df.o_player_died.isin([0,1]).all():
        raise ValueError("Invalid outcome")
    y = df.o_player_died.to_numpy(dtype=int)
    model = HistGradientBoostingClassifier(max_iter=60,learning_rate=.08,max_leaf_nodes=15,
        min_samples_leaf=60,l2_regularization=2,early_stopping=False,random_state=42)
    model.fit(x[tr],y[tr])
    valid = model.decision_function(x[val]).reshape(-1,1)
    calibrator = LogisticRegression(C=10).fit(valid,y[val])
    threshold = float(np.quantile(valid,.9))
    test_scores = model.decision_function(x[te]).reshape(-1,1)
    pred = calibrator.predict_proba(test_scores)[:,1]
    baseline = df.iloc[tr].groupby("minute").o_player_died.mean()
    ref = df.minute.iloc[te].map(baseline).fillna(y[tr].mean()).to_numpy()
    target = y[te]
    higher = test_scores.ravel() >= threshold
    if not higher.any():
        raise ValueError("No examples above validation threshold")
    gap = pd.Series((target-ref)**2 - (target-pred)**2).groupby(df.match_id.iloc[te].to_numpy()).mean()
    avg,half = float(gap.mean()),float(1.96*gap.sem())
    bins = []
    for i in range(10):
        mask = np.minimum((pred*10).astype(int),9)==i
        if mask.sum() >= 100:
            bins.append(dict(count=int(mask.sum()),expected=float(pred[mask].mean()),actual=float(target[mask].mean())))
    return dict(role=str(df.role.iloc[0]), split="chronological" if "game_start" in df and
        df.game_start.notna().all() else "match", games=[int(df.match_id.iloc[g].nunique()) for g in (tr,val,te)],
        rate=float(target.mean()), alert_rate=float(higher.mean()), alert_precision=float(target[higher].mean()),
        recall=float(higher[target==1].mean()), auc=float(roc_auc_score(target,pred)),
        baseline_loss=float(log_loss(target,ref)), loss=float(log_loss(target,pred)),
        baseline_brier=float(brier_score_loss(target,ref)), brier=float(brier_score_loss(target,pred)),
        match_brier_improvement=[avg-half,avg+half], calibration=bins)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    folder = parser.parse_args().directory
    for role in ("JUNGLE","UTILITY","TOP","MIDDLE","BOTTOM"):
        print(json.dumps(evaluate(pd.read_parquet(folder / f"{role}.parquet")),allow_nan=False),flush=True)
