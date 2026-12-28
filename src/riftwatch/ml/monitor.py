"""Held-out decision loss by patch, with uncertainty estimated across whole matches."""
import numpy as np
import pandas as pd


def report(games, patches, losses, *, min_games=50):
    df = pd.DataFrame({"game": np.asarray(games), "patch": np.asarray(patches),
                       "loss": np.asarray(losses, dtype=float)})
    if not np.isfinite(df.loss).all() or df.groupby("game").patch.nunique().max() > 1:
        raise ValueError("Expected finite losses and one patch per game")
    rows = []
    previous = None
    # Input follows game start time. A patch with too little data cannot act as reference.
    for patch, group in df.groupby("patch", sort=False):
        by_game = group.groupby("game").loss.mean()
        row = dict(patch=str(patch), games=len(by_game), mean_game_loss=round(float(by_game.mean()), 5),
                   status="insufficient")
        if len(by_game) >= min_games:
            row["status"] = "reference"
            if previous is not None:
                prior, baseline = previous
                delta = by_game.mean() - baseline.mean()
                margin = 1.96 * np.hypot(by_game.sem(), baseline.sem())
                row.update(reference=prior, delta=round(float(delta), 5),
                           interval=[round(float(delta-margin), 5), round(float(delta+margin), 5)],
                           status="review" if delta > margin and delta >= .02 else "stable")
            previous = str(patch), by_game
        rows.append(row)
    return rows


def compare(baseline, candidate, rows):
    """Paired holdout comparison for models fitted on identical training games."""
    from riftwatch.ml.history import enrich
    from riftwatch.ml.train import _matrix

    def losses(model):
        seq = model.metrics.get("history", False)
        x = _matrix(enrich(rows) if seq else rows, model.features, model.champions, signed=seq)
        idx = pd.Index(model.decision_model.classes_).get_indexer(rows.decision)
        if (idx < 0).any():
            raise ValueError("Unseen decision in held-out data")
        prob = model.decision_model.predict_proba(x)
        return -np.log(prob[np.arange(len(idx)), idx].clip(1e-12, 1))

    differences = pd.Series(losses(baseline) - losses(candidate)).groupby(rows.match_id.to_numpy()).mean()
    avg = float(differences.mean())
    margin = float(1.96 * differences.sem())
    return {"games": len(differences), "loss_reduction": avg, "interval": [avg-margin, avg+margin]}


def paired_decisions(previous, current, held, cutoff, proba):
    """Compare two time-split candidates on identical, unseen games, weighting games equally."""
    from riftwatch.ml.train import _matrix

    if previous is None:
        return {"status": "No previous candidate"}
    old = previous.metrics.get("holdout_from")
    if not old or not previous.metrics.get("history"):
        return {"status": "Unknown training window"}
    try:
        overlap = (float(old) > float(cutoff) if isinstance(cutoff, (int, float, np.number))
                   else pd.Timestamp(old) > pd.Timestamp(cutoff))
    except (TypeError, ValueError):
        return {"status": "Unknown training window"}
    if overlap:
        return {"status": "Overlapping training window"}
    if previous.role != current or not set(previous.features).issubset(held.columns):
        return {"status": "Incompatible features"}
    classes = list(previous.decision_model.classes_)
    if set(classes) != set(proba.columns):
        return {"status": "Different actions"}
    matrix = _matrix(held, previous.features, previous.champions, signed=True)
    old_prob = previous.decision_model.predict_proba(matrix)
    new_prob = proba[classes].to_numpy()
    truth = pd.Index(classes).get_indexer(held.decision)
    if (truth < 0).any() or not all(np.isfinite(p).all() for p in (old_prob, new_prob)):
        return {"status": "Invalid predictions"}
    take = np.arange(len(held)), truth
    result = pd.DataFrame({"match": held.match_id.to_numpy()})
    for name, values in (("previous", old_prob), ("candidate", new_prob)):
        result[name] = -np.log(values[take].clip(1e-12, 1))
        result[name + "_accuracy"] = (values.argmax(axis=1) == truth).astype(float)
    means = result.groupby("match").mean()
    if len(means) < 2:
        return {"status": "Insufficient games"}
    delta = means.previous - means.candidate
    gain = float(delta.mean())
    margin = 1.96 * float(delta.sem())
    verdict = ("Insufficient games" if len(delta) < 50 else
               "Lower loss" if gain > margin else "Higher loss" if gain < -margin else "Inconclusive")
    return dict(status=verdict, games=len(delta), reduction=gain,
                interval=[gain-margin, gain+margin], **means.mean().to_dict())
