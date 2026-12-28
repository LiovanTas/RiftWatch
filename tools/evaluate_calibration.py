"""Evaluate alternative calibration on the v7 games outside the prior 7,500-game pilot."""
import argparse
from pathlib import Path

import numpy as np

from riftwatch.winprob import model as wp


def train_predictions(dataset, candidate_dir=None):
    with np.load(dataset) as archive:
        ids = np.unique(archive["games"])
        excluded = np.random.default_rng(42).choice(ids, 7500, replace=False)
        rows = ~np.isin(archive["games"], excluded)
        pairs = ~np.isin(archive["pair_games"], excluded)
        data = {k: archive[k][pairs if k.startswith("pair_") else rows]
                for k in archive.files if k != "match_ids"}
    wp.ENSEMBLE = {"state_plus": 2}
    wp.ALPHAS = (0.001,)
    model, metrics = wp.train(data, layers=(32, 16), variants=[("state_plus", wp.PLUS_FEATURES, False)])
    if candidate_dir is not None:
        if (candidate_dir / wp.DIRNAME).exists():
            raise FileExistsError("Choose a new candidate directory to preserve existing models")
        metrics["variants"][0]["label"] = "Pilot: two resampled game-state networks"
        wp.save(model, metrics, candidate_dir)
        restored = wp.load(candidate_dir)
        sample = wp._inputs(model, data["X"][:256])
        np.testing.assert_allclose(model.predict(sample), restored.predict(sample))
        print("Reload verified:", restored.version, type(restored.calibrator).__name__)
    _, cal, test = wp._split(data["games"])
    held = cal | test
    raw = model.raw(wp._inputs(model, data["X"][held]))
    print("Training sample:", metrics["games"], "test:", metrics["test_games"], flush=True)
    return dict(raw=raw, test=test[held], **{k: data[k][held] for k in ("minutes", "games", "y")})

def evaluate(data):
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    from riftwatch.winprob.calibration import SharedSpline, SmoothSpline, SplineCalibration

    raw, y, games, minute, test = (data[k] for k in ("raw", "y", "games", "minutes", "test"))
    cal = ~test
    if np.intersect1d(games[test], games[cal]).size:
        raise ValueError("Calibration and test games overlap")
    losses = {}
    results = {}
    for cls in (wp.PhasePlatt, SplineCalibration, SharedSpline, SmoothSpline):
        cv, count = wp._held_out_losses(raw[cal], y[cal], games[cal], minute[cal], cls)
        curve = cls().fit(raw[cal], y[cal], minute[cal])
        p = curve.predict(raw[test], minute[test]).clip(0.001, 0.999)
        yt = y[test]
        _, inv = np.unique(games[test], return_inverse=True)
        ll = -yt * np.log(p) - (1 - yt) * np.log1p(-p)
        losses[cls] = np.bincount(inv, ll), np.bincount(inv)
        late = minute[test] >= 30
        results[cls.__name__] = dict(selection_loss=float(cv.sum()/count.sum()),
            log_loss=float(log_loss(yt, p)), brier=float(brier_score_loss(yt, p)),
            auc=float(roc_auc_score(yt, p)), ece=float(wp._ece(p, yt)),
            late_ece=float(wp._ece(p[late], yt[late])) if late.any() else None)
    return dict(test_games=len(np.unique(games[test])), calibration_games=len(np.unique(games[cal])),
                variants=results, smooth_vs_spline=wp._paired(losses[SplineCalibration], losses[SmoothSpline]),
                shared_vs_spline=wp._paired(losses[SplineCalibration], losses[SharedSpline]), game_bootstrap=wp._paired(losses[wp.PhasePlatt], losses[SplineCalibration]))


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--candidate-dir", type=Path, help="Save the pilot separately for offline review")
    args = parser.parse_args()
    print(json.dumps(evaluate(train_predictions(args.dataset, args.candidate_dir)), indent=2))
