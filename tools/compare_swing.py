"""Compare constrained and unconstrained Swing candidates on identical games, without deploying."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from riftwatch.winprob import model as wp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Trusted local v7 archive with sibling .catalog.joblib")
    parser.add_argument("--games", type=int, default=7500)
    args = parser.parse_args()
    catalog = joblib.load(args.dataset.with_suffix(".catalog.joblib"))
    with np.load(args.dataset) as archive:
        ids = np.random.default_rng(42).choice(np.unique(archive["games"]), args.games, replace=False)
        rows = np.isin(archive["games"], ids)
        pairs = np.isin(archive["pair_games"], ids)
        data = {k: archive[k][pairs if k.startswith("pair_") else rows]
                for k in archive.files if k != "match_ids"}
    wp.ENSEMBLE = {"state_plus": 2}
    wp.ALPHAS = (0.001,)
    variants = [(name + suffix, features, identity) for suffix in ("", ":free")
                for name, features, identity in wp.VARIANTS if name in ("state_plus", "stacked_plus")]
    _, metrics = wp.train(data, catalog, layers=(32, 16), variants=variants, log=lambda *_: None)
    keys = ("name", "log_loss", "brier", "auc", "ece", "selection_log_loss", "test_take_rows",
            "test_takes_wrong_way", "calibration_by_phase")
    print(json.dumps({"games": len(ids), "test_games": metrics["test_games"], "chosen": metrics["chosen"],
                      "variants": [{k: v[k] for k in keys if k in v} for v in metrics["variants"]]}, indent=2))


if __name__ == "__main__":
    main()
