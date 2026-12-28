"""Evaluate the offline action-ranking pilot on undated parquet files."""
import argparse
from pathlib import Path
import pandas as pd
from riftwatch.ml.action_balance import evaluate_frame


def evaluate(path):
    return evaluate_frame(pd.read_parquet(path))


if __name__=="__main__":
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    args=parser.parse_args()
    for role in ("JUNGLE","UTILITY","MIDDLE","TOP","BOTTOM"):
        result=evaluate(args.data/(role+".parquet"))
        print(json.dumps(dict(role=role,**result)),flush=True)
