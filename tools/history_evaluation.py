"""Paired ExtraTrees feature check. Pass the directory containing the five role parquet files."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import log_loss
from riftwatch.ml.history import enrich
if __name__ == "__main__":
    for role in ("JUNGLE","UTILITY","MIDDLE","TOP","BOTTOM"):
        frame=enrich(pd.read_parquet(Path(sys.argv[1])/f"{role}.parquet"), experimental=True)
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=33).split(frame,groups=frame.match_id))
        cols=[c for c in frame if c.startswith("f_")]
        old=[c for c in cols if not c.startswith(("f_history_displacement","f_history_dragon","f_history_net_spend","f_history_unspent_share"))]
        results=[]
        for features in [old,cols]:
            matrix=frame[features].fillna(-999).to_numpy(dtype="f")
            model=ExtraTreesClassifier(n_estimators=24,max_depth=14,min_samples_leaf=12,n_jobs=1,random_state=33)
            model.fit(matrix[a],frame.decision.iloc[a])
            p=model.predict_proba(matrix[b])
            results.append(round(log_loss(frame.decision.iloc[b],p,labels=model.classes_),6))
        print(role,frame.match_id.iloc[b].nunique(),len(cols)-len(old),results,flush=True)
