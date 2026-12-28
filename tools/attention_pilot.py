"""Offline last-token attention and tree ensemble, with disjoint tuning and test games."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from riftwatch.ml.history import enrich
from riftwatch.ml.train import _matrix


def windows(frame, width=5):
    """Oldest first. -1 marks unavailable observations."""
    if frame.duplicated(["match_id","participant_id","minute"]).any():
        raise ValueError("Duplicate player-minute")
    idx = pd.MultiIndex.from_frame(frame[["match_id","participant_id","minute"]])
    return np.column_stack([idx.get_indexer(pd.MultiIndex.from_arrays(
        [frame.match_id, frame.participant_id, frame.minute - lag])) for lag in reversed(range(width))])


class Attention:
    """One causal self-attention head evaluated at the last token, then residual MLP."""
    def __init__(self, dim, classes, seed=9):
        rng = np.random.default_rng(seed)
        self.params = [rng.normal(0, 1/np.sqrt(n), (n,k)).astype("f")
                       for n,k in [(dim,16),(dim,16),(dim,dim),(dim,64),(64,classes)]]
        self.params.append(np.zeros(5, dtype="f"))

    def forward(self, x, indices, y=None):
        q,k,v,w,h,bias = self.params
        z = x[indices]
        last = z[:,-1]
        query, keys = last @ q / 4, z @ k
        logits = (keys * query[:,None]).sum(2) + bias
        weights = softmax(np.where(indices < 0, -1e8, logits), axis=1)
        state = (weights[:,:,None] * z).sum(1)
        residual = last + state @ v
        hidden = np.maximum(0, residual @ w)
        p = softmax(hidden @ h, axis=1)
        if y is None:
            return p
        p[np.arange(len(y)), y] -= 1
        p /= len(y)
        dh = (p @ h.T) * (hidden > 0)
        dr = dh @ w.T
        da = ((dr @ v.T)[:,None] * z).sum(2)
        dl = weights * (da - (da * weights).sum(1,keepdims=True))
        dq = (dl[:,:,None] * keys).sum(1) / 4
        dk = dl[:,:,None] * query[:,None]
        return [last.T @ dq, z.reshape(-1,z.shape[2]).T @ dk.reshape(-1,16),
                state.T @ dr, residual.T @ dh, hidden.T @ p, dl.sum(0)]

    def fit(self, x, windows, y, train, epochs=10):
        rng = np.random.default_rng(71)
        first, second = [0]*6, [0]*6
        step = 0
        for _ in range(epochs):
            order = rng.permutation(train)
            for start in range(0,len(order),512):
                step += 1
                batch = order[start:start+512]
                for j,g in enumerate(self.forward(x, windows[batch], y[batch])):
                    first[j] = .9 * first[j] + .1 * g
                    second[j] = .999 * second[j] + .001 * g**2
                    self.params[j] -= .002 * (first[j]/(1-.9**step))/(np.sqrt(second[j]/(1-.999**step))+1e-8)


def calibrated_weights(p, truth, frequencies):
    """Tune temperature and prior adjustment on validation games only."""
    logits = np.log(p.clip(1e-10))
    prior = np.log(frequencies)
    def objective(params):
        temperature, strength = params
        z = logits / temperature - strength * prior
        from scipy.special import logsumexp
        return float((logsumexp(z, axis=1) - z[np.arange(len(truth)), truth]).mean())
    from scipy.optimize import minimize
    opt = minimize(objective, [1.,0.], bounds=[(.6,1.8),(-.2,.2)], method="L-BFGS-B")
    return opt.x if opt.success else np.array([1.,0.])


def benefits(truth, reference, candidate, games):
    take = np.arange(len(truth)), truth
    change = np.log(candidate[take].clip(1e-10)) - np.log(reference[take].clip(1e-10))
    paired = pd.Series(change).groupby(np.asarray(games)).mean()
    avg, half = float(paired.mean()), float(1.96*paired.sem())
    return dict(games=len(paired), mean_loss_reduction=avg, interval=[avg-half,avg+half])


def game_split(df):
    if "game_start" in df and df.game_start.notna().all():
        if df.groupby("match_id").game_start.nunique().max() > 1:
            raise ValueError("Inconsistent match times")
        starts = df.drop_duplicates("match_id").game_start.sort_values()
        first, last = starts.iloc[int(.64*len(starts))], starts.iloc[int(.8*len(starts))]
        ts = df.game_start
        parts = tuple(np.flatnonzero(mask) for mask in (ts<first,(ts>=first)&(ts<last),ts>=last))
        if not all(len(part) for part in parts):
            raise ValueError("Too few distinct game times")
        return parts
    splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=7)
    pool, test = next(splitter.split(df, groups=df.match_id))
    a,b = next(splitter.split(df.iloc[pool], groups=df.match_id.iloc[pool]))
    return pool[a], pool[b], test


def limited_power(prob, truth, freq, budget=.005):
    """Choose a label policy on validation only. Preserve the calibrated distribution."""
    from sklearn.metrics import f1_score
    floor = (prob.argmax(axis=1) == truth).mean() - budget
    options = []
    for power in np.linspace(0, 1, 51):
        pred = (prob / freq**power).argmax(axis=1)
        accuracy = (pred == truth).mean()
        if accuracy >= floor:
            options.append((f1_score(truth, pred, average="macro", labels=range(len(freq)),
                                     zero_division=0), accuracy, -float(power)))
    return -max(options)[2]


def experiment(frame):
    df = enrich(frame)
    tr, val, test = game_split(df)
    labels = pd.Index(sorted(df.decision.iloc[tr].unique()))
    y = labels.get_indexer(df.decision)
    if (y < 0).any():
        raise ValueError("Unseen label")
    champs = df.champion_id.iloc[tr].value_counts().head(240).index.tolist()
    f = [c for c in df if c.startswith("f_")]
    matrix = _matrix(df, f, champs, signed=True)
    tree = HistGradientBoostingClassifier(max_iter=110, learning_rate=.07, l2_regularization=1.,
        early_stopping=False, categorical_features=[False]*len(f)+[True], random_state=7)
    tree.fit(matrix[tr], y[tr])
    # The neural branch sees a sequence of raw snapshots, champion identity and previous actions.
    base = df[[c for c in f if not c.startswith("f_history_")]].fillna(0).to_numpy(dtype="f")
    scaled = StandardScaler().fit(base[tr]).transform(base).clip(-5,5)
    champs_onehot = pd.get_dummies(df.champion_id).reindex(columns=champs[:40],fill_value=0)
    x = np.column_stack([scaled, champs_onehot, np.ones(len(df))]).astype("f")
    x = np.vstack([x,np.zeros_like(x[:1])])
    seq = windows(df)
    net = Attention(x.shape[1], len(labels))
    net.fit(x, seq, y, tr)

    def predict(idx):
        neural = net.forward(x, seq[idx]).astype(float)
        return tree.predict_proba(matrix[idx]), neural / neural.sum(axis=1, keepdims=True)
    t,n = predict(val)
    weight = min(np.linspace(0,1,21),key=lambda a: log_loss(y[val],(1-a)*t+a*n,labels=range(len(labels))))
    freq = np.bincount(y[tr])/len(tr)
    temperature, strength = calibrated_weights((1-weight)*t + weight*n,y[val],freq)
    def adjust(p):
        return softmax(np.log(p.clip(1e-10))/temperature - strength*np.log(freq),axis=1)
    # Separate operating point for rare action detection. Do not present these as probabilities.
    from sklearn.metrics import f1_score
    def classify(p, power):
        return np.argmax(p / (freq**power),axis=1)
    balanced_power = max(np.linspace(0,1,11),key=lambda power:
        f1_score(y[val], classify(adjust((1-weight)*t+weight*n), power), average="macro"))
    limited = limited_power(adjust((1-weight)*t+weight*n), y[val], freq)
    t,n = predict(test)
    mix = (1-weight)*t+weight*n
    fitted = adjust(mix)
    def scores(p, power=0.):
        guess = classify(p, power)
        return dict(loss=float(log_loss(y[test],p,labels=range(len(labels)))),
                    accuracy=float((guess==y[test]).mean()),
                    macro_f1=float(f1_score(y[test],guess,average="macro")))
    def recalls(p, power=0.):
        guess = classify(p,power)
        return {str(label):round(float((guess[y[test]==c]==c).mean()),4)
                for c,label in enumerate(labels) if np.any(y[test]==c)}
    return dict(games=[int(df.match_id.iloc[g].nunique()) for g in (tr,val,test)],
                split="chronological" if "game_start" in df and df.game_start.notna().all() else "grouped",
                tree=scores(t), attention=scores(n), blend=scores(mix), attention_weight=float(weight),
                calibrated=scores(fitted), temperature=float(temperature), prior_strength=float(strength),
                limited_power=limited, limited=scores(fitted,limited),
                limited_recall=recalls(fitted,limited),
                limited_precision={str(label):round(float((y[test][classify(fitted,limited)==c]==c).mean()),4)
                                   if np.any(classify(fitted,limited)==c) else None
                                   for c,label in enumerate(labels)},
                balanced_power=float(balanced_power), balanced=scores(fitted,balanced_power),
                original_recall=recalls(t), balanced_recall=recalls(fitted,balanced_power),
                paired=benefits(y[test],t,fitted,df.match_id.iloc[test]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    print(json.dumps(experiment(pd.read_parquet(args.dataset)),indent=2))
