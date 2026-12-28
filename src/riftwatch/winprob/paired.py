"""A network that learns that taking something never lowers the taker's chance.

Swing credits every tower, dragon, Baron and other objective with the change it made in the
taker's chance to win, so a take the model scores as a loss shows a play that helped as one
that hurt. Nothing in plain training stops that: a Baron changes several inputs at once (one
more Baron, the buff, Baron no longer up and its respawn timer), and a network can learn a
small dip from any of them. Before wp5 about one Baron in ten and one tower in eleven went the
wrong way on games the model never saw.

``PairedMLP`` is scikit-learn's network with one more term in its training loss. Alongside the
moments it learns from, it is shown pairs of states from real takes in its training games: the
state just before each take and just after (``swing.event_states``), from both sides. Whenever
the side that should be ahead after the take isn't ahead by at least ``margin`` in the
network's log-odds, the shortfall is added to the loss (a hinge, weighted by ``weight``), so
training pushes those pairs the right way and leaves the rest alone. Everything else (Adam, the
weight penalty, the batches, how it predicts) is scikit-learn's own.

It's a penalty, not a proof: a pair the network never saw can still go the wrong way, so
``riftwatch winprob sanity`` keeps counting on test games.
"""

from __future__ import annotations

import numpy as np
from sklearn.neural_network import MLPClassifier


class PairedMLP(MLPClassifier):
    """MLPClassifier whose loss also counts take pairs scored the wrong way. Give it the pairs
    with ``set_pairs`` before training; they aren't pickled or copied with it."""

    def set_pairs(self, lo: np.ndarray, hi: np.ndarray, weight: float = 1.0, margin: float = 0.01,
                  batch: int = 512, seed: int = 0) -> PairedMLP:
        """``hi[i]`` should score at least ``margin`` above ``lo[i]`` (log-odds); ``batch``
        pairs are drawn for every batch of moments."""
        self._pairs = (np.asarray(lo), np.asarray(hi), float(weight), float(margin), int(batch),
                       np.random.default_rng(seed))
        return self

    def __getstate__(self):                 # copies and pickles leave the pairs behind
        state = dict(super().__getstate__())    # a copy: outside sklearn's modules it's the live __dict__
        state.pop("_pairs", None)
        return state

    def _layers(self, X: np.ndarray) -> list[np.ndarray]:
        """Each layer's values for ``X``, the last being the output's log-odds (before the
        logistic function)."""
        out = [X]
        for i in range(self.n_layers_ - 1):
            a = out[-1] @ self.coefs_[i] + self.intercepts_[i]
            if i != self.n_layers_ - 2:
                np.maximum(a, 0, out=a)
            out.append(a)
        return out

    def _backprop(self, X, y, sample_weight, activations, deltas, coef_grads, intercept_grads):
        loss, coef_grads, intercept_grads = super()._backprop(X, y, sample_weight, activations, deltas,
                                                              coef_grads, intercept_grads)
        pairs = getattr(self, "_pairs", None)
        if pairs is None or not pairs[2]:
            return loss, coef_grads, intercept_grads
        lo, hi, weight, margin, size, rng = pairs
        pick = rng.integers(0, len(lo), min(size, len(lo)))
        dtype = self.coefs_[0].dtype
        a_lo, a_hi = self._layers(lo[pick].astype(dtype, copy=False)), self._layers(hi[pick].astype(dtype, copy=False))
        gap = a_lo[-1][:, 0] - a_hi[-1][:, 0] + margin
        bad = gap > 0
        if not bad.any():
            return loss, coef_grads, intercept_grads
        loss += weight * float(gap[bad].sum()) / len(pick)
        step = np.full((int(bad.sum()), 1), weight / len(pick), dtype=dtype)
        for acts, sign in ((a_lo, 1.0), (a_hi, -1.0)):     # d loss / d log-odds: + for lo, - for hi
            acts = [a[bad] for a in acts]
            delta = sign * step
            for i in range(self.n_layers_ - 2, -1, -1):
                coef_grads[i] = coef_grads[i] + acts[i].T @ delta
                intercept_grads[i] = intercept_grads[i] + delta.sum(axis=0)
                if i:
                    delta = (delta @ self.coefs_[i].T) * (acts[i] > 0)
        return loss, coef_grads, intercept_grads
