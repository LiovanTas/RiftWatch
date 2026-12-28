"""Train, evaluate and load the win-probability network.

Data: every stored game with a timeline, at every whole minute, from both teams' sides (the
same moment seen from the other side is the same game with the label flipped, which teaches
the network that the game is symmetric). Label: whether that team won.

Model: a small multilayer perceptron (scikit-learn MLPClassifier, two hidden layers, ReLU,
stopped on held-out games) on standardised inputs, then calibration (a logistic curve on its
log-odds whose slope and offset change smoothly with the minute, so small changes still count
and the late game gets its own curve, or a regularized monotone spline from wp6) on separate games, so a "70%" means 70%. Games, not
rows, are split into train / calibration / test, so no minute of a test game was seen in
training. ``cross_validate`` tests every game once instead, for comparing versions.

Each candidate stops on held-out training games. Two-way cross-fitting on calibration
games selects the candidate and estimates paired differences with a game bootstrap.
Test games contribute only to reporting.

  * state -- the 29 inputs of the first model: gold, XP, kills, objectives, who's alive
  * + items and composition -- each team's finished items by what they give, and its
    champions by class and magic damage share
  * + champions -- which ten champions are playing (one input per champion per side, the
    network's first layer acting as a learned embedding), so it can learn that some
    champions win early and others late
  * stacked -- the game-state network with a regularised logistic layer on top for items,
    item-against-team matchups, classes and each champion's strength and scaling, and (from
    wp4) late-game momentum: how far the gold, XP, kill and tower gaps moved in the last few
    minutes, weighed in from minute 20 to 30. Inputs that stay the same all game let a network
    recognise each game and memorise who won (it does worse on new games); a linear layer
    can't, so it keeps only what holds across games.

The richer network is ten networks averaged (from wp4, each trained on a resample of the
training games, so they differ as models trained on other games would). How far they disagree
about a moment is its uncertainty (``WinModel.blue_members``), shown as a ± on big moments.
From wp5 each is also taught that a tower, dragon, Baron or other take can't lower the taker's
chance (``paired.PairedMLP``, on every take in its training games), and the logistic layer's
momentum weights for kills and towers can't be negative.

All of them are measured against a baseline that only knows the gold lead and the minute
(logistic regression). At prediction time both teams' sides are asked and averaged, so the
two probabilities always add up to one.
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from riftwatch.winprob.calibration import SmoothSpline, SplineCalibration
from riftwatch.winprob.state import (BASE_FEATURES, CLASSES, FULL_FEATURES, ITEM_FLAGS, MOMENTUM_FEATURES,
                                     RICH_FEATURES, VISION_FEATURES, Catalog, Replay)

DIRNAME = "winprob"
MODEL_FILE = "model.joblib"
METRICS_FILE = "metrics.json"
CV_FILE = "cv.json"
VERSION = "wp6"
LAYERS = (64, 32)
ALPHAS = (1e-4, 1e-3, 1e-2)         # weight penalties tried for each version
MAX_EPOCHS, PATIENCE = 40, 4
FEATURES = BASE_FEATURES            # kept for callers of the first version

# One game: per-minute player frames, the events the model reads, and each player's champion
# and purchases (from participant_builds).
GAME_SQL = """
    SELECT t.match_id,
           jsonb_path_query_array(t.raw, '$.info.frames[*].participantFrames'),
           jsonb_path_query_array(t.raw, '$.info.frames[*].events[*] ? (@.type == "CHAMPION_KILL"
               || @.type == "ELITE_MONSTER_KILL" || @.type == "BUILDING_KILL"
               || @.type == "DRAGON_SOUL_GIVEN" || @.type == "TURRET_PLATE_DESTROYED" || @.type == "WARD_PLACED"
               || @.type == "WARD_KILL" || @.type == "GAME_END")'),
           (SELECT jsonb_agg(jsonb_build_array(b.participant_id, b.champion_id, b.purchases, b.purchase_s, b.position))
              FROM participant_builds b WHERE b.match_id = t.match_id)
      FROM match_timelines t"""


def players(rows) -> tuple[dict[int, int], dict[int, list[tuple[int, int]]]]:
    """(participant -> champion, participant -> [(second, item)]) from GAME_SQL's last column."""
    champions, purchases = {}, {}
    for pid, champ, items, seconds, *_ in rows or []:
        champions[int(pid)] = int(champ)
        purchases[int(pid)] = list(zip(seconds or [], items or [], strict=False))
    return champions, purchases


def positions(rows) -> dict[int, str]:
    """participant -> position (TOP ... UTILITY) from GAME_SQL's last column."""
    return {int(r[0]): r[4] for r in rows or [] if len(r) > 4 and r[4]}


def build_catalog(conn, gd, log=print) -> Catalog:
    """Items and champions as the model reads them: every finished item's flags (Data Dragon),
    every champion's class (Data Dragon) and magic damage share (stored games), and the items
    each champion builds most."""
    cat = Catalog()
    for item in gd.items.values():
        if item.is_legendary:
            cat.items[item.id] = Catalog.item_flags(item.tags, item.text, item.name)
            cat.item_names[item.id] = item.name
    started = time.monotonic()
    shares = {c: (m / t if t else 0.4) for c, m, t in conn.execute(
        """SELECT (p->>'championId')::int, sum((p->>'magicDamageDealtToChampions')::bigint),
                  sum((p->>'totalDamageDealtToChampions')::bigint)
             FROM matches m, jsonb_array_elements(m.raw->'info'->'participants') p
            WHERE m.queue_id IN (420, 440) GROUP BY 1""")}
    log(f"  champion damage types from stored games ({time.monotonic() - started:.0f}s)")
    for cid, champ in gd.champions.items():
        cat.champions[cid] = ((champ.tags or ["Fighter"])[0], round(float(shares.get(cid, 0.4)), 3))
    for cid in shares:
        cat.champions.setdefault(cid, ("Fighter", round(float(shares[cid]), 3)))
    cat.index = {cid: i for i, cid in enumerate(sorted(cat.champions))}
    counts: dict[int, Counter] = defaultdict(Counter)
    for champ, items in conn.execute("SELECT champion_id, purchases FROM participant_builds "
                                     "WHERE queue_id IN (420, 440) AND NOT remake"):
        counts[champ].update({i for i in items or [] if i in cat.items})
    cat.popular = {c: [i for i, _ in n.most_common(8)] for c, n in counts.items()}
    return cat


# Takes the network is taught can't lower the taker's chance (``paired.PairedMLP``). Kills
# aren't among them: they never went the wrong way, and there are three times as many.
PAIR_KINDS = ("tower", "inhibitor", "Dragon", "Elder", "Baron", "Herald", "Voidgrubs")


def take_pairs(replay: Replay) -> tuple[list, list, list[int], list[int]]:
    """For every structure and objective taken in a game, the state just before and just after
    (as Swing scores it), from each side, ordered so the second should score higher: the
    taker's after above its before, the other side's before above its after. Returns (lower
    rows, higher rows, kind index into ``PAIR_KINDS``, the side whose view it is)."""
    from riftwatch.winprob.sanity import kind_of
    from riftwatch.winprob.swing import event_states

    lo, hi, kinds, sides = [], [], [], []
    for i, e in enumerate(replay.events):
        k = kind_of(e)
        if k is None or k[0] not in PAIR_KINDS:
            continue
        kind, taker = k
        before, after = event_states(replay, i)
        for side, b, a in ((100, before[0], after[0]), (200, before[1], after[1])):
            first, second = (b, a) if side == taker else (a, b)
            lo.append([first.get(f, 0.0) for f in FULL_FEATURES])
            hi.append([second.get(f, 0.0) for f in FULL_FEATURES])
            kinds.append(PAIR_KINDS.index(kind))
            sides.append(side)
    return lo, hi, kinds, sides


def load_dataset(conn, catalog: Catalog, limit: int | None = None, log=print,
                 pairs: bool = True) -> dict[str, np.ndarray]:
    """Every stored game with a timeline at every minute from both sides: inputs (all of
    FULL_FEATURES), labels, game index, minute and each side's champions; ``match_ids[g]`` is
    game ``g``'s match. With ``pairs``, also every take's before and after states
    (``take_pairs``): ``pair_lo``, ``pair_hi``, ``pair_games``, ``pair_kind`` and the viewing
    side's champions (``pair_own``, ``pair_enemy``)."""
    sql = GAME_SQL + """ JOIN matches m USING (match_id)
         WHERE m.queue_id IN (420, 440) ORDER BY match_id""" + (f" LIMIT {int(limit)}" if limit else "")
    xs, ys, games, minutes, own, enemy, match_ids = [], [], [], [], [], [], []
    p_lo, p_hi, p_games, p_kind, p_own, p_enemy = [], [], [], [], [], []
    started = time.monotonic()
    with conn.transaction(), conn.cursor(name="winprob_dataset") as cur:   # server-side, streamed
        cur.itersize = 200
        cur.execute(sql)
        for g, (match_id, frames, events, rows) in enumerate(cur):
            match_ids.append(match_id)                    # game index g -> its match
            champions, purchases = players(rows)
            replay = Replay(frames, events, champions, purchases, catalog, positions(rows))
            if replay.winner not in (100, 200) or len(frames) < 6:
                continue
            for m in range(1, len(frames)):               # every whole minute, both sides
                for team, state in zip((100, 200), replay.pair(m * 60_000), strict=True):
                    xs.append([state[k] for k in FULL_FEATURES])
                    ys.append(float(replay.winner == team))
                    games.append(g)
                    minutes.append(state["minute"])
                    own.append(state["_own"])
                    enemy.append(state["_enemy"])
            if pairs:
                lo, hi, kinds, sides = take_pairs(replay)
                if kinds:
                    team = {t: [champions.get(p, 0) for p in (range(1, 6) if t == 100 else range(6, 11))]
                            for t in (100, 200)}
                    p_lo.append(np.asarray(lo, dtype=np.float32))
                    p_hi.append(np.asarray(hi, dtype=np.float32))
                    p_games += [g] * len(kinds)
                    p_kind += kinds
                    p_own += [team[s] for s in sides]
                    p_enemy += [team[300 - s] for s in sides]
            if g and g % 1000 == 0:
                log(f"  {g:,} games read ({time.monotonic() - started:.0f}s)")
    out = {"X": np.asarray(xs, dtype=np.float32), "y": np.asarray(ys, dtype=np.float32),
           "games": np.asarray(games), "minutes": np.asarray(minutes, dtype=np.float32),
           "own": np.asarray(own, dtype=np.int16), "enemy": np.asarray(enemy, dtype=np.int16),
           "match_ids": np.asarray(match_ids, dtype=str)}
    if pairs:
        width = len(FULL_FEATURES)
        out.update({"pair_lo": np.concatenate(p_lo) if p_lo else np.zeros((0, width), np.float32),
                    "pair_hi": np.concatenate(p_hi) if p_hi else np.zeros((0, width), np.float32),
                    "pair_games": np.asarray(p_games, dtype=np.int64), "pair_kind": np.asarray(p_kind, dtype=np.int8),
                    "pair_own": np.asarray(p_own, dtype=np.int16).reshape(-1, 5),
                    "pair_enemy": np.asarray(p_enemy, dtype=np.int16).reshape(-1, 5)})
    return out


def _fit(design_train, y_train, design_val, y_val, layers, alpha, log=print, seed: int = 7,
         pairs=None, pair_weight: float = 0.0):
    """Train a network one epoch at a time and keep the epoch with the lowest log loss on
    validation *games*. scikit-learn's own early stopping holds out random rows, which come
    from the same games as the training rows: a network that memorises each game's outcome
    from its champions and items looks fine there and fails on new games. With ``pairs``
    (lower, higher network inputs) and a ``pair_weight``, a take scored the wrong way adds to
    the loss (``paired.PairedMLP``)."""
    import copy

    from sklearn.metrics import log_loss
    from sklearn.neural_network import MLPClassifier

    kwargs = dict(hidden_layer_sizes=layers, activation="relu", alpha=alpha, batch_size=1024,
                  learning_rate_init=1e-3, random_state=seed)
    if pairs is not None and pair_weight:
        from riftwatch.winprob.paired import PairedMLP

        net = PairedMLP(**kwargs).set_pairs(*pairs, weight=pair_weight, margin=PAIR_MARGIN, batch=PAIR_BATCH,
                                            seed=seed)
    else:
        net = MLPClassifier(**kwargs)
    best, best_loss, bad, epochs = None, float("inf"), 0, 0
    for epoch in range(MAX_EPOCHS):
        net.partial_fit(design_train, y_train, classes=np.array([0.0, 1.0]))
        loss = float(log_loss(y_val, net.predict_proba(design_val)[:, 1], labels=[0, 1]))
        if loss < best_loss - 1e-4:
            best, best_loss, bad, epochs = copy.deepcopy(net), loss, 0, epoch + 1
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    return best, best_loss, epochs


class Platt:
    """Calibration by a logistic curve on the network's log-odds: smooth and always
    increasing. Isotonic regression calibrates as well on average but is a staircase, so a
    small change in the state (a finished item, a ward of gold) can land on a flat step and
    move the chance by exactly nothing -- and Swing is made of small changes.

    Every calibration here takes the minute and a group (rank, region) and ignores what it
    doesn't use, so they can be swapped and compared."""

    reads_minute = False

    def fit(self, raw: np.ndarray, y: np.ndarray, minute=None, group=None) -> Platt:
        from sklearn.linear_model import LogisticRegression

        self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(raw).reshape(-1, 1), y)
        return self

    def predict(self, raw: np.ndarray, minute=None, group=None) -> np.ndarray:
        return self.lr.predict_proba(_logit(np.asarray(raw)).reshape(-1, 1))[:, 1]


# Minutes where the calibration's slope and offset may bend. The bends at 2 and 5 (from wp4)
# let the opening minutes have their own curve: with the first bend at 10, the model's read
# of the draft at minute 1 was overconfident enough to score worse than a coin flip there
# (log loss 0.6957 against 0.6931); with them, 0.6916, at no cost later.
KNOTS = (2.0, 5.0, 10.0, 20.0, 30.0)
WP3_KNOTS = (10.0, 20.0, 30.0)      # what calibrators saved before wp4 were fitted with
LAST_MINUTE = 45.0                  # beyond it the curve stays as it is at 45 (few games last longer)


def _phase(minute, knots=KNOTS) -> np.ndarray:
    m = np.clip(np.asarray(minute, dtype=np.float64), 0.0, LAST_MINUTE)
    return np.column_stack([np.maximum(0.0, m - k) / 10 for k in knots])


class PhasePlatt(Platt):
    """Platt scaling whose slope and offset change with the minute, piecewise linearly with
    bends at ``KNOTS`` (2, 5, 10, 20 and 30 minutes), so the curve moves smoothly with the
    clock and Swing's drift stays continuous. One curve for the whole game overrated leads
    late (calibration error 0.025 after 30 minutes against 0.011 overall), and the draft at
    the start. If the fitted slope isn't positive at every minute (a higher network output
    must always mean a higher chance), it falls back to one curve. Each calibrator keeps the
    bends it was fitted with, so a saved model reads the same after ``KNOTS`` changes."""

    reads_minute = True

    @property
    def _knots(self) -> tuple[float, ...]:
        return getattr(self, "knots", WP3_KNOTS)

    def _design(self, raw, minute, group=None):
        z = _logit(np.asarray(raw))
        h = _phase(minute, self._knots)
        return np.column_stack([z, z[:, None] * h, h])

    def _slopes_positive(self) -> bool:
        w = self.lr.coef_[0]
        grid = _phase(np.arange(0.0, LAST_MINUTE + 1), self._knots)
        return bool((w[0] + grid @ w[1:1 + len(self._knots)] > 0).all())

    def fit(self, raw, y, minute=None, group=None) -> PhasePlatt:
        from sklearn.linear_model import LogisticRegression

        self.knots = tuple(KNOTS)
        self.lr = LogisticRegression(C=1e4, max_iter=2000).fit(self._design(raw, minute, group), y)
        self.fallback = None if self._slopes_positive() else Platt().fit(raw, y)
        return self

    def predict(self, raw, minute=None, group=None) -> np.ndarray:
        if self.fallback is not None:
            return self.fallback.predict(raw)
        return self.lr.predict_proba(self._design(raw, minute, group))[:, 1]


class GroupPhasePlatt(PhasePlatt):
    """PhasePlatt with its own offset and slope for each group (rank or region), to test
    whether calibration should depend on them. Groups seen only once in a while (under 500
    rows) share the reference curve."""

    def _design(self, raw, minute, group=None):
        base = super()._design(raw, minute)
        g = (np.asarray(group)[:, None] == self.groups_[None, :]).astype(np.float64)
        return np.column_stack([base, g, g * base[:, :1]])

    def fit(self, raw, y, minute=None, group=None) -> GroupPhasePlatt:
        names, counts = np.unique(np.asarray(group), return_counts=True)
        common = names[counts >= 500]
        self.groups_ = common[1:] if len(common) else common            # the first is the reference
        return super().fit(raw, y, minute, group)


class Beta(Platt):
    """Beta calibration (Kull, Silva Filho and Flach, 2017): a logistic curve on log p and
    log(1 - p) separately, so the two tails can be stretched differently; it's Platt when the
    two weights are equal. Falls back to Platt if a weight comes out negative (the curve would
    stop increasing)."""

    def _design(self, raw):
        p = np.clip(np.asarray(raw, dtype=np.float64), 1e-6, 1 - 1e-6)
        return np.column_stack([np.log(p), -np.log(1 - p)])

    def fit(self, raw, y, minute=None, group=None) -> Beta:
        from sklearn.linear_model import LogisticRegression

        self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(self._design(raw), y)
        self.fallback = None if (self.lr.coef_[0] >= 0).all() else Platt().fit(raw, y)
        return self

    def predict(self, raw, minute=None, group=None) -> np.ndarray:
        if self.fallback is not None:
            return self.fallback.predict(raw)
        return self.lr.predict_proba(self._design(raw))[:, 1]


# Calibrations compared by cross-validation (``cross_validate``); the ones that need a group
# can't be used live (the model isn't told a game's rank), only tested. On 19,333 games, each
# tested once, the clock-aware one halved the error after 30 minutes (0.0104 to 0.0053) at the
# same log loss; beta changed nothing; one curve per rank lost 0.0006 log loss (outside noise:
# with ~250 calibration games a rank it fits noise), one per region gained nothing.
CALIBRATIONS = {"platt": Platt, "beta": Beta, "phase": PhasePlatt, "spline": SplineCalibration}
GROUP_CALIBRATIONS = {"phase_rank": GroupPhasePlatt, "phase_region": GroupPhasePlatt}
CALIBRATOR = PhasePlatt         # default for small samples and fallback on failed fits


def _held_out_losses(raw: np.ndarray, y: np.ndarray, games: np.ndarray, minute: np.ndarray | None = None,
                     calibrator=None) -> tuple[np.ndarray, np.ndarray]:
    """Per-game log loss (summed over its moments) and moment counts on the held-out games,
    with each half of the games calibrated on the other half: how good a version is once
    calibrated, on games neither its training nor its calibration saw."""
    make = calibrator or CALIBRATOR
    ids, inv = np.unique(games, return_inverse=True)
    fold = (inv % 2).astype(bool)
    out = np.empty_like(raw)
    for a, b in ((fold, ~fold), (~fold, fold)):
        cal = make().fit(raw[a], y[a], None if minute is None else minute[a])
        out[b] = cal.predict(raw[b], None if minute is None else minute[b])
    p = np.clip(out, 0.001, 0.999)
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return np.bincount(inv, loss), np.bincount(inv)


def _choose_calibration(raw, y, games, minutes, forced=None):
    """Compare out-of-fold log loss only on calibration games. Never consult test labels."""
    methods = [forced or CALIBRATOR]
    if forced is None and np.unique(games).size >= 1000:
        methods.extend((SplineCalibration, SmoothSpline))
    losses = {}
    candidates = []
    for method in methods:
        try:
            held = _held_out_losses(raw, y, games, minutes, method)
            candidate = method().fit(raw, y, minutes)
        except RuntimeError:
            if forced is not None or method not in (SplineCalibration, SmoothSpline):
                raise
            continue
        loss = float(held[0].sum() / held[1].sum())
        losses[method.__name__] = loss
        candidates.append((loss, candidate, held))
    _, curve, held = min(candidates, key=lambda item: item[0])
    return curve, held, losses


def _paired(base: tuple, other: tuple, seed: int = 0) -> dict:
    """How much ``other`` beats ``base`` in log loss per moment, with a 95% interval from
    resampling games."""
    diff, n = base[0] - other[0], base[1]
    rng = np.random.default_rng(seed)
    boots = [diff[i].sum() / n[i].sum() for i in (rng.integers(0, len(diff), len(diff)) for _ in range(1000))]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"improvement": round(float(diff.sum() / n.sum()), 4), "low": round(float(lo), 4), "high": round(float(hi), 4)}


def _split(games: np.ndarray, seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ids = np.unique(games)
    rng.shuffle(ids)
    n = len(ids)
    train_ids, cal_ids = set(ids[: int(0.7 * n)]), set(ids[int(0.7 * n): int(0.85 * n)])
    train = np.isin(games, list(train_ids))
    cal = np.isin(games, list(cal_ids))
    return train, cal, ~(train | cal)


def _ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo)
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def _calibration(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict]:
    """For each band of predicted chance, how often that team actually won."""
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo)
        if m.sum() >= 50:
            out.append({"predicted": round(float(p[m].mean()), 3), "actual": round(float(y[m].mean()), 3),
                        "rows": int(m.sum())})
    return out


def _one_hot(own: np.ndarray, enemy: np.ndarray, index: dict[int, int]):
    """One column per champion on each side: the network's first layer on these is a learned
    embedding of each champion, added up over the team."""
    from scipy import sparse

    n, k = len(own), len(index)
    size = max(max(index, default=0), int(own.max(initial=0)), int(enemy.max(initial=0))) + 1
    lookup = np.full(size, -1)
    for cid, col in index.items():
        lookup[cid] = col
    rows = np.repeat(np.arange(n), own.shape[1] if own.ndim == 2 else 5)
    out = None
    for cols, offset in ((lookup[own].ravel(), 0), (lookup[enemy].ravel(), k)):
        keep = cols >= 0
        part = sparse.csr_matrix((np.ones(int(keep.sum()), dtype=np.float32), (rows[keep], cols[keep] + offset)),
                                 shape=(n, 2 * k))
        out = part if out is None else out + part
    return out


CONTEXT_SCALE = 10.0     # the network's logit is scaled up so the layer's penalty barely touches it
CONTEXT_C = (0.003, 0.03, 0.3)
# Champion columns are scaled down before the layer's penalty, which penalises them harder
# than the item and class terms: there are ~170 of them per side and drafts are noisy.
CHAMPION_SCALES = (0.1, 0.3, 1.0)


MOMENTUM_FROM, MOMENTUM_FULL = 20.0, 30.0   # momentum weighs in from 0 at minute 20 to fully at 30


def context_names(index: dict[int, int], momentum: bool = False) -> list[str]:
    """Names of the context layer's inputs, for reading its weights."""
    names = [f"{f}_diff" for f in ITEM_FLAGS]
    names += ["armor vs physical", "magic resist vs magic", "armor pen vs armor", "magic pen vs magic resist",
              "anti-heal vs lifesteal"]
    names += [f"{c.lower()}s_diff" for c in CLASSES] + [f"{c.lower()}s_diff x minute" for c in CLASSES]
    if momentum:
        names += [f"{m} (late)" for m in MOMENTUM_FEATURES]
    by_col = {col: cid for cid, col in index.items()}
    names += [f"champion {by_col[i]}" for i in range(len(index))]
    names += [f"champion {by_col[i]} x minute" for i in range(len(index))]
    return names


def context_matrix(X: np.ndarray, own: np.ndarray, enemy: np.ndarray, features: tuple[str, ...],
                   index: dict[int, int], logit: np.ndarray, champion_scale: float = 1.0):
    """What the context layer reads beside the network's logit: item differences by what they
    give, item-against-team matchups (armor against physical damage, magic resist against
    magic, penetration against resistances, anti-heal against lifesteal), class differences
    and how they change with the minute, and each champion's own strength and scaling (+1 on
    one's own side, -1 on the enemy's, so the layer is the same seen from either side)."""
    from scipy import sparse

    col = {f: i for i, f in enumerate(features)}

    def f(name):
        return X[:, col[name]].astype(np.float64)
    minute = f("minute") / 30
    parts = [f(f"{flag}_own") - f(f"{flag}_enemy") for flag in ITEM_FLAGS]
    ms_own, ms_enemy = f("magic_share_own"), f("magic_share_enemy")
    parts += [f("armor_own") * (1 - ms_enemy) - f("armor_enemy") * (1 - ms_own),
              f("mr_own") * ms_enemy - f("mr_enemy") * ms_own,
              f("armor_pen_own") * f("armor_enemy") - f("armor_pen_enemy") * f("armor_own"),
              f("magic_pen_own") * f("mr_enemy") - f("magic_pen_enemy") * f("mr_own"),
              f("anti_heal_own") * f("sustain_enemy") - f("anti_heal_enemy") * f("sustain_own")]
    classes = [f(f"{c.lower()}s_own") - f(f"{c.lower()}s_enemy") for c in CLASSES]
    parts += classes + [c * minute for c in classes]
    if "gold_moved" in col:                 # late-game momentum (models from wp4 on)
        late = np.clip((f("minute") - MOMENTUM_FROM) / (MOMENTUM_FULL - MOMENTUM_FROM), 0.0, 1.0)
        parts += [f(m) * late for m in MOMENTUM_FEATURES]
    dense = sparse.csr_matrix(np.column_stack([CONTEXT_SCALE * logit, *parts]))
    hot = _one_hot(own, enemy, index)
    k = len(index)
    diff = (hot[:, :k] - hot[:, k:]) * champion_scale
    return sparse.hstack([dense, diff, diff.multiply(minute[:, None])], format="csr")


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class EnsembleNet:
    """Several networks trained alike from different random starts (from wp4, all but the first
    on a resample of the training games), their chances averaged. Each one alone is stopped
    after an epoch or two (later epochs start memorising games), so their individual quirks
    differ; the average is smoother and a little better calibrated, which matters for Swing,
    built as it is from small differences between states. Their spread is the model's
    uncertainty about a moment."""

    def __init__(self, members: list) -> None:
        self.members = members

    def predict_proba(self, X) -> np.ndarray:
        return np.mean([m.predict_proba(X) for m in self.members], axis=0)

    @property
    def n_iter_(self) -> int:
        return max(getattr(m, "n_iter_", 0) for m in self.members)


class WinModel:
    """The fitted network with its scaler, calibration, the inputs it reads and (for the
    item- and champion-aware versions) the catalog it reads them with."""

    def __init__(self, scaler, network, calibrator, features=BASE_FEATURES, catalog: Catalog | None = None,
                 identity: bool = False) -> None:
        self.scaler, self.network, self.calibrator = scaler, network, calibrator
        self.features, self.catalog, self.identity = tuple(features), catalog, identity
        self.version = VERSION

    # Models saved before these attributes existed read only the first 29 inputs.
    def _features(self) -> tuple[str, ...]:
        return getattr(self, "features", BASE_FEATURES)

    @property
    def reads_items(self) -> bool:
        return getattr(self, "catalog", None) is not None and "items_own" in self._features()

    def design(self, X: np.ndarray, own: np.ndarray | None = None, enemy: np.ndarray | None = None):
        """Network inputs: the scaled features, then (with champions) one column per champion
        on each side."""
        Z = self.scaler.transform(X)
        if not getattr(self, "identity", False):
            return Z
        from scipy import sparse

        return sparse.hstack([sparse.csr_matrix(Z), _one_hot(own, enemy, self.catalog.index)], format="csr")

    def raw(self, X: np.ndarray, own=None, enemy=None) -> np.ndarray:
        layer = getattr(self, "context", None)
        if layer is None:
            return self.network.predict_proba(self.design(X, own, enemy))[:, 1]
        # The game-state network on its own inputs, then the context layer on top.
        base = [self.features.index(f) for f in getattr(self, "state_features", BASE_FEATURES)]
        p = self.network.predict_proba(self.scaler.transform(X[:, base]))[:, 1]
        Z = context_matrix(X, own, enemy, self.features, self.catalog.index, _logit(p),
                           getattr(self, "champion_scale", 1.0))
        return layer.predict_proba(Z)[:, 1]

    def predict(self, X: np.ndarray, own=None, enemy=None) -> np.ndarray:
        raw = self.raw(X, own, enemy)
        if getattr(self.calibrator, "reads_minute", False):        # a calibration that changes with the clock
            return np.clip(self.calibrator.predict(raw, X[:, self._features().index("minute")]), 0.001, 0.999)
        return np.clip(self.calibrator.predict(raw), 0.001, 0.999)

    def _arrays(self, states: list[dict]):
        feats = self._features()
        X = np.asarray([[s.get(k, 0.0) for k in feats] for s in states], dtype=np.float32)
        if not (getattr(self, "identity", False) or getattr(self, "context", None) is not None):
            return X, None, None
        own = np.asarray([s.get("_own") or [0] * 5 for s in states], dtype=np.int16)
        enemy = np.asarray([s.get("_enemy") or [0] * 5 for s in states], dtype=np.int16)
        return X, own, enemy

    def blue(self, blue_states: list[dict], red_states: list[dict]) -> np.ndarray:
        """Blue's win probability for paired states (the same moments from each side)."""
        if not blue_states:
            return np.zeros(0)
        return (self.predict(*self._arrays(blue_states)) + 1 - self.predict(*self._arrays(red_states))) / 2

    def raw_members(self, X: np.ndarray, own=None, enemy=None) -> np.ndarray:
        """``raw`` from each of the averaged networks on its own (one row each), through the
        same context layer; a single network gives one row."""
        members = getattr(self.network, "members", None)
        if not members:
            return self.raw(X, own, enemy)[None, :]
        layer = getattr(self, "context", None)
        if layer is None:
            design = self.design(X, own, enemy)
            return np.array([m.predict_proba(design)[:, 1] for m in members])
        base = [self.features.index(f) for f in getattr(self, "state_features", BASE_FEATURES)]
        Z = self.scaler.transform(X[:, base])
        return np.array([layer.predict_proba(context_matrix(X, own, enemy, self.features, self.catalog.index,
                                                            _logit(m.predict_proba(Z)[:, 1]),
                                                            getattr(self, "champion_scale", 1.0)))[:, 1]
                         for m in members])

    def blue_members(self, blue_states: list[dict], red_states: list[dict]) -> np.ndarray:
        """Blue's win probability by each averaged network (members x states), calibrated the
        same way: how far they disagree is how uncertain the model is about a moment."""
        if not blue_states:
            return np.zeros((1, 0))

        def calibrated(states):
            X, own, enemy = self._arrays(states)
            raws = self.raw_members(X, own, enemy)
            if getattr(self.calibrator, "reads_minute", False):
                minute = X[:, self._features().index("minute")]
                return np.clip([self.calibrator.predict(r, minute) for r in raws], 0.001, 0.999)
            return np.clip([self.calibrator.predict(r) for r in raws], 0.001, 0.999)
        return (calibrated(blue_states) + 1 - calibrated(red_states)) / 2


# The richer network's inputs: the richer state without vision and Atakhan. Vision added
# nothing measurable (0.4977 log loss before it, 0.4976 after) and the network fitted its noise:
# three more wards lowered a team's chance 17.5% of the time, a control ward 30%. Atakhan is
# gone since the 2026 season: its only 8 kills in the stored games are from patch 15.24, and
# every one lowered the taker's chance (by 20 points on average). Other input sets, for
# cross-validation.
DROPPED = VISION_FEATURES + ("atakhan_own", "atakhan_enemy")
PLUS_FEATURES = tuple(f for f in RICH_FEATURES if f not in DROPPED)
INPUT_SETS = {"rich": RICH_FEATURES, "plus": PLUS_FEATURES,
              "plus_tower_tiers": tuple(f for f in PLUS_FEATURES if f not in ("towers_own", "towers_enemy"))}

VARIANTS = (("state", BASE_FEATURES, False), ("state_plus", PLUS_FEATURES, False),
            ("items", FULL_FEATURES, False), ("champions", FULL_FEATURES, True),
            ("stacked", FULL_FEATURES, True), ("stacked_plus", FULL_FEATURES, True))
VARIANT_NAMES = {"state": "Game state (gold, kills, objectives, who's alive)",
                 "state_plus": "Richer game state (tower tiers, plates, power spikes, unspent gold, death timers, "
                               "objectives up, lane gaps), 10 networks on resampled games averaged",
                 "items": "+ items and team composition, in the network",
                 "champions": "+ which champions are playing, in the network",
                 "stacked": "Game state network + a logistic layer for items, composition and champions",
                 "stacked_plus": "Richer game state networks + the logistic layer"}
STACK_ON = {"stacked": "state", "stacked_plus": "state_plus"}   # "stacked_plus:x" stacks on "state_plus:x"
ENSEMBLE = {"state_plus": 10}           # networks averaged for these versions
BAGGED = True                           # all but the first trained on a resample of the training games
# Networks taught that a take can't lower the taker's chance (from wp5; ``paired.PairedMLP``),
# by exact name. Each take in the training games that the network scores the wrong way, or the
# right way by less than PAIR_MARGIN in log-odds, adds weight x the shortfall to the loss. A
# version named with FREE ("state_plus:free", "stacked_plus:free") is trained without wp5's
# rules for takes (no pairs, and its logistic layer's momentum weights may go negative), to
# measure what they cost or gain.
FREE = ":free"
PAIR_WEIGHTS = {"state_plus": 1.0}
PAIR_MARGIN = 0.01
PAIR_BATCH = 1024                       # takes drawn for every batch of 1,024 moments


def _takes_wrong_way(model: WinModel, data: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, float]:
    """Of the take pairs in ``mask``, the share a version scores the wrong way (the state that
    should be higher isn't), each side's view on its own, overall and by kind."""
    lo, hi = (_inputs(model, data[k][mask]) for k in ("pair_lo", "pair_hi"))
    own, enemy = data["pair_own"][mask], data["pair_enemy"][mask]
    wrong = model.raw(hi, own, enemy) < model.raw(lo, own, enemy)
    kinds = data["pair_kind"][mask]
    out = {"all": round(float(wrong.mean()), 4)} if len(wrong) else {}
    for i, kind in enumerate(PAIR_KINDS):
        if (kinds == i).sum() >= 20:
            out[kind] = round(float(wrong[kinds == i].mean()), 4)
    return out


def _resample(games: np.ndarray, seed: int) -> np.ndarray:
    """Row indices of a bootstrap resample of ``games``' games (whole games, drawn with
    replacement), so a network trained on them sees what one trained on other games would."""
    ids, pos = np.unique(games, return_inverse=True)
    counts = np.bincount(np.random.default_rng(seed).integers(0, len(ids), len(ids)), minlength=len(ids))
    return np.repeat(np.arange(len(games)), counts[pos])


def train(data: dict[str, np.ndarray], catalog: Catalog | None = None, log=print,
          layers: tuple[int, ...] = LAYERS, variants=VARIANTS, split=None, calibrator=None,
          keep_models: bool = False, seed: int = 7):
    """Train each version on the same split, keep the best on the calibration games, and
    report every version and the baseline on the test games. ``split`` gives the (train,
    calibration, test) row masks (games split 70/15/15 by default); ``calibrator`` the
    optional fixed calibration class (otherwise chosen by game-level cross-fitting). With ``keep_models`` it also returns every
    version it trained, by name. ``seed`` starts the networks' random draws (another seed
    shows how much a result is down to one training)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    from sklearn.preprocessing import StandardScaler

    X_all, y, games, minutes = data["X"], data["y"], data["games"], data["minutes"]
    own, enemy = data.get("own"), data.get("enemy")
    full = X_all.shape[1] == len(FULL_FEATURES)
    calibration_losses = {}
    train_m, cal_m, test_m = split if split is not None else _split(games)
    # A tenth of the training games, held out to stop each network and pick its penalty.
    rng = np.random.default_rng(11)
    train_ids = np.unique(games[train_m])
    val_ids = rng.choice(train_ids, max(1, len(train_ids) // 10), replace=False)
    val_m = train_m & np.isin(games, val_ids)
    fit_m = train_m & ~val_m
    yt, mt = y[test_m], minutes[test_m]

    def scores(p, mask=slice(None)):
        return {"log_loss": round(float(log_loss(yt[mask], p[mask], labels=[0, 1])), 4),
                "brier": round(float(brier_score_loss(yt[mask], p[mask])), 4),
                "auc": round(float(roc_auc_score(yt[mask], p[mask])), 4) if len(set(yt[mask])) > 1 else None}

    spans = ((0, 2), (0, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 99))

    def span_mask(lo, hi):
        return (mt >= lo) & (mt < hi)

    # Cross-fit the calibrator on calibration games only. Test labels must never
    # influence model selection, even indirectly through calibration.
    if len(np.unique(games[cal_m])) < 2:
        raise ValueError("Cross-fitting needs at least two calibration games")
    if (np.isin(games[test_m], games[train_m | cal_m]).any()
            or np.isin(games[cal_m], games[train_m]).any()):
        raise ValueError("Training, calibration and test games must be disjoint")
    # Takes in the training games (for the networks taught that a take can't hurt the taker)
    # and in the validation games (to count how often each version still gets one wrong).
    has_pairs = full and len(data.get("pair_lo", ())) > 0
    if has_pairs:
        pair_fit_m = np.isin(data["pair_games"], np.unique(games[fit_m]))
        pair_val_m = np.isin(data["pair_games"], np.unique(games[val_m]))
        pair_test_m = np.isin(data["pair_games"], np.unique(games[test_m]))
    results, models, held = [], {}, {}
    for name, feats, identity in variants:
        if (feats is not BASE_FEATURES and not full) or (identity and (catalog is None or own is None)):
            continue
        base_name = name.split(":")[0]
        if base_name in STACK_ON:
            under = STACK_ON[base_name] + name[len(base_name):]
            if under not in models:
                continue
            started = time.monotonic()
            model, layer_c, val_loss = _stack(models[under][0], X_all, own, enemy, y, fit_m, val_m, catalog, log,
                                              rising=not name.endswith(FREE))
            raw_cal = model.raw(X_all[cal_m], own[cal_m], enemy[cal_m])
            model.calibrator, held[name], calibration_losses[name] = _choose_calibration(
                raw_cal, y[cal_m], games[cal_m], minutes[cal_m], calibrator)
            p_cal = model.predict(X_all[cal_m], own[cal_m], enemy[cal_m])
            p_test = model.predict(X_all[test_m], own[test_m], enemy[test_m])
            fit_s = time.monotonic() - started
            res = {"name": name, "label": VARIANT_NAMES.get(name, name),
                   "inputs": len(model.state_features) + model.context.coef_.shape[1] - 1,
                   **scores(p_test), "ece": round(_ece(p_test, yt), 4),
                   "calibration_games_log_loss": round(float(log_loss(y[cal_m], p_cal, labels=[0, 1])), 4),
                   "epochs": models[under][2], "alpha": layer_c, "validation_games_log_loss": round(val_loss, 4),
                   "selection_log_loss": round(float(held[name][0].sum() / held[name][1].sum()), 4),
                   "fit_seconds": round(fit_s, 1),
                   "by_minute": {f"{lo}-{hi if hi < 99 else ''}": scores(p_test, span_mask(lo, hi))["auc"]
                                 for lo, hi in spans if span_mask(lo, hi).sum() > 200}}
            if has_pairs:
                res["takes_wrong_way"] = _takes_wrong_way(model, data, pair_val_m)
            log(f"  {name:<10} log loss {res['log_loss']:.4f}  AUC {res['auc']:.3f}  ({fit_s:.0f}s, {layer_c})"
                + (f", takes wrong way {res['takes_wrong_way'].get('all', 0):.1%}" if has_pairs else ""))
            results.append(res)
            models[name] = (model, p_test, models[under][2])
            continue
        X = X_all[:, [FULL_FEATURES.index(f) for f in feats]] if full else X_all
        scaler = StandardScaler().fit(X[fit_m])
        model = WinModel(scaler, None, None, feats, catalog if feats is not BASE_FEATURES else None, identity)

        def sub(m):
            return X[m], (own[m] if own is not None else None), (enemy[m] if enemy is not None else None)
        started = time.monotonic()
        d_fit, d_val = model.design(*sub(fit_m)), model.design(*sub(val_m))
        weight = PAIR_WEIGHTS.get(name, 0.0) if has_pairs and not identity else 0.0
        pair_fit = None
        if weight:
            cols = [FULL_FEATURES.index(f) for f in feats]
            pair_fit = tuple(model.design(data[k][pair_fit_m][:, cols]) for k in ("pair_lo", "pair_hi"))
            log(f"    {name}: taught on {len(pair_fit[0]):,} takes (each side's view), weight {weight:g}")
        tried = []
        for alpha in ALPHAS:
            net, val_loss, epochs = _fit(d_fit, y[fit_m], d_val, y[val_m], layers, alpha, seed=seed,
                                         pairs=pair_fit, pair_weight=weight)
            tried.append((val_loss, alpha, epochs, net))
            log(f"    {name}: penalty {alpha:g} -> {val_loss:.4f} on validation games ({epochs} epochs)")
        val_loss, alpha, epochs, network = min(tried, key=lambda t: t[0])
        copies = ENSEMBLE.get(name.split(":")[0], 1)      # "state_plus:rich" is state_plus on other inputs
        if copies > 1:                                    # more networks at the chosen penalty, averaged
            members = [network]
            for s in range(seed + 1, seed + copies):
                rows = _resample(games[fit_m], s) if BAGGED else np.arange(int(fit_m.sum()))
                members.append(_fit(d_fit[rows], y[fit_m][rows], d_val, y[val_m], layers, alpha, seed=s,
                                    pairs=pair_fit, pair_weight=weight)[0])
            network = EnsembleNet(members)
            from sklearn.metrics import log_loss as _ll

            val_loss = float(_ll(y[val_m], network.predict_proba(d_val)[:, 1], labels=[0, 1]))
            log(f"    {name}: {len(members)} networks averaged -> {val_loss:.4f} on validation games")
        model.network = network
        fit_s = time.monotonic() - started
        raw_cal = model.raw(*sub(cal_m))
        model.calibrator, held[name], calibration_losses[name] = _choose_calibration(
            raw_cal, y[cal_m], games[cal_m], minutes[cal_m], calibrator)
        p_cal, p_test = model.predict(*sub(cal_m)), model.predict(*sub(test_m))
        res = {"name": name, "label": VARIANT_NAMES.get(name, name),
               "inputs": len(feats) + (2 * len(catalog.index) if identity else 0),
               **scores(p_test), "ece": round(_ece(p_test, yt), 4),
               "calibration_games_log_loss": round(float(log_loss(y[cal_m], p_cal, labels=[0, 1])), 4),
               "epochs": epochs, "alpha": alpha, "validation_games_log_loss": round(val_loss, 4),
               "selection_log_loss": round(float(held[name][0].sum() / held[name][1].sum()), 4),
               "fit_seconds": round(fit_s, 1),
               "by_minute": {f"{lo}-{hi if hi < 99 else ''}": scores(p_test, span_mask(lo, hi))["auc"]
                             for lo, hi in spans if span_mask(lo, hi).sum() > 200}}
        if has_pairs:
            res["takes_wrong_way"] = _takes_wrong_way(model, data, pair_val_m)
            res["take_weight"] = weight
        log(f"  {name:<10} log loss {res['log_loss']:.4f}  AUC {res['auc']:.3f}  ({fit_s:.0f}s, penalty {alpha:g})"
            + (f", takes wrong way {res['takes_wrong_way'].get('all', 0):.1%}" if has_pairs else ""))
        results.append(res)
        models[name] = (model, p_test, epochs)

    # Baseline: only the gold lead and the minute.
    gi, mi = BASE_FEATURES.index("gold_diff"), BASE_FEATURES.index("minute")

    def base_x(A):
        return np.column_stack([A[:, gi], A[:, mi], A[:, gi] * A[:, mi]])
    baseline = LogisticRegression(max_iter=1000).fit(base_x(X_all[fit_m]), y[fit_m])
    p_base = baseline.predict_proba(base_x(X_all[test_m]))[:, 1]

    # An overall calibration score can hide unreliable late-game estimates.
    for result in results:
        chosen_curve, predictions, _ = models[result["name"]]
        result["calibrator"] = type(chosen_curve.calibrator).__name__
        result["calibration_selection_losses"] = calibration_losses[result["name"]]
        phases = {}
        for label, mask in (("0-10", mt < 10), ("10-20", (mt >= 10) & (mt < 20)),
                            ("20-30", (mt >= 20) & (mt < 30)), ("30+", mt >= 30)):
            if mask.any():
                phases[label] = {"rows": int(mask.sum()), "games": int(np.unique(games[test_m][mask]).size),
                                 "ece": round(_ece(predictions[mask], yt[mask]), 4),
                                 "log_loss": scores(predictions, mask)["log_loss"]}
        result["calibration_by_phase"] = phases

    if has_pairs and pair_test_m.any():
        for result in results:
            candidate = models[result["name"]][0]
            result["test_takes_wrong_way"] = _takes_wrong_way(candidate, data, pair_test_m)
            result["test_take_rows"] = int(pair_test_m.sum())

    if "state" in held:
        for r in results:
            if r["name"] != "state":
                r["vs_state"] = _paired(held["state"], held[r["name"]])
    if "stacked" in held and "stacked_plus" in held:      # what the richer state added
        next(r for r in results if r["name"] == "stacked_plus")["vs_stacked"] = _paired(held["stacked"], held["stacked_plus"])

    def selection_loss(result):
        losses, counts = held[result["name"]]
        return losses.sum() / counts.sum()

    best = min(results, key=selection_loss)
    model, p_net, _ = models[best["name"]]
    if getattr(model, "context", None) is not None:
        names = ["network logit"] + context_names(catalog.index, momentum="gold_moved" in model.features)
        weights = dict(zip(names, model.context.coef_[0], strict=False))
        metrics_context = {k: round(float(v), 4) for k, v in weights.items() if not k.startswith("champion ")}
    else:
        metrics_context = None
    metrics = {
        "version": VERSION, "chosen": best["name"], "features": list(model.features),
        "champion_inputs": 2 * len(catalog.index) if model.identity else 0,
        "items_known": len(catalog.items) if catalog else 0,
        "games": int(len(np.unique(games))), "rows": int(len(y)),
        "selection_games": int(len(np.unique(games[cal_m]))),
        "test_games": int(len(np.unique(games[test_m]))), "test_rows": int(test_m.sum()),
        "network": {**scores(p_net), "ece": round(_ece(p_net, yt), 4), "epochs": best["epochs"],
                    "fit_seconds": best["fit_seconds"], "layers": list(layers)},
        "baseline": {**scores(p_base), "ece": round(_ece(p_base, yt), 4), "inputs": "gold lead, minute"},
        "variants": results, "context_weights": metrics_context,
        "auc_by_minute": {f"{lo}-{hi if hi < 99 else ''}": {
            "rows": int(span_mask(lo, hi).sum()), "network": scores(p_net, span_mask(lo, hi))["auc"],
            "baseline": scores(p_base, span_mask(lo, hi))["auc"]}
            for lo, hi in spans[1:] if span_mask(lo, hi).sum() > 200},
        "calibration": _calibration(p_net, yt), "calibrator": type(model.calibrator).__name__,
        "trained_at": time.strftime("%Y-%m-%d"),
    }
    if keep_models:
        return model, metrics, {name: m for name, (m, _, _) in models.items()}
    return model, metrics


def _inputs(model: WinModel, X_all: np.ndarray) -> np.ndarray:
    """The columns of a dataset's inputs that ``model`` reads."""
    feats = tuple(model._features())
    if X_all.shape[1] != len(FULL_FEATURES) or feats == FULL_FEATURES:
        return X_all
    return X_all[:, [FULL_FEATURES.index(f) for f in feats]]


def _folds(games: np.ndarray, k: int, seed: int = 7) -> np.ndarray:
    """Each row's fold (0 .. k-1), the same for every row of a game."""
    ids = np.unique(games)
    fold_of = np.random.default_rng(seed).permutation(len(ids)) % k
    return fold_of[np.searchsorted(ids, games)]


def cross_validate(data: dict[str, np.ndarray], catalog: Catalog | None = None, variants=VARIANTS,
                   folds: int = 5, calibrations: dict | None = None, groups: dict[str, np.ndarray] | None = None,
                   layers: tuple[int, ...] = LAYERS, log=print, reference: str | None = None) -> dict:
    """Grouped k-fold cross-validation: the games are cut into ``folds`` parts and each part is
    tested by versions trained on the others (with 15% of all games held out of training for
    calibration and a tenth of the rest for stopping), so every game is tested exactly once.
    One test split of 15% can't tell versions apart by less than about 0.004 in log loss; this
    tests on all of them. Each version is calibrated every way in ``calibrations`` (name ->
    class) on the same calibration games, so ways of calibrating are compared on the same
    networks. ``groups`` maps a grouped calibration's name to each row's group (rank,
    region). Returns pooled scores for every (version, calibration) and each one's log loss
    improvement over the first trained (or the version named ``reference``), with a 95%
    interval from resampling games."""
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    calibrations = calibrations or {"platt": Platt}
    groups = groups or {}
    X_all, y, games, minutes = data["X"], data["y"], data["games"], data["minutes"]
    own, enemy = data.get("own"), data.get("enemy")
    fold = _folds(games, folds)
    rng = np.random.default_rng(13)
    preds: dict[tuple[str, str], np.ndarray] = {}
    trained_in = {}
    for k in range(folds):
        started = time.monotonic()
        test_m = fold == k
        rest = np.unique(games[~test_m])
        cal_ids = rng.choice(rest, max(1, round(len(rest) * 0.15 / (1 - 1 / folds))), replace=False)
        cal_m = ~test_m & np.isin(games, cal_ids)
        train_m = ~(test_m | cal_m)
        _, _, models = train(data, catalog, log=lambda *_: None, layers=layers, variants=variants,
                             split=(train_m, cal_m, test_m), keep_models=True)

        def side(a, m):
            return a[m] if a is not None else None
        for name, model in models.items():
            X = _inputs(model, X_all)
            raw_cal = model.raw(X[cal_m], side(own, cal_m), side(enemy, cal_m))
            raw_test = model.raw(X[test_m], side(own, test_m), side(enemy, test_m))
            for cname, make in calibrations.items():
                g = groups.get(cname)
                cal = make().fit(raw_cal, y[cal_m], minutes[cal_m], None if g is None else g[cal_m])
                out = preds.setdefault((name, cname), np.full(len(y), np.nan))
                out[test_m] = cal.predict(raw_test, minutes[test_m], None if g is None else g[test_m])
        trained_in[k] = round(time.monotonic() - started)
        log(f"  fold {k + 1}/{folds}: {len(models)} versions, {int(test_m.sum()):,} test moments "
            f"({trained_in[k]}s)")

    ids, inv = np.unique(games, return_inverse=True)
    spans = ((0, 10), (10, 20), (20, 30), (30, 99))
    results, per_game = [], {}
    for (name, cname), p in preds.items():
        p = np.clip(p, 0.001, 0.999)
        loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        per_game[(name, cname)] = (np.bincount(inv, loss), np.bincount(inv))
        r = {"version": name, "calibration": cname,
             "log_loss": round(float(log_loss(y, p, labels=[0, 1])), 4),
             "brier": round(float(brier_score_loss(y, p)), 4), "auc": round(float(roc_auc_score(y, p)), 4),
             "ece": round(_ece(p, y), 4),
             "ece_by_minute": {f"{lo}-{hi if hi < 99 else ''}": round(_ece(p[m], y[m]), 4)
                               for lo, hi in spans for m in [(minutes >= lo) & (minutes < hi)] if m.sum() > 500}}
        for gname, g in groups.items():
            r[f"ece_by_{gname}"] = {str(v): round(_ece(p[g == v], y[g == v]), 4)
                                    for v in np.unique(g) if (g == v).sum() > 2000}
        results.append(r)
    first = next((key for key in preds if key[0] == reference), next(iter(preds)))
    for r in results:
        if (r["version"], r["calibration"]) != first:
            r["vs_first"] = _paired(per_game[first], per_game[(r["version"], r["calibration"])])
    return {"folds": folds, "games": int(len(ids)), "rows": int(len(y)), "first": list(first),
            "fold_seconds": trained_in, "results": results, "made_at": time.strftime("%Y-%m-%d")}


# Momentum made of takes: its weight in the logistic layer can't be negative (from wp5), or a
# late tower would count against the team that took it. wp4 fitted -0.0183 a tower and -0.0156
# a kill there, so after 30 minutes every tower lost about half a point of what the network
# gave it.
RISING = ("kills_moved", "towers_moved")


def _rising_fit(z, y, c: float, cols: list[int]):
    """The logistic layer with the weights in ``cols`` kept at zero or above: any that comes out
    negative is held at zero (its column blanked) and the layer fitted again, until none is."""
    from scipy import sparse
    from sklearn.linear_model import LogisticRegression

    layer = LogisticRegression(C=c, max_iter=3000, solver="lbfgs").fit(z, y)
    held: list[int] = []
    while negative := [j for j in cols if j not in held and layer.coef_[0, j] < 0]:
        held += negative
        keep = np.ones(z.shape[1])
        keep[held] = 0.0
        layer.set_params(warm_start=True).fit(z @ sparse.diags(keep, format="csr"), y)
    layer.coef_[0, held] = 0.0
    layer.set_params(warm_start=False)
    return layer


def _stack(state: WinModel, X_all, own, enemy, y, fit_m, val_m, catalog: Catalog, log=print, rising: bool = True):
    """The game-state network with a logistic layer on top for items, composition and
    champions. A linear layer can't memorise games by their line-up the way a network can, so
    it learns only what holds across games; its penalty is chosen on the validation games."""
    import copy

    from sklearn.metrics import log_loss

    base = [FULL_FEATURES.index(f) for f in state.features]

    logits = {}

    def Z(m, scale):
        key = id(m)
        if key not in logits:
            logits[key] = _logit(state.network.predict_proba(state.scaler.transform(X_all[m][:, base]))[:, 1])
        return context_matrix(X_all[m], own[m], enemy[m], FULL_FEATURES, catalog.index, logits[key], scale)
    names = ["network logit"] + context_names(catalog.index, momentum=True)
    rising = [names.index(f"{m} (late)") for m in RISING] if rising else []
    tried = []
    for scale in CHAMPION_SCALES:
        z_fit, z_val = Z(fit_m, scale), Z(val_m, scale)
        for c in CONTEXT_C:
            layer = _rising_fit(z_fit, y[fit_m], c, rising)
            loss = float(log_loss(y[val_m], layer.predict_proba(z_val)[:, 1], labels=[0, 1]))
            log(f"    stacked: C {c:g}, champions x{scale:g} -> {loss:.4f} on validation games")
            tried.append((loss, c, scale, layer))
    loss, c, scale, layer = min(tried, key=lambda t: t[0])
    model = copy.copy(state)
    model.features, model.catalog, model.identity, model.context = FULL_FEATURES, catalog, False, layer
    model.state_features = tuple(state.features)
    model.champion_scale = scale
    return model, f"C {c:g}, champions x{scale:g}", loss


def save(model: WinModel, metrics: dict, models_dir: Path | str) -> Path:
    import joblib

    out = Path(models_dir) / DIRNAME
    out.mkdir(parents=True, exist_ok=True)
    farm_table = getattr(model, "farm", None)
    if hasattr(model, "farm"):
        del model.farm                       # read from farm.json on load, not pickled
    joblib.dump(model, out / MODEL_FILE)
    if farm_table is not None:
        model.farm = farm_table
    (out / METRICS_FILE).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _loaded.pop(str(out / MODEL_FILE), None)
    return out


_loaded: dict[str, Any] = {}


def load(models_dir: Path | str) -> WinModel | None:
    """The trained model, or None when it hasn't been trained (cached per process)."""
    path = Path(models_dir) / DIRNAME / MODEL_FILE
    key = str(path)
    if key not in _loaded:
        if not path.exists():
            return None
        import joblib

        from riftwatch.winprob import farm

        model = joblib.load(path)
        model.stamp = f"{path.stat().st_mtime_ns // 1_000_000_000:x}"   # changes on every retrain
        # What a CS is worth and the typical farming pace (farm.py), measured from stored
        # games; rebuilding it changes Swing, so it's part of the stamp.
        model.farm = farm.load_table(path.parent)
        farm_file = path.parent / farm.FILE
        if farm_file.exists():
            model.stamp += f"f{farm_file.stat().st_mtime_ns // 1_000_000_000:x}"
        _loaded[key] = model
    return _loaded[key]


def metrics(models_dir: Path | str) -> dict | None:
    path = Path(models_dir) / DIRNAME / METRICS_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
