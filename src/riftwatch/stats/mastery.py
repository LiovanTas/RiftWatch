"""Match-scoped mastery observed while scouting. Never backfill with today's points."""
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime
import logging
from pathlib import Path
import sqlite3
import time

log = logging.getLogger(__name__)
MIN_GAMES = 20
BANDS = ("Under 10k", "10k to under 50k", "50k to under 200k", "200k+")


def _path():
    return Path.cwd() / "out" / "scouted-mastery.sqlite3"


def record(platform, game, players, results, *, path=None, observed=None):
    if game.get("gameQueueConfigId") != 420 or not game.get("gameId"):
        return
    match = f"{platform.upper()}_{game['gameId']}"
    captured = int(time.time()) if observed is None else observed
    seen = Counter(p.champion_id for p in players)
    records = []
    for p, (_, _, mastery) in zip(players, results, strict=True):
        if seen[p.champion_id] != 1 or p.champion_id <= 0 or not mastery:
            continue
        points = mastery.get("championPoints")
        if (type(points) is not int or points < 0 or points > 2**63-1
                or mastery.get("championId") != p.champion_id
                or mastery.get("puuid", p.puuid) != p.puuid):
            continue
        band = sum(points >= limit for limit in (10000, 50000, 200000))
        records.append((match, p.champion_id, captured, band))
    if not records:
        return
    target = path or _path()
    try:
        target.parent.mkdir(exist_ok=True, parents=True)
        with closing(sqlite3.connect(target, timeout=.5)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS observations(
                champion INTEGER, match_id TEXT, captured INTEGER, band INTEGER,
                PRIMARY KEY(champion, match_id))""")
            db.executemany("""INSERT OR IGNORE INTO observations(match_id,champion,captured,band)
                              VALUES(?,?,?,?)""", records)
    except (OSError, sqlite3.Error) as exc:
        log.warning("Mastery capture unavailable (%s)", type(exc).__name__)


def breakdown(champion, rows, *, path=None):
    target = path or _path()
    if not target.is_file():
        return []
    try:
        with closing(sqlite3.connect(target.resolve().as_uri()+"?mode=ro", uri=True, timeout=.5)) as db:
            samples = {mid: (ts, band) for mid, ts, band in db.execute(
                "SELECT match_id,captured,band FROM observations WHERE champion=?", (champion,))}
    except (OSError, sqlite3.Error):
        return []
    totals = defaultdict(list)
    for row in rows:
        sample = samples.pop(row["match_id"], None)
        if sample is None:
            continue
        captured, band = sample
        start = row["game_start"]
        if not isinstance(start, datetime) or start.tzinfo is None:
            continue
        elapsed = captured - start.timestamp()
        # Leave a minute before the result to tolerate minor clock differences.
        if 0 <= elapsed < row["duration_s"] - 60 and band in range(len(BANDS)):
            totals[band].append(int(row["win"]))
    return [dict(label=BANDS[band], games=len(values),
                 rate=100*sum(values)/len(values) if len(values) >= MIN_GAMES else None)
            for band, values in sorted(totals.items())]
