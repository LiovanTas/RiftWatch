"""Train high-elo decision candidates locally, without calling any external APIs."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path("out/decision-worker")
STOP = ROOT / "stop"
STATUS = ROOT / "status.json"
WINDOW = 5000
MIN_GAMES = 1000
BATCH = 250
ROLES = ("JUNGLE", "MIDDLE", "TOP", "BOTTOM", "UTILITY")


def write(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf8")
    temporary.replace(path)


def status(message, **info):
    write(STATUS, dict(status=message, updated=time.strftime("%Y-%m-%d %H:%M:%S"),
                       pid=os.getpid(), **info))


def recent(conn):
    return conn.execute("""
        SELECT m.match_id, m.patch, m.game_start
        FROM matches m JOIN match_timelines t USING(match_id)
        WHERE m.queue_id=420 AND m.duration_s>=900 AND m.game_start IS NOT NULL
          AND EXISTS (SELECT 1 FROM crawl_player_matches c
                      WHERE c.match_id=m.match_id AND c.tier IN ('CHALLENGER','GRANDMASTER'))
        ORDER BY m.game_start DESC, m.match_id DESC LIMIT %s
    """, (WINDOW,)).fetchall()


def due(ids, previous):
    if len(set(ids)) < MIN_GAMES:
        return False
    return not previous or len(set(ids).difference(previous)) >= BATCH


def quality_issue(mid, match, timeline):
    if not match or not timeline:
        return "Missing replay"
    if any(data["metadata"]["matchId"] != mid for data in (match, timeline)):
        return "Mismatched match ID"
    players = match["info"]["participants"]
    ids = set(range(1, 11))
    if len(players) != 10 or {p["participantId"] for p in players} != ids:
        return "Invalid roster"
    for team in (100, 200):
        if {p["teamPosition"] for p in players if p["teamId"] == team} != {
                "TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"}:
            return "Incomplete roles"
    frames = timeline["info"]["frames"]
    if not frames or frames[0]["timestamp"] > 5000:
        return "Missing opening"
    previous = None
    for frame in frames:
        timestamp = frame["timestamp"]
        if previous is not None and not 0 < timestamp - previous <= 90000:
            return "Timeline gap or duplicate"
        previous = timestamp
        if set(map(int, frame["participantFrames"])) != ids:
            return "Incomplete frame"
    if previous < match["info"]["gameDuration"] * 1000 - 90000:
        return "Truncated timeline"
    return None


def extract(conn, games, directory):
    import pandas as pd
    from riftwatch.db import repo
    from riftwatch.ml.situations import examples, OUTCOME_MINUTES, _minute_frames

    directory.mkdir(exist_ok=True)
    from collections import Counter
    reasons, patches, regions = Counter(), Counter(), Counter()
    skipped = 0
    for i in range(0, len(games), 100):
        status("Reading local timelines", done=i, total=len(games), skipped=skipped)
        rows = {role: [] for role in ROLES}
        for mid, patch, start in games[i:i+100]:
            if STOP.exists():
                return
            match = repo.get_match(conn, mid)
            timeline = repo.get_timeline(conn, mid)
            try:
                reason = quality_issue(mid, match, timeline)
                if reason:
                    skipped += 1
                    reasons[reason] += 1
                    continue
                # Avoid treating the end of a replay as a full three-minute outcome.
                frames = _minute_frames(timeline)
                last = len(frames) - 2 - OUTCOME_MINUTES
                sample = {role: [dict(e.row(), patch=patch, game_start=start)
                                 for e in examples(match, timeline, role) if e.minute <= last]
                          for role in ROLES}
            except (IndexError, KeyError, TypeError, ValueError, ZeroDivisionError, AttributeError):
                reasons["Malformed replay"] += 1
                skipped += 1
                continue
            if not all(sample.values()):
                reasons["No usable decisions"] += 1
                skipped += 1
                continue
            patches[str(patch)] += 1
            regions[mid.split("_")[0]] += 1
            for role in ROLES:
                rows[role].extend(sample[role])
        for role, records in rows.items():
            if records:
                pd.DataFrame(records).to_parquet(directory / f"{role}-{i}.parquet", index=False)
    write(ROOT / "quality.json", dict(accepted=len(games)-skipped, skipped=skipped,
         reasons=reasons, patches=patches, regions=regions, checked=time.strftime("%Y-%m-%d %H:%M")))
    return skipped


def run(database):
    import tempfile
    import pandas as pd
    from riftwatch.db.connection import connect
    from riftwatch.ml import train as ml

    pointer = ROOT / "latest.json"
    previous = json.loads(pointer.read_text()) if pointer.exists() else {}
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp)
        with connect(database) as conn:
            conn.execute("SET default_transaction_read_only=on")
            games = recent(conn)
            ids = [g[0] for g in games]
            if not due(ids, previous.get("ids", [])):
                status("Waiting for new high-elo games", eligible=len(ids),
                       new=len(set(ids)-set(previous.get("ids", []))),
                       needed=BATCH if previous else MIN_GAMES)
                return
            skipped = extract(conn, games, folder)
        if STOP.exists():
            return
        if len(games) - skipped < MIN_GAMES or skipped > .1 * len(games):
            status("Review replay quality", skipped=skipped, total=len(games))
            return
        version = time.strftime("%Y%m%d-%H%M%S")
        target = folder / "models"
        report = {}
        for role in ROLES:
            if STOP.exists():
                return
            status("Training candidate", role=role, finished=list(report), skipped=skipped)
            paths = sorted(folder.glob(f"{role}-*.parquet"))
            table = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
            if table.match_id.nunique() < MIN_GAMES:
                raise ValueError(f"Insufficient usable games for {role}")
            dataset = folder / f"{role}.parquet"
            table.to_parquet(dataset, index=False)
            del table
            import re
            prior = previous.get("version", "")
            reference = None
            if re.fullmatch(r"[0-9]{8}-[0-9]{6}", prior) and (ROOT/prior/f"{role}.joblib").is_file():
                reference = ml.load(ROOT/prior, role)
            model = ml.train(dataset, history=True, chronological=True, reference=reference)
            del reference
            ml.save(model, target)
            checked = ml.load(target, role)
            metrics = checked.metrics
            report[role] = dict(games=metrics["games"], test_games=metrics["test_games"],
                                accuracy=metrics["decision"]["accuracy"],
                                macro_f1=metrics["decision"]["macro_f1"],
                                actions=metrics["decision"]["per_class"],
                                comparison=metrics["comparison"], previous=prior,
                                log_loss=metrics["decision"]["log_loss"],
                                patches=metrics["patch_monitor"], outcomes=metrics["outcomes"])
            del model, checked
        if STOP.exists():
            return
        write(target / "report.json", report)
        target.rename(ROOT / version)
        write(pointer, dict(version=version, ids=ids, skipped=skipped))
        status("Candidate ready for review", version=version, skipped=skipped)


def main():
    import msvcrt
    import subprocess
    from dotenv import load_dotenv
    from riftwatch.config import Settings

    parser = argparse.ArgumentParser()
    parser.add_argument("--start", action="store_true")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.start:
        with (ROOT / "startup.log").open("a") as log:
            proc = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve())],
                                    creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=log)
            try:
                code = proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                print("Worker launched. Check out/decision-worker/status.json for progress.")
                return 0
            print("Already running." if code == 2 else "Check out/decision-worker/startup.log")
            return code
    with (ROOT / "lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return 2
        STOP.unlink(missing_ok=True)
        load_dotenv(Path.cwd() / ".env")
        database = Settings.from_env().database_url
        while not STOP.exists():
            status("Checking local database")
            try:
                run(database)
            except Exception as exc:
                import traceback
                point = traceback.extract_tb(exc.__traceback__)[-1]
                status("Retry in one hour", error=type(exc).__name__, where=point.name, line=point.lineno)
                if args.once:
                    return 1
            if args.once:
                return 0
            for _ in range(3600):
                if STOP.exists():
                    break
                time.sleep(1)
        status("Stopped")
        return 0


if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    raise SystemExit(main())
