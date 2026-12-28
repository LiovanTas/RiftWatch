"""RiftWatch replay worker. Run from the project root. YouTube links are discovery only."""
import argparse
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path("out/replay-worker")
DEFAULT_CHANNELS = "UCsVz2qkd_oGXGC66fcH4SFA,UC66p8V6PCpzJ2hE9tWNWrqA"
BATCH = 5


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf8")
    tmp.replace(path)


def youtube(key, resource, **params):
    req = Request("https://www.googleapis.com/youtube/v3/" + resource + "?" + urlencode(params),
                  headers={"X-Goog-Api-Key": key})
    with urlopen(req, timeout=15) as response:
        return json.load(response)["items"]


def discover(key, channels, fetch=youtube):
    results = {}
    for channel in dict.fromkeys(channels):
        try:
            selector = {"forHandle" if channel.startswith("@") else "id": channel}
            details = fetch(key, "channels", part="contentDetails", **selector)
            uploads = details[0]["contentDetails"]["relatedPlaylists"]["uploads"]
            items = fetch(key, "playlistItems", part="contentDetails", playlistId=uploads,
                          maxResults=50)
            results[channel] = list(dict.fromkeys(
                "https://www.youtube.com/watch?v=" + item["contentDetails"]["videoId"]
                for item in items))
        except Exception as exc:
            logging.warning("YouTube channel %s unavailable (%s)", channel, type(exc).__name__)
    return results


def refresh(state):
    key = os.getenv("YOUTUBE_API_KEY")
    channels = [s.strip() for s in os.getenv("RIFTWATCH_REPLAY_CHANNELS", DEFAULT_CHANNELS).split(",")
                if s.strip()]
    path = ROOT / "youtube-links.json"
    if path.exists() and time.time() - path.stat().st_mtime > 86400:
        path.unlink()
    if not key or not channels:
        state["youtube"] = "Off. Set YOUTUBE_API_KEY and channels in .env for discovery."
        return
    if time.time() < state.get("next_check", 0):
        return
    links = discover(key, channels)
    write(path, links)
    state["youtube"] = f"{len(links)}/{len(channels)} channels, {sum(map(len, links.values()))} links"
    state["next_check"] = time.time() + 21600


def ready(folder, previous, completed, extensions):
    seen, queue = {}, []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in extensions or not path.is_file():
            continue
        stat = path.stat()
        stamp = [stat.st_size, stat.st_mtime_ns]
        name = str(path)
        seen[name] = stamp
        if (stat.st_size and time.time() - stat.st_mtime >= 90 and previous.get(name) == stamp
                and completed.get(name) != stamp):
            queue.append(path)
    return seen, queue


def ingest(conn, path):
    from riftwatch.vision import library
    fp = library.fingerprint(path)
    row = conn.execute("SELECT id, view, status FROM videos WHERE fingerprint = %s", (fp,)).fetchone()
    if row is None:
        library.add(conn, [path], view="spectator")
        row = conn.execute("SELECT id, view, status FROM videos WHERE fingerprint = %s", (fp,)).fetchone()
    vid, view, status = row
    if view == "spectator" and status != "done":
        library.process_one(conn, vid, str(path))
        logging.info("Read video %s", vid)


def fit(conn, settings, state):
    from riftwatch.brain import data, registry
    from riftwatch.brain.train import TrainConfig, train
    checks = data.check(conn, "spectator")
    good = sorted(c.video_id for c in checks if c.ok)
    state["quality"] = f"{len(good)}/{len(checks)} spectator games passed"
    cutoff = state.get("last_ids", [])
    if len(good) < BATCH or (len(set(good) - set(cutoff)) < BATCH and cutoff):
        return
    if good == state.get("deferred"):
        return
    logging.info("Fitting on eligible videos with game-level cross-validation")
    try:
        brain = train(conn, TrainConfig(jobs=1), view="spectator")
    except ValueError as exc:
        if "usable video(s)" not in str(exc):
            raise
        state.update(deferred=good, training=str(exc))
        return
    version = registry.save(brain, Path(settings.models_dir), promote=False)
    state.update(last_ids=good, deferred=[], training={
        "candidate": version, "games": brain.data["games"], "situations": brain.data["situations"],
        "usable": sorted({u.head for u in brain.units.values() if u.usable})})
    logging.info("Saved candidate %s", version)


def status(state, message):
    state.update(status=message, updated=time.strftime("%Y-%m-%d %H:%M:%S"), pid=os.getpid())
    write(ROOT / "status.json", state)


def cycle(state, folder, settings):
    from riftwatch.db.connection import connect
    from riftwatch.vision.library import VIDEO_SUFFIXES
    refresh(state)
    completed = state.setdefault("completed", {})
    seen, queue = ready(folder, state.get("seen", {}), completed, VIDEO_SUFFIXES)
    state.update(seen=seen, folder=str(folder), queued=len(queue))
    status(state, "Checking database")
    with connect(settings.database_url) as conn:
        retry = state.setdefault("retry", {})
        pending = [p for p in queue if retry.get(str(p), 0) <= time.time()]
        for path in pending[:BATCH]:
            if (ROOT / "stop").exists():
                return
            name = str(path)
            status(state, "Reading " + path.name)
            try:
                ingest(conn, path)
            except Exception as exc:
                logging.warning("Retrying %s in one hour (%s)", path.name, type(exc).__name__)
                state["retry"][name] = time.time() + 3600
                continue
            completed[name] = seen[name]
            state["retry"].pop(name, None)
            state["dirty"] = True
            status(state, "Read " + path.name)
        if not (ROOT / "stop").exists() and (state.get("dirty") or time.time() >= state.get("next_fit_check", 0)):
            status(state, "Checking spectator games for training")
            fit(conn, settings, state)
            state.update(dirty=False, next_fit_check=time.time() + 3600)
    state["queued"] = sum(str(p) not in completed or completed[str(p)] != seen[str(p)] for p in queue)
    status(state, "Watching")


def main():
    import msvcrt
    from dotenv import load_dotenv
    from riftwatch.config import Settings
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--start", action="store_true")
    args = parser.parse_args()
    load_dotenv(Path.cwd() / ".env")
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.start:
        import subprocess
        import sys
        with (ROOT / "startup.log").open("a") as log:
            child = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve())],
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                     creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            try:
                result = child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                print("Replay worker launched. Check status.json for database and training status.")
                return 0
            print("Already running." if result == 2 else "Check out/replay-worker/startup.log")
            return result
    with (ROOT / "worker.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return 2
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                            handlers=[RotatingFileHandler(ROOT / "worker.log", maxBytes=500000, backupCount=2)])
        stop = ROOT / "stop"
        stop.unlink(missing_ok=True)
        path = ROOT / "status.json"
        state = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
        folder = Path(os.getenv("RIFTWATCH_REPLAY_DIR") or ROOT / "inbox").resolve()
        folder.mkdir(parents=True, exist_ok=True)
        settings = Settings.from_env()
        state["next_check"] = 0
        state["next_fit_check"] = 0
        status(state, "Starting")
        logging.info("Started")
        import cv2
        cv2.setNumThreads(1)
        while not stop.exists():
            try:
                cycle(state, folder, settings)
            except Exception as exc:
                msg = f"{type(exc).__name__} in {exc.__traceback__.tb_next.tb_frame.f_code.co_name}, retry in 60s"
                logging.warning(msg)
                status(state, msg)
                if args.once:
                    return 1
            if args.once:
                return 0
            for _ in range(60):
                if stop.exists():
                    break
                time.sleep(1)
        status(state, "Stopped")
        logging.info("Stopped")
    return 0


if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    raise SystemExit(main())
