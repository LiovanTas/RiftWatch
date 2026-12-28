"""Opt-in ranked collection for the local workspace server only."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import threading
import time

from dotenv import dotenv_values

from riftwatch.baselines import crawl
from riftwatch.db.connection import connect
from riftwatch.features import store
from riftwatch.riot.api import RiotApi
from riftwatch.riot.client import RiotClient

TARGET = 200_000
LOCK = 842793126
COUNT = "SELECT count(*) FROM matches JOIN match_timelines USING(match_id) WHERE queue_id=420"


def enabled(folder, root):
    return ((folder/"collect-ranked.enabled").is_file()
            and not (folder/"pause-ranked").exists()
            and not (root/"out/stop-collection").exists())


def status(folder, state, **details):
    target = folder/"collection-status.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(state=state,utc=datetime.now(timezone.utc).isoformat(),
                                   target=TARGET,**details)),encoding="utf8")
    tmp.replace(target)


def collect(folder, root, settings, api, stop):
    log=root/"out/ranked-collection.log"
    def paused():
        return stop.is_set() or not enabled(folder,root)

    def append(line):
        with log.open("a",encoding="utf8") as stream:
            print(line,file=stream)

    # Remember rejection across server reloads without persisting any credential.
    rejected=folder/"collection-rejected.json"
    try:
        rejected_stamp=json.loads(rejected.read_text(encoding="utf8"))["mtime"]
    except (OSError,ValueError,KeyError,TypeError):
        rejected_stamp=None
    previous=None
    failures=0
    while not paused():
        try:
            with connect(settings.database_url) as conn:
                if not conn.execute("SELECT pg_try_advisory_lock(%s)",(LOCK,)).fetchone()[0]:
                    status(folder,"another collector active")
                    stop.wait(30)
                    continue
                total=conn.execute(COUNT).fetchone()[0]
                append(f"{total:,} ranked timelines stored. Target {TARGET:,}.")
                while not paused():
                    if total>=TARGET:
                        status(folder,"target reached",total=total)
                        return
                    if shutil.disk_usage(root).free < 20*1024**3:
                        status(folder,"low disk space",total=total)
                        return
                    env=root/".env"
                    stamp=env.stat().st_mtime_ns if env.exists() else None
                    key=dotenv_values(env,interpolate=False).get("RIOT_API_KEY")
                    if not key or (stamp == rejected_stamp and (previous is None or key == previous)):
                        status(folder,"waiting for saved key",total=total)
                        stop.wait(15)
                        continue
                    status(folder,"collecting",total=total)
                    last_count=None
                    def progress(line):
                        nonlocal last_count
                        # Only store aggregate crawl messages. Errors can contain request URLs.
                        if ": players " in line and "new games (" in line and "stopped" not in line:
                            append(line)
                            # crawl_regions serializes progress callbacks across the three regions.
                            now=time.monotonic()
                            if last_count is None or now-last_count>=30:
                                saved=conn.execute(COUNT).fetchone()[0]
                                status(folder,"collecting",total=saved,added=max(0,saved-total))
                                last_count=now
                    client=None
                    try:
                        active=api
                        if api is None or key!=settings.riot_api_key:
                            client=RiotClient(key)
                            active=RiotApi(client)
                        reports=crawl.crawl_regions(settings.database_url,active,["na","euw","kr"],
                            connect=connect,progress=progress,players_per_division=2,
                            matches_per_player=5,max_age_days=14,should_stop=paused)
                    finally:
                        if client:
                            client.close()
                    after=conn.execute(COUNT).fetchone()[0]
                    append(f"{after:,}/{TARGET:,} ranked timelines (+{after-total:,}).")
                    errors=[r.error for r in reports if r.error]
                    if any(e.startswith("RiotAuthError:") for e in errors):
                        previous=key
                        rejected_stamp=stamp
                        rejected.write_text(json.dumps(dict(mtime=stamp)),encoding="utf8")
                        append("Riot key rejected. Waiting for an updated .env.")
                        total=after
                        continue
                    if not errors:
                        previous = rejected_stamp = None
                    if not errors and rejected.exists():
                        rejected.unlink()
                    added=after-total
                    total=after
                    if added>0 and not paused():
                        status(folder,"extracting features",total=total,added=added)
                        def extraction_progress(message):
                            # Feature extraction supplies only aggregate completed/total counts.
                            counts=message.removeprefix("features: ").split("/")
                            if len(counts)==2 and all(x.isdecimal() for x in counts):
                                status(folder,"extracting features",total=total,added=added,
                                       processed=int(counts[0]),queued=int(counts[1]))
                        store.extract_pending(conn,limit=500,progress=extraction_progress)
                    failures=failures+1 if errors or not added else 0
                    if failures and not paused():
                        delay=min(900,60*2**min(failures,4))
                        status(folder,"retrying",total=total,delay=delay)
                        stop.wait(delay)
        except Exception as exc:
            status(folder,"retrying",error=type(exc).__name__)
            stop.wait(60)
    status(folder,"stopped")


def start(settings, api, stop):
    project=Path(__file__).resolve().parents[3]
    folder=project/"out"
    root=Path.cwd()
    if not (project.parent/"Workspace-RiftWatch.cmd").is_file() or not enabled(folder,root):
        return
    threading.Thread(target=collect,args=(folder,root,settings,api,stop),
                     name="ranked-collector",daemon=True).start()
