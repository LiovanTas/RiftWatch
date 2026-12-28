"""Collect ranked timelines in bounded, resumable batches using the project's own crawler."""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psycopg
from dotenv import dotenv_values

TARGET = 200_000
ROOT = Path.cwd()


def paused():
    # The desktop and the shared project can both request a graceful pause.
    return ((ROOT / "out/stop-collection").exists()
            or (Path(__file__).resolve().parents[1] / "out/pause-ranked").exists())


def count(conn):
    return conn.execute(
        "SELECT count(*) FROM matches JOIN match_timelines USING(match_id) WHERE queue_id=420"
    ).fetchone()[0]


def main():
    os.chdir(ROOT)
    config = dotenv_values(ROOT / ".env")
    if not config.get("RIOT_API_KEY") or not config.get("RIFTWATCH_DATABASE_URL"):
        sys.exit("Check RIOT_API_KEY and RIFTWATCH_DATABASE_URL in .env")
    # One session lock across all batches. PostgreSQL releases it on exit.
    with psycopg.connect(config["RIFTWATCH_DATABASE_URL"], autocommit=True, connect_timeout=5) as conn:
        if not conn.execute("SELECT pg_try_advisory_lock(842793126)").fetchone()[0]:
            sys.exit("A collection job already holds the lock.")
        total = count(conn)
        print(f"{total:,} ranked timelines stored. Target {TARGET:,}.", flush=True)
        failures = 0
        while total < TARGET:
            if shutil.disk_usage(ROOT).free < 20 * 1024**3:
                sys.exit("Less than 20 GiB free on project drive. Check Docker storage.")
            if paused():
                sys.exit("Stop requested. Use Resume-RiftWatch.cmd to continue.")
            # A saved replacement key can take effect without stopping a healthy run.
            key = dotenv_values(ROOT / ".env").get("RIOT_API_KEY")
            if not key:
                sys.exit("Missing RIOT_API_KEY in .env")
            result = subprocess.run(
                [str(ROOT / ".venv/Scripts/riftwatch.exe"), "crawl", "--regions", "na,euw,kr",
                 "--players", "2", "--matches", "5", "--days", "14"],
                env={**os.environ, "PYTHONUNBUFFERED": "1", "RIOT_API_KEY": key,
                     "RIFTWATCH_DATABASE_URL": config["RIFTWATCH_DATABASE_URL"]},
            )
            after = count(conn)
            print(f"{after:,}/{TARGET:,} ranked timelines (+{after-total:,}).", flush=True)
            if result.returncode or after <= total:
                if result.returncode == 3:
                    sys.exit("Riot key rejected. Update .env and restart the collector.")
                failures += 1
                if failures > 3:
                    sys.exit("Collection paused after repeated errors. Check the API and database.")
                delay = 60 * 2 ** failures
                print(f"Batch incomplete. Retrying in {delay} seconds.", flush=True)
                for _ in range(delay):
                    if paused():
                        sys.exit("Stop requested during retry.")
                    time.sleep(1)
            else:
                failures = 0
            total = after


if __name__ == "__main__":
    main()
