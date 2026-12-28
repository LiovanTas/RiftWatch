"""Local PostgreSQL backup. Run from the installed checkout. Dry run unless --create."""
import argparse
import os
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import uuid

RESERVE = 20 * 1024**3
DOCKER = ["docker","compose","exec","-T","db"]


def command(args, **options):
    return subprocess.run(DOCKER+args,check=True,timeout=7200,**options)


def prepare(folder):
    amount = int(command(["psql","-X","-U","riftwatch","-d","riftwatch","-Atc",
                          "SELECT pg_database_size(current_database())"],
                         stdout=subprocess.PIPE).stdout.strip())
    free = shutil.disk_usage(folder if folder.exists() else Path.cwd()).free
    if amount <= 0 or free < amount + RESERVE:
        raise RuntimeError("Insufficient space to keep a 20 GiB reserve")
    return amount


def verify(archive):
    with archive.open("rb") as stream:
        listing=command(["pg_restore","--list"],stdin=stream,stdout=subprocess.PIPE).stdout
    tables={fields[6] for line in listing.splitlines()
            if len(fields:=line.split())>=8 and fields[3:6]==[b"TABLE",b"DATA",b"public"]}
    if not {b"matches",b"match_timelines"} <= tables:
        raise RuntimeError("Archive lacks core match tables")
    with archive.open("rb") as stream:
        command(["pg_restore","--file=-","--no-owner"],stdin=stream,stdout=subprocess.DEVNULL)


def backup(folder):
    folder.mkdir(parents=True,exist_ok=True)
    prepare(folder)
    stamp=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    dest=folder/("riftwatch-"+stamp+".dump")
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        partial=Path(temp)/"archive.partial"
        with partial.open("xb") as output:
            command(["pg_dump","-U","riftwatch","--format=custom","--lock-wait-timeout=10s",
                     "riftwatch"],stdout=output)
        verify(partial)
        # Windows rename refuses an existing destination. POSIX rename would replace it.
        if os.name=="nt":
            partial.rename(dest)
        else:
            dest.hardlink_to(partial)
    return dest


def drill(archive, run=subprocess.run):
    """Restore into a new network-isolated PostgreSQL 17 instance, never the project DB."""
    archive=Path(archive)
    if not archive.is_file():
        raise FileNotFoundError(archive)
    name="riftwatch-drill-"+uuid.uuid4().hex
    def docker(*args, timeout=30, **kwargs):
        return run(["docker",*args],check=True,timeout=timeout,**kwargs)
    def inside(*args, **kwargs):
        return docker("exec","-i",name,*args,**kwargs)
    docker("run","--pull=never","--rm","-d","--network=none","--name",name,
           "-e","POSTGRES_USER=riftwatch","-e","POSTGRES_DB=drill",
           "-e","POSTGRES_HOST_AUTH_METHOD=trust","postgres:17",
           "-c","listen_addresses=",stdout=subprocess.PIPE)
    try:
        # Wait for the final server, not the temporary one used by the entrypoint.
        for attempt in range(45):
            proc=inside("cat","/proc/1/comm",stdout=subprocess.PIPE)
            if proc.stdout.strip()==b"postgres":
                try:
                    inside("pg_isready","-U","riftwatch","-d","drill",stdout=subprocess.PIPE)
                    break
                except subprocess.CalledProcessError:
                    pass
            time.sleep(1)
        else:
            raise TimeoutError("Drill database did not start")
        with archive.open("rb") as stream:
            inside("pg_restore","-U","riftwatch","-d","drill","--exit-on-error",
                   "--no-owner","--no-privileges",stdin=stream,timeout=7200)
        result=inside("psql","-X","-U","riftwatch","-d","drill","-Atc",
                      """SELECT count(*),count(m.match_id),count(*) FILTER (WHERE m.queue_id=420)
                         FROM match_timelines t LEFT JOIN matches m USING(match_id)""",
                      timeout=300,stdout=subprocess.PIPE)
        timelines,linked,ranked=map(int,result.stdout.strip().split(b"|"))
        if timelines!=linked or ranked<1:
            raise ValueError("Restore missing ranked games or contains orphan timelines")
        return dict(timelines=timelines, ranked=ranked)
    finally:
        docker("rm","-f","-v",name,stdout=subprocess.PIPE)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--create",action="store_true")
    mode.add_argument("--verify",type=Path)
    mode.add_argument("--restore-drill",type=Path)
    args=parser.parse_args()
    folder=Path("out/database-backups")
    if args.restore_drill:
        print("Isolated restore verified",drill(args.restore_drill))
    elif args.verify:
        verify(args.verify)
        print("Archive contents readable")
    elif args.create:
        print("Verified backup", backup(folder))
    else:
        print("Space check passed. Database bytes",prepare(folder))
