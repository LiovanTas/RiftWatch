"""Bounded workspace-only pilot. Never writes model files or participant data."""
from collections import defaultdict
from datetime import timedelta
import json
import time


def sample_ids(conn, patches):
    rows = []
    for patch, limit in zip(patches,(320,135,180),strict=True):
        rows.append(conn.execute("""
            SELECT m.match_id, m.game_start, m.duration_s
              FROM matches m JOIN match_timelines t USING(match_id)
             WHERE m.queue_id=420 AND m.patch=%s AND m.duration_s>=1200
             ORDER BY hashtext(m.match_id), m.match_id LIMIT %s
        """,(patch,limit)).fetchall())
    return rows


def run(pool, patches):
    import pandas as pd
    from riftwatch.ml.situations import examples
    from riftwatch.ml.action_balance import evaluate_frame
    from riftwatch.db import repo
    roles = ("TOP","JUNGLE","MIDDLE","BOTTOM","UTILITY")
    started = time.monotonic()
    with pool.connection(timeout=3) as conn, conn.transaction():
        conn.execute("SET TRANSACTION READ ONLY")
        conn.execute("SET LOCAL statement_timeout = '5s'")
        groups=sample_ids(conn,patches)
    if any(len(g)<50 for g in groups):
        return dict(status="insufficient matches")
    data=defaultdict(list)
    counts={}
    for index,group in enumerate(groups):
        patch=patches[index]
        counts[patch]=0
        cutoff=min(g[1] for g in groups[index+1]) if index<2 else None
        for mid,start,seconds in group:
            end=start+timedelta(seconds=seconds)
            if cutoff and end>=cutoff:
                continue
            if time.monotonic()-started>180:
                return dict(status="time limit",games=counts)
            with pool.connection(timeout=3) as conn, conn.transaction():
                conn.execute("SET TRANSACTION READ ONLY")
                conn.execute("SET LOCAL statement_timeout = '4s'")
                match=repo.get_match(conn,mid)
                timeline=repo.get_timeline(conn,mid)
            if not match or not timeline:
                continue
            try:
                sample={role:[dict(e.row(),patch=patch,game_start=start,game_end=end)
                              for e in examples(match,timeline,role) if e.minute<=15]
                        for role in roles}
            except (ValueError,KeyError,IndexError,TypeError):
                continue
            if any(len({r["participant_id"] for r in vals})!=2 for vals in sample.values()):
                continue
            for role,vals in sample.items():
                data[role].extend(vals)
            counts[patch]+=1
    results={}
    for role in roles:
        try:
            results[role]=evaluate_frame(pd.DataFrame(data.pop(role)),patches=patches)
        except ValueError as exc:
            results[role]=dict(status="insufficient coverage",
                               unseen=str(exc)=="Action absent from training")
    return dict(status="finished",games=counts,roles=results)


def requested_pilot(pool, folder, patches):
    flag=folder/"run-action-pilot"
    if not flag.is_file() or len(patches)<3:
        return
    target=folder/"action-pilot.json"
    running=folder/"action-pilot.running"
    try:
        flag.rename(running)
    except OSError:
        return
    try:
        try:
            result=run(pool,patches[-3:])
        except Exception as exc:
            result=dict(status="failed",error=type(exc).__name__)
        temp=target.with_suffix(".tmp")
        temp.write_text(json.dumps(result,allow_nan=False),encoding="utf8")
        temp.replace(target)
    finally:
        running.unlink(missing_ok=True)
