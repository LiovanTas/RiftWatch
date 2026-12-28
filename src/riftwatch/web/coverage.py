"""Local development diagnostics. Only aggregate counts leave the connection."""
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from riftwatch.web.performance import lane_context


def snapshot(conn):
    groups = conn.execute("""
        SELECT m.patch, m.platform, coalesce(ms.tier_bucket, 'UNKNOWN'), count(*)
          FROM matches m JOIN match_timelines t USING(match_id)
          LEFT JOIN match_samples ms USING(match_id)
         WHERE m.queue_id=420
         GROUP BY 1,2,3 ORDER BY 1,2,3
    """).fetchall()
    sample = conn.execute("""
        SELECT b.match_id, b.participant_id
          FROM matches m JOIN participant_builds b USING(match_id)
          JOIN participant_minute_features f USING(match_id,participant_id)
         WHERE m.queue_id=420 AND b.position='MIDDLE' AND b.team_id=100
           AND f.minute=15 AND f.gold_diff IS NOT NULL
         ORDER BY m.game_start DESC LIMIT 20
    """).fetchall()
    games = [dict(match_id=mid, participant_id=pid) for mid, pid in sample]
    names = SimpleNamespace(champion=lambda _: SimpleNamespace(name=""))
    result = lane_context(conn, games, names)
    return dict(total=sum(row[3] for row in groups),
                groups=[dict(patch=p, region=r, seed_tier=t, games=n) for p,r,t,n in groups],
                middle_sample=len(games), eligible=result["n"] if result else 0)


def validation_window(groups):
    counts = {}
    for group in groups:
        patch = group["patch"]
        if len(patch.split(".")) == 2 and all(x.isdecimal() for x in patch.split(".")):
            counts[patch] = counts.get(patch, 0) + group["games"]
    patches = sorted((p for p,n in counts.items() if n >= 1000),
                     key=lambda p: tuple(map(int, p.split("."))))
    return patches[-4:]


def temporal_check(conn, patches):
    """Train on earlier patches only. Evaluate once per match and role on blue side."""
    if len(patches) < 2:
        return None
    rows = conn.execute("""
        WITH cutoff AS (
            SELECT min(game_start) AS first_game FROM matches
             WHERE queue_id=420 AND patch=%s
        ), samples AS MATERIALIZED (
            SELECT b.position, b.champion_id, b.opponent_champion_id, f.gold_diff,
                   m.patch=%s AS held_out, coalesce(ms.tier_bucket, 'UNKNOWN') AS tier
              FROM matches m JOIN participant_builds b USING(match_id)
              JOIN participant_minute_features f USING(match_id,participant_id)
              LEFT JOIN match_samples ms USING(match_id)
             WHERE m.queue_id=420 AND NOT b.remake AND b.position<>'' AND f.minute=15 AND f.gold_diff IS NOT NULL
               AND ((m.patch=ANY(%s) AND m.game_start + m.duration_s * interval '1 second'
                     < (SELECT first_game FROM cutoff)) OR (m.patch=%s AND b.team_id=100))
        ), strengths AS MATERIALIZED (
            SELECT position, champion_id, sum(gold_diff)::float8/(count(*)+50) AS lead
              FROM samples WHERE NOT held_out
             GROUP BY 1,2 HAVING count(*)>=150
        ), by_tier AS MATERIALIZED (
            SELECT b.position, b.champion_id, b.tier,
                   (sum(b.gold_diff)::float8 + 200 * a.lead) / (count(*) + 200) AS lead
              FROM samples b JOIN strengths a USING (position, champion_id)
             WHERE NOT b.held_out AND b.tier <> 'UNKNOWN'
             GROUP BY b.position, b.champion_id, b.tier, a.lead HAVING count(*) >= 50
        ), held AS (
            SELECT b.position, b.tier, b.gold_diff AS actual, a.lead-d.lead AS estimate,
                   ta.lead-td.lead AS tier_estimate
              FROM samples b
              LEFT JOIN strengths a ON a.position=b.position AND a.champion_id=b.champion_id
              LEFT JOIN strengths d ON d.position=b.position AND d.champion_id=b.opponent_champion_id
              LEFT JOIN by_tier ta ON (ta.position,ta.champion_id,ta.tier)=(b.position,b.champion_id,b.tier)
              LEFT JOIN by_tier td ON (td.position,td.champion_id,td.tier)=(b.position,b.opponent_champion_id,b.tier)
             WHERE b.held_out
        ), errors AS (
            SELECT position, tier, abs(actual) AS baseline, abs(actual-estimate) AS adjusted,
                   abs(actual-tier_estimate) AS tier_error
              FROM held
        )
        SELECT position, tier, count(*), count(adjusted),
               avg(baseline) FILTER (WHERE adjusted IS NOT NULL), avg(adjusted),
               stddev_samp(baseline-adjusted)/sqrt(nullif(count(adjusted),0)),
               count(tier_error), avg(adjusted) FILTER (WHERE tier_error IS NOT NULL),
               avg(tier_error), stddev_samp(adjusted-tier_error)/sqrt(nullif(count(tier_error),0))
          FROM errors GROUP BY GROUPING SETS ((position), (position,tier)) ORDER BY position,tier
    """, (patches[-1], patches[-1], patches[:-1], patches[-1])).fetchall()
    result = dict(train=patches[:-1], test=patches[-1], roles=[], tiers=[])
    for role,tier,n,k,base,mae,se,paired,pooled,ranked,rank_se in rows:
        result["tiers" if tier else "roles"].append(
            dict(role=role, tier=tier, total=n, covered=k,
                 even=float(base) if base is not None else None, adjusted=mae, se=se,
                 paired=paired, pooled=pooled, ranked=ranked, rank_se=rank_se))
    return result


def workspace_check(pool):
    project = Path(__file__).resolve().parents[3]
    if not (project.parent / "Workspace-RiftWatch.cmd").is_file():
        return
    target = project / "out" / "workspace-coverage.json"
    try:
        with pool.connection(timeout=5) as conn, conn.transaction():
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            conn.execute("SET LOCAL statement_timeout = '10s'")
            report = snapshot(conn)
    except Exception as exc:
        report = dict(error=type(exc).__name__)
    if "groups" in report:
        patches = validation_window(report["groups"])
        cache = target.with_name("lane-holdout.json")
        try:
            saved = json.loads(cache.read_text(encoding="utf8")) if cache.exists() else {}
            milestone = report["total"] // 100000
            if len(patches) >= 2 and ("tiers" not in saved or saved.get("train", []) + [saved.get("test")] != patches
                                      or milestone > saved.get("milestone", 0)):
                with pool.connection(timeout=5) as conn, conn.transaction():
                    conn.execute("SET TRANSACTION READ ONLY")
                    conn.execute("SET LOCAL statement_timeout = '75s'")
                    conn.execute("SET LOCAL max_parallel_workers_per_gather = 0")
                    result = temporal_check(conn, patches)
                    result.update(milestone=milestone, timelines=report["total"])
                temp = cache.with_suffix(".tmp")
                temp.write_text(json.dumps(result), encoding="utf8")
                temp.replace(cache)
        except Exception as exc:
            report["validation_error"] = type(exc).__name__
        from riftwatch.web import rating_check, draft_check
        for name, evaluator in (("rating",rating_check), ("draft",draft_check)):
            path = target.with_name(f"{name}-holdout.json")
            try:
                previous = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
                if len(patches)<2 or previous.get("train", []) + [previous.get("test")] == patches:
                    continue
                with pool.connection(timeout=5) as conn, conn.transaction():
                    conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
                    conn.execute("SET LOCAL statement_timeout = '60s'")
                    conn.execute("SET LOCAL max_parallel_workers_per_gather = 0")
                    result = evaluator.evaluate(conn, patches)
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(result), encoding="utf8")
                temp.replace(path)
            except Exception as exc:
                report[name+"_error"] = type(exc).__name__
    report["utc"] = datetime.now(timezone.utc).isoformat()
    try:
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(report), encoding="utf8")
        temp.replace(target)
    except OSError:
        pass
    if "groups" in report:
        from riftwatch.web.action_check import requested_pilot
        requested_pilot(pool, target.parent, patches)
