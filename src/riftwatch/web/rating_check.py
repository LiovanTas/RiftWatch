"""Offline check of RiftScore base weights. Export aggregate metrics only."""
from collections import defaultdict
from statistics import fmean

from riftwatch.web import insights, riftscore


def auc(pairs):
    """Fraction of winner/loser pairs ranked correctly, counting ties as half."""
    groups = defaultdict(lambda: [0, 0])
    for score, win in pairs:
        groups[score][int(win)] += 1
    below = wins = correct = 0
    for score in sorted(groups):
        lost, won = groups[score]
        correct += won * (below + lost / 2)
        below += lost
        wins += won
    return round(correct/(wins*below), 5) if wins and below else None


def compare(rows, table):
    scores = defaultdict(list)
    for row in rows:
        rating = riftscore.rate(row, table, row["tier"])
        if rating:
            equal = round(fmean(rating["parts"].values()))
            scores[row["position"]].append((rating["base"], equal, row["next_win"]))
    return {role: dict(n=len(values), weighted=auc((a,y) for a,b,y in values),
                       equal=auc((b,y) for a,b,y in values))
            for role, values in scores.items()}


def evaluate(conn, patches):
    metrics = {k: insights.METRICS[k] for k in riftscore.LABEL}
    cols = ", ".join(f"percentile_cont(ARRAY[0.2,0.5,0.8]) WITHIN GROUP (ORDER BY {expr})"
                     for expr in metrics.values())
    training = conn.execute(f"""
        SELECT CASE WHEN grouping(b.champion_id)=0 THEN 'champ:' || b.champion_id::text
                    ELSE coalesce(s.tier_bucket, 'ALL') END, b.position, count(*), {cols}
          FROM participant_builds b JOIN match_samples s USING(match_id)
         WHERE b.queue_id=420 AND NOT b.remake AND b.duration_s>900 AND b.position<>''
           AND b.match_id IN (SELECT match_id FROM matches WHERE patch=ANY(%s))
           AND b.game_start + b.duration_s * interval '1 second' <
               (SELECT min(game_start) FROM matches WHERE queue_id=420 AND patch=%s)
         GROUP BY GROUPING SETS ((s.tier_bucket,b.position),(b.position),(b.champion_id,b.position))
         HAVING count(*) >= %s
    """, (patches[:-1], patches[-1], insights.MIN_GAMES)).fetchall()
    table = {(tier, role): {name: (*q, n) for name,q in zip(metrics, quantiles, strict=True)}
             for tier,role,n,*quantiles in training}
    fields = "position champion_id duration_s team_kills kills assists deaths vision_score damage cs tier next_win"
    rows = conn.execute("""
        WITH sequenced AS (
            SELECT b.position,b.champion_id,b.duration_s,b.team_kills,b.kills,b.assists,
                   b.deaths,b.vision_score,b.damage,b.cs,s.tier_bucket,b.game_start,
                   lead(b.win) OVER games AS next_win, lead(b.game_start) OVER games AS next_start,
                   row_number() OVER games AS seq
              FROM participant_builds b JOIN match_samples s USING(match_id)
              JOIN matches m USING(match_id)
             WHERE b.queue_id=420 AND NOT b.remake AND b.duration_s>900 AND b.position<>''
               AND m.patch=%s AND b.puuid<>'' AND b.puuid<>'BOT'
            WINDOW games AS (PARTITION BY b.puuid,b.position ORDER BY b.game_start,b.match_id)
        )
        SELECT position,champion_id,duration_s,team_kills,kills,assists,deaths,vision_score,
               damage,cs,tier_bucket,next_win
          FROM sequenced WHERE seq=1 AND next_start > game_start + duration_s * interval '1 second'
    """, (patches[-1],)).fetchall()
    return dict(train=patches[:-1], test=patches[-1],
                roles=compare((dict(zip(fields.split(), r, strict=True)) for r in rows), table))
