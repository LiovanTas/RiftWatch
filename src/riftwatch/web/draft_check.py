"""Compare the lane term with champion strength alone on a later patch."""
from collections import Counter, defaultdict
from riftwatch.web.draft import K_STRENGTH, MIN_ROLE_GAMES, MIN_DIRECT, lane_estimate, toward


def compare(rows):
    totals = Counter()
    wins = Counter()
    pairs = {}
    held = []
    for role,champ,foe,test,n,w in rows:
        if test:
            held.append((role,champ,foe,n,w))
        else:
            totals[role,champ] += n
            wins[role,champ] += w
            pairs[role,champ,foe] = n,w
    report = defaultdict(Counter)
    for role,champ,foe,n,w in held:
        item = report[role]
        item["games"] += n
        if totals[role,champ] < MIN_ROLE_GAMES or not foe:
            continue
        base = toward(wins[role,champ], totals[role,champ], .5, K_STRENGTH)
        count, won = pairs.get((role,champ,foe),(0,0))
        adjusted = lane_estimate(base,count,won)
        item["eligible"] += n
        if count >= MIN_DIRECT:
            item["supported"] += n
        for key,p in (("base",base),("adjusted",adjusted)):
            item[key] += w*(1-p)**2 + (n-w)*p**2
    return {role: dict(games=r["games"],eligible=r["eligible"],supported=r["supported"],
                       **{k:r[k]/r["eligible"] if r["eligible"] else None
                          for k in ("base","adjusted")}) for role,r in report.items()}


def evaluate(conn, patches):
    rows=conn.execute("""
        SELECT b.position, b.champion_id, b.opponent_champion_id, m.patch=%s AS test,
               count(*), sum(b.win::int)
          FROM participant_builds b JOIN matches m USING(match_id)
         WHERE b.queue_id=420 AND NOT b.remake AND b.position<>''
           AND ((m.patch=ANY(%s) AND m.game_start+m.duration_s*interval '1 second'
                 < (SELECT min(game_start) FROM matches WHERE queue_id=420 AND patch=%s))
                OR (m.patch=%s AND b.team_id=100))
         GROUP BY 1,2,3,4
    """, (patches[-1],patches[:-1],patches[-1],patches[-1])).fetchall()
    return dict(train=patches[:-1],test=patches[-1],roles=compare(rows))
