"""Descriptive, role-specific performance summaries. All games are newest first."""
from collections import Counter
from math import isfinite
from statistics import fmean, median, pstdev

from riftwatch.web.gamedata import POSITIONS

PHASES = (("Early", 0, 15), ("Mid", 15, 25), ("Late", 25, None))


def phase_changes(line, draft, seconds):
    """The model assigns events to floor(timestamp / minute), including the finish."""
    if not isinstance(line, list) or not line or draft is None or seconds <= 0:
        return {}
    if not all(isinstance(v, (float, int)) and isfinite(v) for v in [draft, *line]):
        return {}
    elapsed = seconds / 60
    if len(line) < int(elapsed) or len(line) > int(elapsed) + 2:
        return {}
    result = {}
    for label, start, end in PHASES:
        minutes = min(elapsed, end or elapsed) - start
        if minutes < 3:
            continue
        before = line[start - 1] if start else draft
        after = line[end - 1] if end and elapsed >= end else line[-1]
        result[label] = (float(after)-float(before), minutes)
    return result


def phases(conn, games, version):
    if not version or not games:
        return []
    # Extract only the requested player's cumulative line. No raw timelines or inference.
    lines = conn.execute("""
        SELECT m.match_id, m.data->'players'->(p.pid::text)->'line', s.draft
          FROM unnest(%s::text[], %s::int[]) AS p(mid, pid)
          JOIN match_swing m ON m.match_id=p.mid
          JOIN player_swing s ON s.match_id=p.mid AND s.participant_id=p.pid
         WHERE m.version=%s AND s.version=m.version
    """, ([g["match_id"] for g in games], [g["participant_id"] for g in games],version))
    durations = {g["match_id"]:g["duration_s"] for g in games}
    records = [phase_changes(line, float(draft) if draft is not None else None, durations[mid])
               for mid,line,draft in lines]
    result = []
    for label,start,end in PHASES:
        values = [row[label] for row in records if label in row]
        value = None
        if len(values) >= 5:
            value = round(10*sum(v for v,_ in values)/sum(t for _,t in values),1)
        result.append(dict(label=label, span=f"{start}-{end} min" if end else "25+ min",
                           games=len(values), value=value))
    return result


def lane_report(rows, names):
    """Compare gold leads with the difference between two shrunken champion strengths."""
    result = []
    for mid, champ, foe, actual, own, enemy, own_n, enemy_n in rows:
        if None in (actual, own, enemy, own_n, enemy_n) or min(own_n, enemy_n) < 150:
            continue
        expected = float(own) - float(enemy)
        result.append(dict(mid=mid, name=names(champ), opponent=names(foe), actual=int(actual),
                           expected=round(expected), edge=round(actual-expected),
                           games=min(own_n, enemy_n)))
    if not result:
        return None
    n = len(result)
    return dict(n=n, examples=result, ahead=sum(g["edge"] > 0 for g in result),
                mean=round(fmean(g["edge"] for g in result)) if n >= 5 else None)


def lane_context(conn, sample, gd):
    if not sample or conn is None or gd is None:
        return None
    rows = conn.execute("""
        WITH selected AS (
            SELECT b.match_id, b.participant_id, b.position, b.champion_id, b.team_id, p.seq
            FROM unnest(%s::text[], %s::int[]) WITH ORDINALITY AS p(mid,pid,seq)
            JOIN participant_builds b ON b.match_id=p.mid AND b.participant_id=p.pid
        ), opponents AS (
            SELECT b.match_id, min(o.champion_id) AS foe
              FROM selected b JOIN participant_builds o
                ON o.match_id=b.match_id AND o.team_id<>b.team_id AND o.position=b.position
             GROUP BY b.match_id HAVING count(*)=1
        )
        SELECT b.match_id, b.champion_id, o.foe, f.gold_diff, a.strength, d.strength, a.n, d.n
          FROM selected b JOIN opponents o USING(match_id)
          JOIN participant_minute_features f USING(match_id,participant_id)
          JOIN lane_strength a ON a.champion_id=b.champion_id AND a.role=b.position
              AND a.minute=15 AND a.metric='gold_diff'
          JOIN lane_strength d ON d.champion_id=o.foe AND d.role=b.position
              AND d.minute=15 AND d.metric='gold_diff'
         WHERE f.minute=15 AND f.gold_diff IS NOT NULL ORDER BY b.seq
    """, ([g["match_id"] for g in sample], [g["participant_id"] for g in sample]))
    return lane_report(rows, lambda cid: gd.champion(cid).name)


ROLE_PRACTICE = {
    ("JUNGLE", "cs_min"): "After each recall, choose a camp route that ends near the next objective. Check where a detour cost you a camp.",
    ("JUNGLE", "kp"): "Before your next clear, check which lane can follow a gank. Path toward that lane and reassess before committing.",
    ("TOP", "kp"): "Before pushing a side wave, check the next objective and whether you can join in time.",
    ("MIDDLE", "vision_min"): "After pushing a wave, ward the river entrance on the side you plan to play toward.",
    ("BOTTOM", "cs_min"): "Review your first recall. Check whether pushing the wave first would have saved minions without risking a death.",
    ("BOTTOM", "deaths_10"): "Pause before your first teamfight death. Identify the enemy engage spell and a position outside its reach.",
    ("UTILITY", "vision_min"): "Before the next objective, refill wards early and enter river with a teammate.",
    ("UTILITY", "kp"): "Before roaming, check that your lane partner can safely collect the wave. Move with your jungler when possible.",
}


def practice_check(sample, key):
    """Use a player's prior five valid games to set a target for the latest five."""
    units = {"cs_min":"CS/min", "kp":"% kill participation", "vision_min":"vision/min",
             "deaths_10":"deaths per 10 min", "dmg_min":"damage/min"}
    if key not in units:
        return None
    observations = []
    for g in sample:
        if key not in g["parts"] or not g.get("duration_s"):
            continue
        minutes = g["duration_s"]/60
        if key == "kp":
            if not g.get("team_kills"):
                continue
            value = 100*(g["kills"]+g["assists"])/g["team_kills"]
        elif key == "deaths_10":
            value = 10*g["deaths"]/minutes
        else:
            field = {"cs_min":"cs", "vision_min":"vision_score", "dmg_min":"damage"}[key]
            value = g[field]/minutes
        if isfinite(value):
            observations.append((round(value, 2), g.get("match_id")))
        if len(observations) == 15:
            break
    if len(observations) < 10:
        return None
    recent = observations[:5]
    lower = key == "deaths_10"
    prior = median(v for v,_ in observations[5:10])
    current = median(v for v,_ in recent)
    best = (min if lower else max)(recent, key=lambda x:x[0])
    if (not lower and prior <= 0) or (key=="kp" and prior>100):
        return None
    retention = None
    if len(observations)==15:
        target = median(v for v,_ in observations[10:])
        if (lower or target>0) and (key!="kp" or target<=100):
            def successes(block):
                return sum(v<=target if lower else v>=target for v,_ in block)
            before, after = successes(observations[5:10]), successes(recent)
            label = ("Maintained" if before>=3 else "Newly reached") if after>=3 else (
                "Slipped" if before>=3 else "Still practising")
            retention = dict(target=target, before=before, after=after, label=label)
    return dict(retention=retention, prior=round(prior,2), current=round(current,2), unit=units[key],
                hits=sum(v<=prior if lower else v>=prior for v,_ in recent),
                direction="at most" if lower else "at least", example=best[1])


def pool_report(games, labels, practice):
    """Rank recent, role-specific champion experience with a neutral prior."""
    from collections import defaultdict
    groups = defaultdict(list)
    for game in games:
        if 0 <= game["age_days"] < 60:
            groups[game["champion_id"]].append(game)
    pool = []
    for sample in groups.values():
        n = len(sample)
        if n < 8:
            continue
        wins = sum(g["win"] for g in sample)
        stats = (sum(g["base"] for g in sample) + 600)/(n+12)
        wr = 100*(wins+6)/(n+12)
        scores = {}
        for key in labels:
            values = [g["parts"][key] for g in sample if key in g["parts"]]
            if len(values)>=8:
                scores[key] = (sum(values)+600)/(len(values)+12)
        focus = min(scores,key=scores.get) if scores else None
        best = max(scores,key=scores.get) if scores else None
        review = min((g for g in sample if focus in g["parts"]),
                     key=lambda g:g["parts"][focus], default=None)
        pool.append(dict(name=sample[0]["name"], games=n, wins=wins, rank=.6*stats+.4*wr,
                         score=round(stats), adjusted_wr=round(wr),
                         strength=labels[best] if best and scores[best]>=52 else None,
                         focus=labels[focus] if focus and scores[focus]<48 else None,
                         check=practice_check(sample, focus) if focus and scores[focus]<48 else None,
                         advice=ROLE_PRACTICE.get((sample[0].get("position"), focus), practice.get(focus)),
                         review=review.get("match_id") if review else None))
    return sorted(pool,key=lambda c:(-c["rank"],-c["games"],c["name"]))[:3]


def profile(games, selected, labels, practice, styles):
    counts = Counter(g["position"] for g in games)
    role = selected if selected in counts else counts.most_common(1)[0][0]
    same = [g for g in games if g["position"] == role]
    recent = same[:20]
    skills = []
    for key,label in labels.items():
        scores = [g["parts"][key] for g in recent if key in g["parts"]]
        if len(scores) >= 5:
            skills.append(dict(label=label, key=key, n=len(scores), value=round(fmean(scores)),
                               advice=practice[key], style=styles[key]))
    skills.sort(key=lambda s: -s["value"])
    style = "Building your profile" if len(recent)<10 else "Balanced"
    if len(recent)>=10 and skills and skills[0]["n"]>=10 and skills[0]["value"]>=60:
        style = skills[0]["style"]
    blocks = []
    for i in range(0, min(len(same),60)-4,5):
        chunk = same[i:i+5]
        blocks.append(dict(date=chunk[0]["game_start"].strftime("%b %d"),
                           score=round(fmean(g["score"] for g in chunk)), wins=sum(g["win"] for g in chunk),
                           games=[dict(mid=g.get("match_id"), name=g["name"], score=g["score"],
                                       date=g["game_start"].strftime("%b %d"), win=g["win"]) for g in chunk]))
    prior, current = same[10:20], same[:10]
    change = None
    if len(prior)==10:
        change = round(fmean(g["score"] for g in current)-fmean(g["score"] for g in prior))
    best = max(recent, key=lambda g:g["score"])
    sample = [g["score"] for g in recent]
    return dict(pool=pool_report(same, labels, practice), role=role, name=POSITIONS.get(role,role), count=len(recent), total=len(same),
                roles=[(k,POSITIONS.get(k,k),n) for k,n in counts.most_common()],
                skills=skills, style=style, blocks=blocks, change=change, best=best,
                median=round(median(sample)) if len(sample)>=5 else None,
                spread=round(pstdev(sample)) if len(sample)>=5 else None,
                focus=skills[-1] if skills and skills[-1]["value"]<50 else None)
