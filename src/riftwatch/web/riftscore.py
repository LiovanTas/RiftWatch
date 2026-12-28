"""Role and champion benchmarks for ranked solo. No rank or future win prediction."""
from math import tanh
from statistics import fmean, pstdev
from riftwatch.web import insights

LADDER = ("IRON","BRONZE","SILVER","GOLD","PLATINUM","EMERALD","DIAMOND","MASTER_PLUS")
LABEL = {"cs_min":"Farm", "vision_min":"Vision", "deaths_10":"Survival", "kp":"Fight participation", "dmg_min":"Damage"}
STYLE = {"cs_min":"Efficient farmer", "vision_min":"Vision specialist", "deaths_10":"Safe playmaker",
         "kp":"Teamfighter", "dmg_min":"Damage dealer"}
PRACTICE = {"cs_min":"Check the next wave or camp before leaving for a fight.",
            "vision_min":"Place a ward on the approach before the next objective spawns.",
            "deaths_10":"Review the minute before your first death. Check which enemies were missing.",
            "kp":"Check your teammates' positions before taking the next wave.",
            "dmg_min":"Review the first teamfight and find a safe angle to hit the closest target."}


def scaled(x, distribution):
    low, mid, high, _ = distribution
    width = high-mid if x >= mid else mid-low
    if width <= 0:
        return 50 if x == mid else (80 if x > mid else 20)
    return max(0, min(100, 50 + 30*(x-mid)/width))


# Heuristic weights, not probabilities. Missing measures are left out and weights renormalized.
WEIGHTS = {
    "TOP": {"cs_min": 1.3, "deaths_10": 1.2},
    "JUNGLE": {"kp": 1.5, "vision_min": 1.3},
    "MIDDLE": {"dmg_min": 1.4, "kp": 1.2},
    "BOTTOM": {"dmg_min": 1.5, "cs_min": 1.4},
    "UTILITY": {"vision_min": 1.6, "kp": 1.4, "dmg_min": .6},
}


def rate(row, table, tier):
    role = row["position"]
    used, peers = insights._baseline(table, tier, role)
    if not peers or peers["cs_min"][3] < insights.MIN_GAMES:
        return None
    mins = row["duration_s"]/60
    champ = table.get(("champ:"+str(row["champion_id"]), role))
    adjusted = bool(champ and champ["cs_min"][3] >= insights.MIN_GAMES)
    raw = {"kp": (row["kills"]+row["assists"])/max(1,row["team_kills"]),
           "vision_min": row["vision_score"]/mins, "dmg_min": row["damage"]/mins,
           "deaths_10": 10*row["deaths"]/mins}
    if role != "UTILITY":
        raw["cs_min"] = row["cs"]/mins
    if not row["team_kills"]:
        raw.pop("kp")
    components = {}
    for key,x in raw.items():
        score = scaled(x, peers[key])
        if adjusted:
            score = .75*score + .25*scaled(x, champ[key])
        components[key] = 100-score if key=="deaths_10" else score
    weights = WEIGHTS.get(role, {})
    base = fmean(list(components.values()), weights=[weights.get(k, 1.) for k in components])
    # Compare only with this player's teammates, excluding the pregame draft.
    gap = row.get("swing_gap")
    impact = None if gap is None else 50 + 50*tanh(gap / 10)
    score = base if impact is None else .8*base + .2*impact
    return dict(score=round(score), base=round(base), impact=None if impact is None else round(impact),
                parts=components, tier=used, adjusted=adjusted)


def comparison(row):
    minutes = row["duration_s"] / 60
    return {
        "CS / min": round(row["cs"] / minutes, 1) if row["position"] != "UTILITY" else None,
        "Vision / min": round(row["vision_score"] / minutes, 2),
        "Deaths / 10 min": round(row["deaths"] * 10 / minutes, 1),
        "Kill participation": round(100 * (row["kills"] + row["assists"]) / row["team_kills"])
                              if row["team_kills"] else None,
        "Damage / min": round(row["damage"] / minutes),
    }


def development(games):
    """Compare the same role across adjacent weeks and rank established champion pools."""
    from collections import Counter
    from riftwatch.web.gamedata import POSITIONS

    role = Counter(g["position"] for g in games[:20]).most_common(1)[0][0]
    same = [g for g in games if g["position"] == role]
    current = [g for g in same if 0 <= g["age_days"] < 7]
    before = [g for g in same if 7 <= g["age_days"] < 14]
    skills = []
    for key, label in LABEL.items():
        now = [g["parts"][key] for g in current if key in g["parts"]]
        old = [g["parts"][key] for g in before if key in g["parts"]]
        if min(len(now), len(old)) >= 5:
            skills.append(dict(label=label, score=round(fmean(now)), prior=round(fmean(old)),
                               delta=round(fmean(now))-round(fmean(old)), n=len(now), prev=len(old)))
    from riftwatch.web.performance import pool_report
    pool = pool_report(same, LABEL, PRACTICE)
    return dict(role=POSITIONS.get(role, role), skills=skills, pool=pool[:3],
                losing=[g for g in games[:20] if not g["win"]])


def summarize(rows, table, tier, *, section=None, selected=None, conn=None, version_id=None, gd=None):
    games = []
    for row in rows:
        result = rate(row, table, tier)
        if result:
            games.append(dict(row, **result))
    if len(games) < 3:
        return None
    if section:
        from riftwatch.web import performance
        result = performance.profile(games, selected, LABEL, PRACTICE, STYLE)
        if section == "performance":
            sample = [g for g in games if g["position"] == result["role"]][:20]
            result["phases"] = performance.phases(conn, sample, version_id)
            result["lane"] = performance.lane_context(conn, sample, gd)
        return result
    current = [g for g in games if g["age_days"] < 7]
    prev = [g for g in games if 7 <= g["age_days"] < 14]
    recent = games[:20]
    parts = {}
    for key in LABEL:
        scores = [g["parts"][key] for g in recent if key in g["parts"]]
        if len(scores) >= max(3,len(recent)/2):
            parts[key] = round(fmean(scores))
    strongest, focus = max(parts, key=parts.get), min(parts, key=parts.get)
    def avg(items):
        return round(fmean(g["score"] for g in items)) if len(items)>=3 else None
    next_rank = None
    if tier in LADDER[:-1] and len(recent)>=5:
        target = LADDER[LADDER.index(tier)+1]
        higher = [rate(g,table,target) for g in recent]
        if all(g and g["tier"]==target for g in higher):
            next_rank = dict(tier=insights.TIER_NAME[target],score=avg(higher))
    impact_games = [g for g in recent if g["impact"] is not None]
    spread = round(pstdev(g["score"] for g in recent)) if len(recent) >= 5 else None
    review = development(games)
    losses = review.pop("losing")
    review["loss_score"] = avg(losses)
    review["loss_count"] = len(losses)
    return dict(review=review, impact_count=len(impact_games), spread=spread, base=round(fmean(g["base"] for g in recent)),
                score=avg(recent), count=len(recent), style=STYLE[strongest] if parts[strongest]>=60 else None,
                focus=LABEL[focus], practice=PRACTICE[focus],
                components=[(LABEL[k],v) for k,v in sorted(parts.items(), key=lambda x:-x[1])],
                week=avg(current), last=avg(prev), week_count=len(current), next=next_rank,
                adjusted=sum(g["adjusted"] for g in recent),
                tiers=", ".join(sorted({("all ranked" if g["tier"]=="ALL" else insights.TIER_NAME[g["tier"]]) for g in recent})),
                points=[dict(score=g["score"], base=g["base"], impact=g["impact"], role=g["position"],
                             metrics=comparison(g), match=g.get("match_id"), name=g["name"], date=g["game_start"].strftime("%b %d"),
                             result="Victory" if g["win"] else "Defeat", age=g["age_days"])
                        for g in reversed(recent)])


def build(conn, gd, puuid, tier, champion_id=None, win_model=None, *, section=None, selected=None):
    where = "AND champion_id = %s" if champion_id else ""
    rows = conn.execute(f"""
        SELECT match_id, participant_id, champion_id, position, duration_s, team_kills, kills, assists, deaths, vision_score,
               damage, cs, game_start, win, floor(extract(epoch FROM now()-game_start)/86400)::int
        FROM participant_builds WHERE puuid=%s AND queue_id=420 AND NOT remake
          AND duration_s>900 AND position<>'' {where}
        ORDER BY game_start DESC LIMIT 200""", (puuid, champion_id) if champion_id else (puuid,))
    fields = "match_id participant_id champion_id position duration_s team_kills kills assists deaths vision_score damage cs game_start win age_days".split()
    sample = [dict(zip(fields, row, strict=True),name=gd.champion(row[2]).name) for row in rows]
    version_id = None
    if sample and win_model is not None:
        from riftwatch.winprob.swing import version
        # One bounded batch; never recompute a missing timeline while rendering the profile.
        version_id = version(win_model)
        gaps = dict(conn.execute("""
            WITH team AS (
              SELECT ps.match_id, b.puuid, ps.total - ps.draft AS play,
                     avg(ps.total - ps.draft) OVER side AS average, count(*) OVER side AS members
                FROM player_swing ps JOIN participant_builds b USING (match_id, participant_id)
               WHERE ps.match_id = ANY(%s) AND ps.version = %s
              WINDOW side AS (PARTITION BY ps.match_id, b.team_id)
            ) SELECT match_id, play - average FROM team WHERE puuid=%s AND members=5
        """, ([r["match_id"] for r in sample], version_id, puuid)).fetchall())
        for row in sample:
            row["swing_gap"] = gaps.get(row["match_id"])
    return summarize(sample, insights.baselines(conn), tier, section=section, selected=selected,
                     conn=conn, version_id=version_id, gd=gd)
