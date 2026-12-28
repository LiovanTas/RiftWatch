"""Draft practice evidence. These summaries never enter the prediction model."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import re
import time

from riftwatch.web.gamedata import plain

_cache = {}
_log = logging.getLogger(__name__)
_TABLE = """
WITH recent AS MATERIALIZED (
    SELECT match_id, duration_s FROM matches
    WHERE queue_id = 420 AND duration_s >= 600
    ORDER BY game_start DESC, match_id LIMIT 6000
), participants AS (
    SELECT duration_s, jsonb_array_elements(m.raw->'info'->'participants') AS p
    FROM (SELECT r.duration_s, m.raw FROM recent r JOIN matches m USING(match_id)) m
)
SELECT (p->>'championId')::int, count(*),
       avg((p->>'physicalDamageDealtToChampions')::float8 * 60/duration_s),
       avg((p->>'magicDamageDealtToChampions')::float8 * 60/duration_s),
       avg((p->>'trueDamageDealtToChampions')::float8 * 60/duration_s),
       avg((p->>'timeCCingOthers')::float8 * 60/duration_s),
       avg((p->>'damageSelfMitigated')::float8 * 60/duration_s),
       count(*) FILTER (WHERE duration_s < 1500),
       count(*) FILTER (WHERE duration_s < 1500 AND (p->>'win')::boolean),
       count(*) FILTER (WHERE duration_s >= 2100),
       count(*) FILTER (WHERE duration_s >= 2100 AND (p->>'win')::boolean)
FROM participants
WHERE NOT coalesce((p->>'gameEndedInEarlySurrender')::boolean, false)
  AND p ?& array['win','championId','physicalDamageDealtToChampions','magicDamageDealtToChampions',
                 'trueDamageDealtToChampions','timeCCingOthers','damageSelfMitigated']
GROUP BY 1 HAVING count(*) >= 50
"""

# Keep spell names for inspection. An unrecognized description means unknown coverage.
_CONTROL = re.compile(r"\b(?:stun|root|snare|charm|taunt|fear|suppress|immobiliz|knock|pull|airborne|sleep)\w*", re.I)
_START = re.compile(r"\b(?:dash|leap|charg|jump|lung|launch|pull|hook|rush|blink)\w*", re.I)
_PEEL = re.compile(r"\b(?:knock\w* (?:\w+ ){0,5}(?:back|away)|push\w*|repel\w*|disengage\w*|interrupt\w*)\b", re.I)


def tools(spells):
    result = dict(control=[], engage=[], peel=[])
    for key, spell in zip("QWER", spells):
        text = plain(spell.get("description") or "")
        name = key + " - " + str(spell.get("name") or key)
        if _CONTROL.search(text):
            result["control"].append(name)
            if _START.search(text):
                result["engage"].append(name)
        if _PEEL.search(text):
            result["peel"].append(name)
    return result


def refresh(pool, gd):
    """Bound the background query and publish only complete in-memory snapshots."""
    global _cache
    if not getattr(gd, "loaded", False):
        return
    if _cache.get("version") == gd.version and time.monotonic() < _cache.get("until", 0):
        return
    stats, spells = {}, {}
    try:
        with pool.connection(timeout=5) as conn, conn.transaction():
            conn.execute("SET TRANSACTION READ ONLY")
            conn.execute("SET LOCAL statement_timeout = '35s'")
            for cid, n, phy, magic, true, cc, soak, sn, sw, ln, lw in conn.execute(_TABLE):
                if None in (phy, magic, true, cc, soak):
                    continue
                stats[cid] = dict(games=n, physical=phy, magic=magic, true=true, cc=cc, soak=soak,
                                  short=sn, short_wins=sw, long=ln, long_wins=lw)
    except Exception as exc:
        _log.warning("Draft sample unavailable (%s)", type(exc).__name__)
        return
    try:
        payload = gd._json("championFull.json", "championFull.json")
        for key, champ in payload["data"].items():
            if champ.get("spells"):
                spells[key] = tools(champ["spells"])
    except Exception as exc:
        _log.warning("Draft spell coverage unavailable (%s)", type(exc).__name__)
    _cache = dict(version=gd.version, until=time.monotonic()+7200, stats=stats, spells=spells)
    project = Path(__file__).resolve().parents[3]
    if (project.parent / "Workspace-RiftWatch.cmd").is_file():
        try:
            (project/"out"/"draft-coverage.json").write_text(json.dumps(dict(
                champions=len(stats), kits=len(spells), version=gd.version,
                observations=sum(r["games"] for r in stats.values()))), encoding="utf8")
        except OSError:
            pass


def team(ids, gd, cache):
    ids = list(dict.fromkeys(ids))
    data = cache.get("stats", {})
    kits = cache.get("spells", {})
    samples = [data[c] for c in ids if c in data]
    roles = {"front": [], "engage": [], "peel": [], "control": []}
    known = 0
    for cid in ids:
        champ = gd.champion(cid)
        if "Tank" in getattr(champ, "tags", []):
            roles["front"].append(champ.name)
        kit = kits.get(getattr(champ, "key", None))
        if kit is None:
            continue
        known += 1
        for kind in ("engage", "peel", "control"):
            roles[kind].extend(champ.name + " " + spell for spell in kit[kind])
    summary = dict(size=len(ids), covered=len(samples), known=known, **roles)
    if not samples:
        return summary
    sums = {k: sum(row[k] for row in samples) for k in ("physical", "magic", "true", "cc", "soak")}
    total = sums["physical"] + sums["magic"] + sums["true"]
    if total:
        physical, magic = (round(100*sums[k]/total, 1) for k in ("physical", "magic"))
        summary["damage"] = [physical, magic, max(0, round(100-physical-magic, 1))]
    summary["cc"] = round(sums["cc"], 1)
    summary["soak"] = round(sums["soak"]/len(samples))
    eligible = [r for r in samples if min(r["short"], r["long"]) >= 30]
    if eligible:
        for duration in ("short", "long"):
            summary[duration] = round(100*sum((r[duration+"_wins"]+20)/(r[duration]+40)
                                              for r in eligible)/len(eligible), 1)
        summary["timed"] = len(eligible)
    return summary


def player_pool(rows, player, gd):
    """Choose reliable role picks before filling any smaller-sample practice slot."""
    if not player:
        return []
    pool = []
    for row in rows:
        champ = row["champion_id"]
        own = player["champs"].get(champ, {})
        n, wins = own.get("role_games", 0), own.get("role_wins", 0)
        if n >= 3:
            pool.append(dict(id=champ, games=n, wins=wins, adjusted=round(100*(wins+10)/(n+20),1),
                             name=gd.champion(champ).name, slug=gd.champion(champ).slug))
    pool.sort(key=lambda p: (p["games"] < 10, -p["adjusted"], -p["games"], p["id"]))
    for i, p in enumerate(pool[:3]):
        p["label"] = "Practice" if p["games"] < 10 else ("Main", "Backup", "Third pick")[i]
    return pool[:3]


def recommendations(draft, ev, result, gd, cache=None):
    cache = _cache if cache is None else cache
    allies = [cid for cid, _ in draft.allies]
    enemies = [cid for cid, _ in draft.enemies]
    candidates = {r["champion_id"]: r for r in result["picks"] + result["yours"]}
    pool = player_pool(result["pool_candidates"], ev.player, gd)
    for r in pool:
        candidates[r["id"]] = {}
    options = []
    for cid in candidates:
        champ = gd.champion(cid)
        n, wins = ev.role_table.get(cid, (0, 0))
        base = (wins+50)/(n+100)
        partners = []
        for ally in allies:
            games, won = ev.pairs.get((cid, ally, True), (0, 0))
            if games >= 30:
                partners.append(dict(name=gd.champion(ally).name, games=games, wins=won,
                                     shift=round(100*(won-base*games)/(games+150), 1)))
        own = ((ev.player or {}).get("champs") or {}).get(cid, {})
        options.append(dict(id=cid, name=champ.name, team=team(allies+[cid], gd, cache),
                            partners=partners, games=own.get("role_games", 0), wins=own.get("role_wins", 0)))
    lane = []
    if ev.lane_opponent:
        for cid, (games, wins) in ev.lane.items():
            n, w = ev.role_table.get(cid, (0, 0))
            if games < 30 or n < 30 or cid in draft.taken:
                continue
            base = (w+50)/(n+100)
            delta = 100*(wins-base*games)/(games+80)
            if delta >= 1:
                lane.append(dict(name=gd.champion(cid).name, slug=gd.champion(cid).slug,
                                 wins=wins, games=games, change=round(delta,1)))
    lane.sort(key=lambda x: (-x["change"], -x["games"], x["name"]))
    practices = []
    if ev.player:
        styles = {}
        for cid, own in ev.player["champs"].items():
            if cid in ev.classes and own.get("role_games", 0):
                style = ev.classes[cid][0]
                styles[style] = styles.get(style, 0) + own["role_games"]
        for row in result["pool_candidates"]:
            cid = row["champion_id"]
            style = ev.classes.get(cid, (None,))[0]
            if (styles.get(style, 0) >= 10 and row["role_games"] < 3 and row["games"] >= 100
                    and all(p["style"] != style for p in practices)):
                c = gd.champion(cid)
                practices.append(dict(name=c.name, slug=c.slug, style=style,
                                      familiar=styles[style], games=row["games"]))
                if len(practices) == 2:
                    break
    return dict(options=options, pool=pool, practices=practices, counters=lane[:3], enemy=team(enemies,gd,cache),
                current=team(allies,gd,cache))


def _plans(ours, theirs):
    """Practice prompts drawn only from the picks already entered."""
    if not ours["size"]:
        return []
    if ours["engage"]:
        start = f"Look for a pick with {ours['engage'][0]} after teammates move into range."
    elif ours["front"]:
        start = f"Let {ours['front'][0]} check entrances before walking into an objective."
    elif ours["peel"]:
        start = f"Hold {ours['peel'][0]} for the first dive and fight on your retreat path."
    else:
        start = "Push the nearest wave first and enter the river together to avoid a blind engage."
    if theirs["engage"]:
        answer = f"Track {theirs['engage'][0]} before stepping forward."
        if ours["peel"]:
            answer += f" Keep {ours['peel'][0]} available to protect a teammate."
    elif theirs["peel"] and ours["engage"]:
        answer = f"Draw out {theirs['peel'][0]} before committing to the fight."
    elif len(theirs["front"]) >= 2:
        answer = "Make room for repeated attacks on the closest tank instead of diving past both."
    elif ours["peel"] and ours["engage"]:
        answer = f"Save {ours['peel'][0]} for the counterattack."
    else:
        answer = "Turn a numbers advantage into a tower or neutral objective before chasing."
    return [start, answer]


def _fit(current, projected, enemy):
    fit = []
    if current["size"] and not current["front"] and projected["front"]:
        fit.append("Adds a first tank")
    if not current["engage"] and projected["engage"]:
        fit.append("Adds an engage option")
    if not current["peel"] and projected["peel"]:
        fit.append("Adds peel against an engage" if enemy["engage"] else "Adds disengage")
    if current.get("damage") and projected.get("damage") and current["covered"] == current["size"] and projected["covered"] == projected["size"]:
        def gap(t):
            return abs(t["damage"][0] - t["damage"][1])
        if gap(current) - gap(projected) >= 10:
            fit.append("Balances damage types")
    return fit


def evaluate_preview(analysis, draft, model):
    from riftwatch.web.pregame import draft_chances

    options = analysis["options"]
    enemy, current = analysis["enemy"], analysis["current"]
    for option in options:
        option["plan"] = _plans(option["team"], enemy)
        option["fit"] = _fit(current, option["team"], enemy)
    by_id = {o["id"]: o for o in options}
    for pick in analysis["pool"]:
        pick["fit"] = by_id[pick["id"]]["fit"]
    if len(draft.allies) != 4 or len(draft.enemies) != 5 or not options:
        return
    analysis["complete"] = True
    allies = [c for c, _ in draft.allies]
    foes = [c for c, _ in draft.enemies]
    catalog = getattr(getattr(model, "catalog", None), "champions", {})
    available = []
    pairs = []
    for option in options:
        own = allies + [option["id"]]
        if len(set(own + foes)) != 10 or not all(c in catalog for c in own + foes):
            continue
        available.append(option)
        pairs.extend([(own, foes), (foes, own)])
    if not pairs:
        return
    try:
        predictions = draft_chances(model, pairs)
    except Exception as exc:
        _log.warning("Draft estimate unavailable (%s)", type(exc).__name__)
        return
    for option, blue, red in zip(available, predictions[::2], predictions[1::2]):
        if 0 <= blue <= 1 and 0 <= red <= 1:
            option["chance"] = round(50 * (blue + 1 - red), 1)
