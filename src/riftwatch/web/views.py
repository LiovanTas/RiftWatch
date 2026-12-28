"""View models for the website's player pages: the summoner header, ranked cards, match
history rows, a game's full scoreboard, champion statistics, recently-played-with.

Everything reads ``participant_builds`` (one row per player per game, see stats.extract),
so a profile is a handful of indexed queries; only an expanded game reads its timeline.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from statistics import fmean
from typing import Any
from urllib.parse import quote

import psycopg
from psycopg.rows import dict_row

from riftwatch.web.honours import honours, timeline_tags

from riftwatch.riot.api import QUEUE_NAMES
from riftwatch.web import insights
from riftwatch.web.gamedata import POSITIONS, GameData
from riftwatch.web import swingview
from riftwatch.winprob import swing as swing_calc

QUEUE_FILTERS = {"all": None, "solo": 420, "flex": 440, "normal": 400}
QUEUE_SHORT = {420: "Ranked Solo", 440: "Ranked Flex", 400: "Normal Draft"}
SHARDS = {5001: "Health Scaling", 5002: "Armor", 5003: "Magic Resist", 5005: "Attack Speed",
          5007: "Ability Haste", 5008: "Adaptive Force", 5010: "Move Speed", 5011: "Health",
          5013: "Tenacity and Slow Resist"}
MULTIKILL = {5: "Penta Kill", 4: "Quadra Kill", 3: "Triple Kill", 2: "Double Kill"}


def path_id(name: str, tag: str) -> str:
    return quote(f"{name}-{tag}", safe="")


def ago(when: datetime) -> str:
    seconds = (datetime.now(UTC) - when).total_seconds()
    for unit, size, word in (("y", 31_536_000, "year"), ("mo", 2_592_000, "month"),
                             ("d", 86400, "day"), ("h", 3600, "hour"), ("m", 60, "minute")):
        if seconds >= size:
            n = int(seconds // size)
            return f"{n} {word}{'s' if n != 1 else ''} ago"
    return "just now"


def clock(seconds: int) -> str:
    return f"{seconds // 60}m {seconds % 60:02d}s"


def kda_ratio(k: float, d: float, a: float) -> str:
    return "Perfect" if d == 0 else f"{(k + a) / d:.2f}"


def _rows(conn: psycopg.Connection, sql: str, params: tuple) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(sql, params).fetchall()


# -- header and ranks ---------------------------------------------------------------------

def header(conn: psycopg.Connection, gd: GameData, account: dict) -> dict:
    latest = conn.execute(
        """SELECT profile_icon, summoner_level, game_start FROM participant_builds
            WHERE puuid = %s ORDER BY game_start DESC LIMIT 1""", (account["puuid"],)).fetchone()
    updated = conn.execute("SELECT updated_at FROM accounts WHERE puuid = %s",
                           (account["puuid"],)).fetchone()
    return {"name": account["game_name"], "tag": account["tag_line"],
            "platform": account["platform"],
            "icon": gd.profile_icon(latest[0] if latest else None),
            "level": latest[1] if latest else None,
            "updated": ago(updated[0]) if updated else None}


def rank_card(snapshot: dict | None, gd: GameData) -> dict | None:
    if not snapshot:
        return None
    games = snapshot["wins"] + snapshot["losses"]
    apex = snapshot["tier"] in ("MASTER", "GRANDMASTER", "CHALLENGER")
    return {"tier": snapshot["tier"].title(), "division": "" if apex else snapshot["division"] or "",
            "lp": snapshot["lp"], "wins": snapshot["wins"], "losses": snapshot["losses"],
            "games": games, "win_rate": round(100 * snapshot["wins"] / games) if games else 0,
            "emblem": gd.tier_emblem(snapshot["tier"]), "crest": gd.tier_crest(snapshot["tier"]),
            "key": snapshot["tier"].lower()}


# -- match history ------------------------------------------------------------------------

def _scores(players: list[dict]) -> dict[int, float]:
    """A 0-10 performance score per player, standardised within the game: KDA, kill share,
    damage, gold, farm and vision per minute, deaths against. The best on the winning team is
    the MVP; the best on the losing team, the ACE."""
    if not players:
        return {}
    minutes = max(1.0, players[0]["duration_s"] / 60)

    def feats(p: dict) -> list[float]:
        kp = (p["kills"] + p["assists"]) / max(1, p["team_kills"])
        return [min(10.0, (p["kills"] + p["assists"]) / max(1, p["deaths"])), kp,
                p["damage"] / minutes, p["gold"] / minutes, p["cs"] / minutes,
                p["vision_score"] / minutes, -p["deaths"]]

    weights = [1.4, 1.2, 1.0, 0.8, 0.5, 0.5, 0.8]
    table = [feats(p) for p in players]
    cols = list(zip(*table, strict=True))
    stats = [(fmean(c), (fmean((x - fmean(c)) ** 2 for x in c)) ** 0.5 or 1.0) for c in cols]
    raw = {p["participant_id"]: sum(w * (x - m) / s for w, x, (m, s) in zip(weights, f, stats, strict=True))
           + (0.6 if p["win"] else 0.0) for p, f in zip(players, table, strict=True)}
    lo, hi = min(raw.values()), max(raw.values())
    return {pid: round(3 + 7 * (v - lo) / (hi - lo), 1) if hi > lo else 5.0
            for pid, v in raw.items()}


def _player_view(p: dict, gd: GameData, region: str) -> dict:
    champ = gd.champion(p["champion_id"])
    minutes = max(1.0, p["duration_s"] / 60)
    items = [{"id": i, "icon": gd.item_icon(i), "name": (gd.item(i).name if gd.item(i) else ""),
              "text": (gd.item(i).text if gd.item(i) else "")} for i in p["items"]]
    return {
        "participant_id": p["participant_id"], "puuid": p["puuid"],
        "name": p["riot_name"] or "Unknown", "tag": p["riot_tag"] or "",
        "url": (f"/players/{region}/{path_id(p['riot_name'], p['riot_tag'])}"
                if p["riot_name"] and p["riot_tag"] else None),
        "team_id": p["team_id"], "position": p["position"],
        "position_name": POSITIONS.get(p["position"], ""),
        "champion": champ.name, "champion_slug": champ.slug,
        "champion_icon": gd.champion_icon(p["champion_id"]), "level": p["champ_level"],
        "kills": p["kills"], "deaths": p["deaths"], "assists": p["assists"],
        "kda": kda_ratio(p["kills"], p["deaths"], p["assists"]),
        "kp": round(100 * (p["kills"] + p["assists"]) / max(1, p["team_kills"])),
        "cs": p["cs"], "cs_min": round(p["cs"] / minutes, 1), "gold": p["gold"],
        "damage": p["damage"], "damage_taken": p["damage_taken"],
        "vision": p["vision_score"], "wards_placed": p["wards_placed"],
        "wards_killed": p["wards_killed"], "control_wards": p["control_wards"],
        "items": items[:6], "trinket": items[6] if len(items) > 6 else None,
        "spells": [{"icon": gd.spell_icon(s), "name": gd.spell_name(s),
                    "text": gd.spells.get(s, {}).get("text", "")} for s in p["spells"]],
        "keystone": {"icon": gd.rune_icon(p["keystone"]), "name": gd.rune_name(p["keystone"]),
                     "text": gd.runes.get(p["keystone"] or 0, {}).get("text", "")},
        "sub_style": {"icon": gd.rune_icon(p["sub_style"]), "name": gd.rune_name(p["sub_style"])},
        "multikill": MULTIKILL.get(min(p["largest_multikill"], 5)) if p["largest_multikill"] >= 2 else None,
        "win": p["win"],
    }


def player_tier(conn: psycopg.Connection, puuid: str) -> str:
    """The insights tier bucket for a player, from their latest solo/duo rank."""
    from riftwatch.db import repo

    snapshot = repo.latest_rank(conn, puuid)
    return insights.bucket(snapshot["tier"] if snapshot else None)


def match_rows(conn: psycopg.Connection, gd: GameData, puuid: str, region: str,
               queue: str = "all", limit: int = 20, offset: int = 0,
               tier: str | None = None, champion_id: int | None = None, win_model=None) -> list[dict]:
    """The player's games, newest first, as match-history rows, each with a few notes on
    what went well and what didn't (see insights) and, when the win-probability model is
    trained, the player's Swing."""
    queue_id = QUEUE_FILTERS.get(queue)
    tier = tier or player_tier(conn, puuid)
    table = insights.baselines(conn)
    where, params = ["puuid = %s"], [puuid]
    if queue_id:
        where.append("queue_id = %s")
        params.append(queue_id)
    if champion_id:
        where.append("champion_id = %s")
        params.append(champion_id)
    mine = _rows(conn, f"""
        SELECT * FROM participant_builds WHERE {' AND '.join(where)}
         ORDER BY game_start DESC LIMIT %s OFFSET %s""", (*params, limit, offset))
    if not mine:
        return []
    everyone: dict[str, list[dict]] = defaultdict(list)
    for p in _rows(conn, "SELECT * FROM participant_builds WHERE match_id = ANY(%s) "
                         "ORDER BY participant_id", ([m["match_id"] for m in mine],)):
        everyone[p["match_id"]].append(p)
    # Lane leads at 10 and 15 minutes from the stored per-minute features (no timeline read).
    leads: dict[str, dict[int, dict]] = defaultdict(dict)
    for match_id, minute, gold, gold_diff, cs_diff, xp_diff in conn.execute(
            """SELECT f.match_id, f.minute, f.gold, f.gold_diff, f.cs_diff, f.xp_diff
                 FROM participant_minute_features f
                 JOIN participant_builds b ON b.match_id = f.match_id AND b.participant_id = f.participant_id
                WHERE b.puuid = %s AND f.match_id = ANY(%s) AND f.minute IN (10, 15)
                  AND f.gold_diff IS NOT NULL""", (puuid, [m["match_id"] for m in mine])):
        leads[match_id][minute] = {"gold": gold_diff, "me_gold": gold, "opp_gold": gold - gold_diff,
                                   "cs": cs_diff or 0, "xp": xp_diff or 0}
    # Each team's gold at 15 minutes, for comebacks and thrown leads.
    team15: dict[str, dict[int, int]] = defaultdict(dict)
    for match_id, team_id, gold in conn.execute(
            """SELECT b.match_id, b.team_id, sum(f.gold) FROM participant_minute_features f
                 JOIN participant_builds b ON b.match_id = f.match_id AND b.participant_id = f.participant_id
                WHERE f.match_id = ANY(%s) AND f.minute = 15 GROUP BY 1, 2""",
            ([m["match_id"] for m in mine],)):
        team15[match_id][team_id] = gold
    swings = swing_calc.for_matches(conn, win_model, [m["match_id"] for m in mine if not m["remake"]],
                                    lambda cid: gd.champion(cid).name)
    out = []
    for m in mine:
        players = everyone[m["match_id"]]
        game_sw = swings.get(m["match_id"]) or {}
        sw = game_sw.get("players", {}).get(str(m["participant_id"]))
        scores = _scores(players)
        me = _player_view(m, gd, region)
        badge, tags = honours(players, scores)[m["participant_id"]]
        tags = timeline_tags(m, tags, leads.get(m["match_id"], {}),
                             _team_lead(team15.get(m["match_id"]), m["team_id"]), sw)
        rank_in_game = sorted(scores.values(), reverse=True).index(scores[m["participant_id"]]) + 1
        teams = {100: [], 200: []}
        for p in players:
            champ = gd.champion(p["champion_id"])
            teams.setdefault(p["team_id"], []).append({
                "name": p["riot_name"] or "Unknown", "champion": champ.name,
                "icon": gd.champion_icon(p["champion_id"]),
                "url": (f"/players/{region}/{path_id(p['riot_name'], p['riot_tag'])}"
                        if p["riot_name"] and p["riot_tag"] else None),
                "me": p["puuid"] == puuid})
        result = "Remake" if m["remake"] else ("Victory" if m["win"] else "Defeat")
        out.append({
            **me, "match_id": m["match_id"],
            "queue": QUEUE_SHORT.get(m["queue_id"], QUEUE_NAMES.get(m["queue_id"], "Custom")),
            "when": ago(m["game_start"]), "date": m["game_start"].strftime("%b %d, %Y %H:%M UTC"),
            "duration": clock(m["duration_s"]), "result": result,
            "result_key": "remake" if m["remake"] else ("win" if m["win"] else "loss"),
            "score": scores[m["participant_id"]], "badge": badge, "honours": tags, "rank_in_game": rank_in_game,
            "blue": teams.get(100, []), "red": teams.get(200, []),
            "patch": m["patch"], "day": day_label(m["game_start"]),
            "minutes": m["duration_s"] / 60,
            "lead15": (leads.get(m["match_id"]) or {}).get(15, {}).get("gold"),
            "all_notes": (found := insights.game_notes(
                m, players, table, tier, lambda cid: gd.champion(cid).name,
                leads.get(m["match_id"]), _team_lead(team15.get(m["match_id"]), m["team_id"]))),
            "notes": insights.card(found),
            "score_pct": round(10 * scores[m["participant_id"]]),
            "swing": sw["total"] if sw else None,
            "swing_parts": swingview.tooltip(sw, swingview.part_keys(game_sw)) if sw else None,
        })
    return out





def _team_lead(golds: dict[int, int] | None, team: int) -> int | None:
    if not golds or len(golds) != 2:
        return None
    return golds[team] - golds[300 - team]


def day_label(when: datetime) -> str:
    today = datetime.now(UTC).date()
    d = when.date()
    if d == today:
        return "Today"
    if (today - d).days == 1:
        return "Yesterday"
    return when.strftime("%a %b %d") if d.year == today.year else when.strftime("%b %d, %Y")


def day_groups(rows: list[dict], after_day: str | None = None) -> list[dict]:
    """Match rows grouped by the day they were played, with each day's record. A page that
    continues the previous page's last day doesn't repeat its heading."""
    groups: list[dict] = []
    for r in rows:
        if not groups or groups[-1]["day"] != r["day"]:
            groups.append({"day": r["day"], "rows": [], "wins": 0, "losses": 0,
                           "continued": not groups and r["day"] == after_day})
        g = groups[-1]
        g["rows"].append(r)
        g["wins"] += r["result_key"] == "win"
        g["losses"] += r["result_key"] == "loss"
    return groups


def summary(rows: list[dict]) -> dict | None:
    """The stats box over a page of match rows (remakes left out)."""
    games = [r for r in rows if r["result_key"] != "remake"]
    if not games:
        return None
    wins = sum(r["win"] for r in games)
    k = fmean(r["kills"] for r in games)
    d = fmean(r["deaths"] for r in games)
    a = fmean(r["assists"] for r in games)
    by_champ: dict[str, list[dict]] = defaultdict(list)
    for r in games:
        by_champ[r["champion"]].append(r)
    champs = []
    for name, rs in sorted(by_champ.items(), key=lambda kv: -len(kv[1]))[:3]:
        w = sum(r["win"] for r in rs)
        champs.append({"name": name, "icon": rs[0]["champion_icon"], "games": len(rs), "wins": w,
                       "losses": len(rs) - w, "win_rate": round(100 * w / len(rs)),
                       "kda": kda_ratio(sum(r["kills"] for r in rs), sum(r["deaths"] for r in rs),
                                        sum(r["assists"] for r in rs))})
    roles = Counter(r["position"] for r in games if r["position"])
    colours = {"TOP": "var(--violet)", "JUNGLE": "var(--green)", "MIDDLE": "var(--accent)",
               "BOTTOM": "var(--orange)", "UTILITY": "var(--sky)"}
    positions = [{"key": p, "name": POSITIONS[p], "share": round(100 * roles[p] / len(games)),
                  "colour": colours[p]} for p in POSITIONS]
    main = max(positions, key=lambda p: p["share"])
    streak_kind = games[0]["result_key"]
    streak = 0
    for r in games:
        if r["result_key"] != streak_kind:
            break
        streak += 1
    swung = [r for r in games if r.get("swing") is not None]
    swing = None
    if len(swung) >= 3:
        best = max(swung, key=lambda r: r["swing"])
        won = [r["swing"] for r in swung if r["win"]]
        lost = [r["swing"] for r in swung if not r["win"]]
        swing = {"games": len(swung), "avg": round(fmean(r["swing"] for r in swung), 1),
                 "wins": round(fmean(won), 1) if won else None,
                 "losses": round(fmean(lost), 1) if lost else None,
                 "positive": sum(r["swing"] > 0 for r in swung),
                 "best": {"swing": best["swing"], "champion": best["champion"], "when": best["when"],
                          "match_id": best["match_id"]}}
    return {"games": len(games), "wins": wins, "losses": len(games) - wins, "swing": swing,
            "main_role": main if main["share"] else None,
            "streak": f"{streak}{'W' if streak_kind == 'win' else 'L'}",
            "streak_kind": streak_kind,
            "form": [r["result_key"] for r in rows],
            "cs_min": round(fmean(r["cs_min"] for r in games), 1),
            "win_rate": round(100 * wins / len(games)), "kills": round(k, 1),
            "deaths": round(d, 1), "assists": round(a, 1), "kda": kda_ratio(k, d, a),
            "kp": round(fmean(r["kp"] for r in games)), "champions": champs,
            "positions": positions,
            "patterns": insights.patterns([r.get("all_notes", []) for r in games]),
            "trend": [{"score": r["score"], "result": r["result_key"], "champion": r["champion"],
                       "kda": f"{r['kills']}/{r['deaths']}/{r['assists']}", "when": r["when"]}
                      for r in reversed(rows)]}


# -- champion statistics, played with -----------------------------------------------------

def champion_stats(conn: psycopg.Connection, gd: GameData, puuid: str,
                   queue: str = "ranked") -> list[dict]:
    """Per champion over the season (since 1 January): games, win rate, average K/D/A,
    farm, damage, gold and vision per minute."""
    queues = {"ranked": (420, 440), "solo": (420,), "flex": (440,), "all": (420, 440, 400)}[queue]
    season = datetime(datetime.now(UTC).year, 1, 1, tzinfo=UTC)
    rows = _rows(conn, """
        SELECT champion_id, count(*) games, sum(win::int) wins,
               avg(kills)::float8 k, avg(deaths)::float8 d, avg(assists)::float8 a,
               (sum(cs) / (sum(duration_s) / 60.0))::float8 cs_min,
               (sum(damage) / (sum(duration_s) / 60.0))::float8 dmg_min,
               (sum(gold) / (sum(duration_s) / 60.0))::float8 gold_min,
               avg(vision_score)::float8 vision, max(largest_multikill) best_multikill,
               sum(double_kills) doubles, sum(triple_kills) triples,
               sum(quadra_kills) quadras, sum(penta_kills) pentas,
               avg((kills + assists)::float / greatest(team_kills, 1)) kp
          FROM participant_builds
         WHERE puuid = %s AND queue_id = ANY(%s) AND game_start >= %s AND NOT remake
         GROUP BY champion_id ORDER BY count(*) DESC, sum(win::int) DESC""",
        (puuid, list(queues), season))
    out = []
    for r in rows:
        champ = gd.champion(r["champion_id"])
        out.append({
            "id": r["champion_id"], "name": champ.name, "slug": champ.slug, "icon": gd.champion_icon(r["champion_id"]),
            "games": r["games"], "wins": r["wins"], "losses": r["games"] - r["wins"],
            "win_rate": round(100 * r["wins"] / r["games"]),
            "kills": round(r["k"], 1), "deaths": round(r["d"], 1), "assists": round(r["a"], 1),
            "kda": kda_ratio(r["k"], r["d"], r["a"]),
            "kda_value": (r["k"] + r["a"]) / max(r["d"], 0.01),
            "cs_min": round(r["cs_min"] or 0, 1), "dmg_min": round(r["dmg_min"] or 0),
            "gold_min": round(r["gold_min"] or 0), "vision": round(r["vision"] or 0, 1),
            "kp": round(100 * (r["kp"] or 0)), "doubles": r["doubles"], "triples": r["triples"],
            "quadras": r["quadras"], "pentas": r["pentas"]})
    return out


def played_with(conn: psycopg.Connection, puuid: str, region: str, games: int = 60) -> list[dict]:
    """Teammates in two or more of the player's last ``games`` games."""
    rows = conn.execute("""
        WITH mine AS (SELECT match_id, team_id, win FROM participant_builds
                       WHERE puuid = %s AND NOT remake AND queue_id=420 ORDER BY game_start DESC LIMIT %s)
        SELECT b.puuid, max(b.riot_name), max(b.riot_tag), count(*), sum(m.win::int),
               (SELECT count(*) FROM mine), (SELECT sum(win::int) FROM mine)
          FROM participant_builds b JOIN mine m ON b.match_id = m.match_id AND b.team_id = m.team_id
         WHERE b.puuid <> %s GROUP BY b.puuid HAVING count(*) >= 2
         ORDER BY count(*) DESC, sum(m.win::int) DESC LIMIT 8""", (puuid, games, puuid)).fetchall()
    return [{"name": name, "tag": tag, "games": n, "wins": w, "losses": n - w,
             "win_rate": round(100 * w / n),
             "diff": round(100*(w/n - (wins-w)/(total-n))) if min(n,total-n) >= 5 else None,
             "url": f"/players/{region}/{path_id(name, tag)}" if name and tag else None}
            for _, name, tag, n, w, total, wins in rows]


# -- one game in full ---------------------------------------------------------------------

OBJECTIVES = (("baron", "Baron"), ("dragon", "Dragon"), ("horde", "Voidgrubs"),
              ("riftHerald", "Herald"), ("tower", "Tower"), ("inhibitor", "Inhibitor"),
              ("atakhan", "Atakhan"))


def _gold_series(timeline: dict | None, me_pid: int | None = None,
                 opp_pid: int | None = None) -> list[dict]:
    """Each minute's team gold (blue, red, blue minus red) and, when given, the player's and
    their lane opponent's own gold."""
    if not timeline:
        return []
    out = []
    for i, frame in enumerate(timeline.get("info", {}).get("frames", [])):
        blue = red = 0
        pfs = frame.get("participantFrames") or {}
        for pid, pf in pfs.items():
            if int(pid) <= 5:
                blue += pf.get("totalGold", 0)
            else:
                red += pf.get("totalGold", 0)
        row = {"minute": i, "diff": blue - red, "blue": blue, "red": red}
        if me_pid:
            row["me"] = (pfs.get(str(me_pid)) or {}).get("totalGold")
        if opp_pid:
            row["opp"] = (pfs.get(str(opp_pid)) or {}).get("totalGold")
        out.append(row)
    return out


def gold_chart(series: list[dict], width: int = 720, height: int = 160) -> str | None:
    """Inline SVG of the gold lead: above the line blue is ahead, below red is."""
    if len(series) < 2:
        return None
    peak = max(1000, max(abs(s["diff"]) for s in series))
    pad_x, mid = 40, height / 2

    def x(i: int) -> float:
        return pad_x + (width - pad_x - 8) * i / (len(series) - 1)

    def y(v: float) -> float:
        return mid - (mid - 12) * v / peak

    pts = " ".join(f"{x(i):.1f},{y(s['diff']):.1f}" for i, s in enumerate(series))
    area = f"{x(0):.1f},{mid} {pts} {x(len(series) - 1):.1f},{mid}"
    ticks = "".join(
        f'<text x="{x(i):.1f}" y="{height - 1}" class="tick" text-anchor="middle">{s["minute"]}</text>'
        for i, s in enumerate(series) if s["minute"] % 5 == 0)
    k = round(peak / 1000, 1)
    return (f'<svg viewBox="0 0 {width} {height}" class="gold-chart" role="img" '
            f'aria-label="Team gold difference by minute">'
            f'<defs><clipPath id="above"><rect x="0" y="0" width="{width}" height="{mid}"/></clipPath>'
            f'<clipPath id="below"><rect x="0" y="{mid}" width="{width}" height="{mid}"/></clipPath></defs>'
            f'<line x1="{pad_x}" x2="{width - 8}" y1="{mid}" y2="{mid}" class="axis"/>'
            f'<polygon points="{area}" class="area-blue" clip-path="url(#above)"/>'
            f'<polygon points="{area}" class="area-red" clip-path="url(#below)"/>'
            f'<polyline points="{pts}" class="line"/>'
            f'<text x="{pad_x - 6}" y="16" class="tick" text-anchor="end">+{k}k</text>'
            f'<text x="{pad_x - 6}" y="{height - 14}" class="tick" text-anchor="end">-{k}k</text>'
            f"{ticks}</svg>")


def win_rate_chart(points: list[dict], label: str, width: int = 560, height: int = 190,
                   few: int = 30) -> str | None:
    """Inline SVG of win rates by bucket (game length, patch): a bar up or down from an even
    50% line, scaled to the data, with a 95% margin whisker (normal approximation) so it's
    plain which differences are noise, and each bucket's games underneath. Buckets with
    fewer than ``few`` games are greyed out."""
    import math

    if not points:
        return None
    rows = []
    for p in points:
        n, wr = p["games"], p["win_rate"]
        q = wr / 100
        moe = 196 * math.sqrt(max(q * (1 - q), 0.0025) / n) if n else 50.0
        rows.append((p["label"], n, wr, moe))
    # Every bar fits; whiskers longer than 10 points run off the edge (they're the noisy ones).
    reach = max([abs(wr - 50) + min(moe, 10) for _, n, wr, moe in rows] + [8.0])
    reach = min(50.0, math.ceil(reach / 5) * 5)
    left, right, top, bottom = 38, width - 6, 12, height - 40
    mid = (top + bottom) / 2

    def y(v: float) -> float:
        return mid - (bottom - top) / 2 * max(-1.0, min(1.0, (v - 50) / reach))

    slot = (right - left) / len(rows)
    bar = min(46.0, slot * 0.55)
    parts = [f'<line x1="{left}" x2="{right}" y1="{mid:.1f}" y2="{mid:.1f}" class="even"/>',
             f'<text x="{left - 6}" y="{mid + 4:.1f}" class="tick" text-anchor="end">50%</text>']
    for v in (50 + reach, 50 - reach):
        parts.append(f'<line x1="{left}" x2="{right}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>'
                     f'<text x="{left - 6}" y="{y(v) + 4:.1f}" class="tick" text-anchor="end">{v:.0f}%</text>')
    for i, (name, n, wr, moe) in enumerate(rows):
        cx = left + slot * (i + 0.5)
        y0, y1 = sorted((y(50), y(wr)))
        cls = ("up" if wr >= 50 else "down") + (" few" if n < few else "")
        parts.append(f'<g class="col {cls}"><title>{name}: {wr:.1f}% won in {n:,} games '
                     f'(±{moe:.1f} points, 95%){" - too few games to say much" if n < few else ""}</title>'
                     f'<rect x="{cx - bar / 2:.1f}" y="{y0:.1f}" width="{bar:.1f}" height="{max(1.5, y1 - y0):.1f}" rx="3"/>'
                     f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(wr + moe):.1f}" y2="{y(wr - moe):.1f}" class="moe"/>'
                     f'<line x1="{cx - 5:.1f}" x2="{cx + 5:.1f}" y1="{y(wr + moe):.1f}" y2="{y(wr + moe):.1f}" class="moe"/>'
                     f'<line x1="{cx - 5:.1f}" x2="{cx + 5:.1f}" y1="{y(wr - moe):.1f}" y2="{y(wr - moe):.1f}" class="moe"/>'
                     f'<text x="{cx:.1f}" y="{bottom + 15}" class="val" text-anchor="middle">{wr:.0f}%</text>'
                     f'<text x="{cx:.1f}" y="{bottom + 27}" class="lbl" text-anchor="middle">{name}</text>'
                     f'<text x="{cx:.1f}" y="{bottom + 38}" class="n" text-anchor="middle">{n:,} games</text></g>')
    total = sum(n for _, n, _, _ in rows)
    sparse = sum(1 for _, n, _, _ in rows if n < few) * 2 > len(rows)
    note = (f'<p class="wr-note">Only {total:,} stored games here, so most of these differences are luck: '
            f'grey bars have under {few} games, and the whiskers show how far the true rate could be.</p>'
            if sparse else "")
    return (f'<svg viewBox="0 0 {width} {height}" class="wr-chart" role="img" aria-label="{label}">'
            + "".join(parts) + "</svg>" + note)


def win_chart(series: list[list[float]], end_s: float, marks: list[dict],
              width: int = 720, height: int = 190) -> str | None:
    """Inline SVG of blue's chance to win over the game: above the middle line blue is
    favoured, below red is. ``series`` is [[seconds, blue %], ...]; ``marks`` are the
    numbered moments ({"t": ms, "after": %, "n": 1})."""
    if len(series) < 2 or end_s <= 0:
        return None
    pad_x, top, bottom = 40, 10, height - 18

    def x(sec: float) -> float:
        return pad_x + (width - pad_x - 8) * min(sec, end_s) / end_s

    def y(v: float) -> float:
        return bottom - (bottom - top) * v / 100

    mid = y(50)
    pts = " ".join(f"{x(t):.1f},{y(v):.1f}" for t, v in series)
    area = f"{x(series[0][0]):.1f},{mid:.1f} {pts} {x(series[-1][0]):.1f},{mid:.1f}"
    ticks = "".join(f'<text x="{x(m * 60):.1f}" y="{height - 3}" class="tick" text-anchor="middle">{m}</text>'
                    for m in range(0, int(end_s // 60) + 1, 5))
    grid = "".join(f'<line x1="{pad_x}" x2="{width - 8}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>'
                   f'<text x="{pad_x - 6}" y="{y(v) + 4:.1f}" class="tick" text-anchor="end">{v}%</text>'
                   for v in (0, 25, 75, 100))
    placed: list[tuple[float, float]] = []
    dots = ""
    for m in marks:                                   # nudge markers that would overlap
        mx, my = x(m["t"] / 1000), y(m["after"])
        step = 17 if my < (top + bottom) / 2 else -17     # away from the nearer edge
        for _ in range(6):
            if not any(abs(mx - px) < 15 and abs(my - py) < 15 for px, py in placed):
                break
            my += step
        placed.append((mx, my))
        turn = m.get("turn")
        dots += (f'<g class="mark{" turn" if turn else ""}" data-play-ms="{int(m["t"])}" transform="translate({mx:.1f},{my:.1f})">'
                 + ("<title>The turning point</title>" if turn else "")
                 + f'<circle r="{9.5 if turn else 8}"/><text y="3.5" text-anchor="middle">{m["n"]}</text></g>')
    return (f'<svg viewBox="0 0 {width} {height}" class="gold-chart win-chart" role="img" '
            f'aria-label="Blue team&#39;s chance to win over the game">'
            f'<defs><clipPath id="wabove"><rect x="0" y="0" width="{width}" height="{mid:.1f}"/></clipPath>'
            f'<clipPath id="wbelow"><rect x="0" y="{mid:.1f}" width="{width}" height="{height}"/></clipPath></defs>'
            f'{grid}<line x1="{pad_x}" x2="{width - 8}" y1="{mid:.1f}" y2="{mid:.1f}" class="axis"/>'
            f'<text x="{pad_x - 6}" y="{mid + 4:.1f}" class="tick" text-anchor="end">50%</text>'
            f'<polygon points="{area}" class="area-blue" clip-path="url(#wabove)"/>'
            f'<polygon points="{area}" class="area-red" clip-path="url(#wbelow)"/>'
            f'<polyline points="{pts}" class="line"/>{dots}{ticks}</svg>')


def _rune_page(p: dict, gd: GameData) -> dict | None:
    if not p.get("perks"):
        return None
    chosen = set(p["perks"])
    styles = []
    for style_id, rows_from in ((p["primary_style"], 0), (p["sub_style"], 1)):
        style = gd.styles.get(style_id or 0)
        if not style:
            continue
        slots = style["slots"] if rows_from == 0 else style["slots"][1:]
        styles.append({"name": style["name"], "icon": gd.rune_icon(style_id),
                       "rows": [[{"icon": gd.rune_icon(r), "name": gd.rune_name(r),
                                  "text": gd.runes.get(r, {}).get("text", ""),
                                  "on": r in chosen} for r in slot] for slot in slots]})
    shards = [{"name": SHARDS.get(s, "Stat shard")} for s in p["perks"] if s in SHARDS]
    return {"styles": styles, "shards": shards}


def _build_steps(p: dict, gd: GameData) -> list[dict]:
    """Purchases grouped by the minute they were bought."""
    steps: dict[int, list[dict]] = {}
    for item_id, second in zip(p.get("purchases") or [], p.get("purchase_s") or [], strict=False):
        it = gd.item(item_id)
        if it and ("Consumable" in it.tags and it.gold < 100):
            continue                                   # potions and wards clutter it
        steps.setdefault(second // 60, []).append(
            {"icon": gd.item_icon(item_id), "name": it.name if it else str(item_id),
             "text": it.text if it else ""})
    return [{"minute": m, "items": items} for m, items in sorted(steps.items())]


def _skill_grid(order: str | None) -> list[dict]:
    order = (order or "")[:18]
    return [{"key": k, "levels": [i + 1 for i, s in enumerate(order) if s == k]} for k in "QWER"]


def match_detail(conn: psycopg.Connection, gd: GameData, match_id: str, puuid: str | None,
                 region: str, win_model=None, norms: dict | None = None) -> dict | None:
    players = _rows(conn, "SELECT * FROM participant_builds WHERE match_id = %s "
                          "ORDER BY participant_id", (match_id,))
    if not players:
        return None
    raw = conn.execute("SELECT raw->'info'->'teams' FROM matches WHERE match_id = %s",
                       (match_id,)).fetchone()
    teams_raw = {t["teamId"]: t for t in (raw[0] if raw and raw[0] else [])}
    bans = defaultdict(list)
    for team_id, champion_id in conn.execute(
            "SELECT team_id, champion_id FROM match_bans WHERE match_id = %s ORDER BY pick_turn",
            (match_id,)):
        bans[team_id].append({"icon": gd.champion_icon(champion_id),
                              "name": gd.champion(champion_id).name})
    scores = _scores(players)
    awards = honours(players, scores)
    # Each team's damage by type and crowd control, for the damage profile.
    profile = []
    for team_id, physical, magic, true_dmg, cc in conn.execute(
            """SELECT (p->>'teamId')::int, sum((p->>'physicalDamageDealtToChampions')::int),
                      sum((p->>'magicDamageDealtToChampions')::int), sum((p->>'trueDamageDealtToChampions')::int),
                      sum((p->>'timeCCingOthers')::int)
                 FROM matches m, jsonb_array_elements(m.raw->'info'->'participants') p
                WHERE m.match_id = %s GROUP BY 1 ORDER BY 1""", (match_id,)):
        total = (physical or 0) + (magic or 0) + (true_dmg or 0)
        if total:
            profile.append({"team": team_id, "label": "Blue" if team_id == 100 else "Red", "total": total,
                            "physical": round(100 * physical / total), "magic": round(100 * magic / total),
                            "true": max(0, 100 - round(100 * physical / total) - round(100 * magic / total)),
                            "cc": cc or 0})
    top_damage = max((p["damage"] for p in players), default=1) or 1
    top_taken = max((p["damage_taken"] for p in players), default=1) or 1
    teams = []
    for team_id, label in ((100, "Blue team"), (200, "Red team")):
        members = [p for p in players if p["team_id"] == team_id]
        if not members:
            continue
        objectives = (teams_raw.get(team_id) or {}).get("objectives") or {}
        rows = []
        for p in members:
            v = _player_view(p, gd, region)
            v["score"] = scores[p["participant_id"]]
            v["badge"], v["honours"] = awards[p["participant_id"]]
            v["damage_pct"] = round(100 * p["damage"] / top_damage)
            v["taken_pct"] = round(100 * p["damage_taken"] / top_taken)
            v["me"] = p["puuid"] == puuid
            rows.append(v)
        teams.append({
            "id": team_id, "label": label, "win": members[0]["win"],
            "kills": sum(p["kills"] for p in members),
            "deaths": sum(p["deaths"] for p in members),
            "assists": sum(p["assists"] for p in members),
            "gold": sum(p["gold"] for p in members),
            "objectives": [{"key": k, "name": name, "kills": (objectives.get(k) or {}).get("kills", 0)}
                           for k, name in OBJECTIVES if k in objectives or k in ("baron", "dragon", "tower")],
            "bans": bans.get(team_id, []), "players": rows})
    me = next((p for p in players if p["puuid"] == puuid), None)
    timeline = conn.execute("SELECT raw FROM match_timelines WHERE match_id = %s",
                            (match_id,)).fetchone()
    opp = (next((p for p in players if me["position"] and p["team_id"] != me["team_id"]
                 and p["position"] == me["position"]), None) if me is not None else None)
    gold = _gold_series(timeline[0] if timeline else None,
                        me["participant_id"] if me else None, opp["participant_id"] if opp else None)
    sw = swing_calc.for_timeline(conn, win_model, match_id, timeline[0] if timeline else None, players,
                                 lambda c: gd.champion(c).name)
    if sw is not None:
        keys = swingview.part_keys(sw)
        for t in teams:
            for v, p in zip(t["players"], [p for p in players if p["team_id"] == t["id"]], strict=True):
                got = sw["players"].get(str(p["participant_id"]))
                v["swing"], v["swing_parts"] = (got["total"], swingview.tooltip(got, keys)) if got else (None, None)
    raw_by_id = {p["participant_id"]: p for p in players}
    by_role = {(p["team_id"],p["position"]): p["participant_id"] for p in players if p["position"]}
    for side in teams:
        diff = (gold[15]["diff"] * (1 if side["id"] == 100 else -1)) if len(gold) > 15 else None
        for v in side["players"]:
            pid = v["participant_id"]
            opponent = by_role.get((300-side["id"], v["position"]))
            leads = insights.lane_leads(timeline[0] if timeline else None, pid, opponent)
            got = (sw or {}).get("players", {}).get(str(pid))
            raw_player = raw_by_id[pid]
            v["honours"] = timeline_tags(raw_player, v["honours"], leads, diff, got)
    notes = None
    if me is not None:
        tier = player_tier(conn, me["puuid"])
        lane = insights.lane_leads(timeline[0] if timeline else None, me["participant_id"],
                                   opp["participant_id"] if opp else None)
        team15 = (gold[15]["diff"] * (1 if me["team_id"] == 100 else -1)) if len(gold) > 15 else None
        found = insights.game_notes(me, players, insights.baselines(conn), tier,
                                    lambda cid: gd.champion(cid).name, lane, team15)
        from riftwatch.web import jungle, laning

        notes = {"good": [n.view() for n in found if n.kind == "good"],
                 "bad": [n.view() for n in found if n.kind == "bad"],
                 "lane": [{"minute": k, **v} for k, v in sorted(lane.items())],
                 "laning": laning.report(timeline[0] if timeline else None, me["participant_id"],
                                        opp["participant_id"] if opp else None, me["position"], sw,
                                        getattr(win_model, "farm", None)),
                 "jungle": (jungle.report(timeline[0] if timeline else None, me["participant_id"],
                                          opp["participant_id"] if opp else None)
                            if me["position"] == "JUNGLE" else None),
                 "opponent": gd.champion(opp["champion_id"]).name if opp else None,
                 "opponent_icon": gd.champion_icon(opp["champion_id"]) if opp else None}
    return {
        "insights": notes, "has_timeline": timeline is not None, "damage_profile": profile,
        "events": event_log(timeline[0] if timeline else None, players, gd,
                            me["participant_id"] if me else None, me["team_id"] if me else None),
        "role": me["position"] if me else None,
        "match_id": match_id, "duration": clock(players[0]["duration_s"]),
        "date": players[0]["game_start"].strftime("%b %d, %Y %H:%M UTC"), "when": ago(players[0]["game_start"]),
        "queue": QUEUE_NAMES.get(players[0]["queue_id"], "Custom"), "patch": players[0]["patch"],
        "teams": teams, "gold_chart": gold_chart(gold),
        "swing": swingview.swing_view(conn, sw, players, gd, me, win_model, norms) if sw else None,
        "gold_data": json.dumps({"series": gold, "team": me["team_id"] if me else None,
                                 "opp": gd.champion(opp["champion_id"]).name if opp else None}),
        "gold_end": gold[-1]["diff"] if gold else None,
        "me": ({"build": _build_steps(me, gd), "skills": _skill_grid(me["skill_order"]),
                "skill_order": (me["skill_order"] or "")[:18], "runes": _rune_page(me, gd),
                "champion": gd.champion(me["champion_id"]).name}
               if me else None),
    }


# -- multi-search ---------------------------------------------------------------------------

LOBBY_NOISE = (" joined the lobby", " left the lobby", " joined the room", " left the room",
               " has joined", " has left")


def parse_lobby(text: str, limit: int = 10) -> list[tuple[str, str]]:
    """Riot IDs from pasted champ-select chat or a list ("Name #TAG joined the lobby",
    "a#NA1, b#EUW"), in order, without repeats."""
    import re

    out: list[tuple[str, str]] = []
    for line in re.split(r"[\n,;]+", text or ""):
        line = line.strip()
        for noise in LOBBY_NOISE:
            if line.lower().endswith(noise):
                line = line[: -len(noise)]
        m = re.match(r"^(.{2,16}?)\s*#\s*([^\s#]{2,5})$", line.strip())
        if m:
            pair = (m.group(1).strip(), m.group(2).strip())
            if pair[0] and pair[0].lower() + "#" + pair[1].lower() not in {
                    f"{a.lower()}#{b.lower()}" for a, b in out}:
                out.append(pair)
    return out[:limit]


def multi_card(conn: psycopg.Connection, gd: GameData, name: str, tag: str,
               platform_region: dict[str, str]) -> dict:
    """One player's lobby card: rank, last 20 games, main role and champions."""
    from riftwatch.db import repo

    card: dict[str, Any] = {"name": name, "tag": tag, "found": False,
                            "search": f"/search?region=auto&riot_id={quote(name + '#' + tag)}"}
    account = repo.find_account(conn, name, tag)
    if account is not None:
        puuid, platform = account["puuid"], account["platform"]
        name, tag = account["game_name"], account["tag_line"]
    else:
        seen = conn.execute(
            """SELECT puuid, lower(split_part(match_id, '_', 1)), riot_name, riot_tag
                 FROM participant_builds WHERE lower(riot_name) = lower(%s) AND lower(riot_tag) = lower(%s)
                ORDER BY game_start DESC LIMIT 1""", (name, tag)).fetchone()
        if seen is None:
            return card
        puuid, platform, name, tag = seen
    region = platform_region.get(platform, platform)
    games = _rows(conn, """SELECT champion_id, position, win, kills, deaths, assists, cs, duration_s,
                                  profile_icon, summoner_level
                             FROM participant_builds WHERE puuid = %s AND NOT remake
                            ORDER BY game_start DESC LIMIT 20""", (puuid,))
    card.update(found=True, name=name, tag=tag, region=region,
                url=f"/players/{region}/{path_id(name, tag)}",
                rank=rank_card(repo.latest_rank(conn, puuid), gd))
    if not games:
        card["icon"] = gd.profile_icon(None)
        return card
    wins = sum(g["win"] for g in games)
    k, d, a = (sum(g[x] for g in games) for x in ("kills", "deaths", "assists"))
    roles = Counter(g["position"] for g in games if g["position"])
    by_champ: dict[int, list[dict]] = defaultdict(list)
    for g in games:
        by_champ[g["champion_id"]].append(g)
    champs = []
    for cid, gs in sorted(by_champ.items(), key=lambda kv: -len(kv[1]))[:3]:
        w = sum(x["win"] for x in gs)
        champs.append({"name": gd.champion(cid).name, "icon": gd.champion_icon(cid), "games": len(gs),
                       "win_rate": round(100 * w / len(gs))})
    streak_kind, streak = games[0]["win"], 0
    for g in games:
        if g["win"] != streak_kind:
            break
        streak += 1
    main = roles.most_common(1)[0] if roles else None
    card.update(icon=gd.profile_icon(games[0]["profile_icon"]), level=games[0]["summoner_level"],
                games=len(games), wins=wins, losses=len(games) - wins,
                win_rate=round(100 * wins / len(games)), kda=kda_ratio(k, d, a),
                avg=f"{k / len(games):.1f} / {d / len(games):.1f} / {a / len(games):.1f}",
                role=POSITIONS.get(main[0], "") if main else "", role_key=main[0] if main else "",
                role_share=round(100 * main[1] / len(games)) if main else 0,
                champions=champs, streak=f"{streak}{'W' if streak_kind else 'L'}",
                form=["win" if g["win"] else "loss" for g in reversed(games[:10])])
    return card


def champion_players(conn: psycopg.Connection, champion_id: int, position: str | None,
                     platform_region: dict[str, str], min_games: int = 5, limit: int = 8) -> list[dict]:
    """The players RiftWatch has seen play this champion most in ranked, with their record."""
    rows = conn.execute(
        """SELECT max(riot_name), max(riot_tag), max(lower(split_part(match_id, '_', 1))), count(*),
                  sum(win::int), sum(kills), sum(deaths), sum(assists),
                  (sum(cs) / (sum(duration_s) / 60.0))::float8
             FROM participant_builds
            WHERE champion_id = %s AND (%s::text IS NULL OR position = %s) AND queue_id IN (420, 440)
              AND NOT remake AND riot_name IS NOT NULL
            GROUP BY puuid HAVING count(*) >= %s
            ORDER BY count(*) DESC, sum(win::int) DESC LIMIT %s""",
        (champion_id, position, position, min_games, limit)).fetchall()
    out = []
    for name, tag, platform, n, w, k, d, a, cs in rows:
        region = platform_region.get(platform, platform)
        out.append({"name": name, "tag": tag, "region": region, "games": n, "wins": w,
                    "win_rate": round(100 * w / n), "kda": kda_ratio(k, d, a), "cs_min": round(cs, 1),
                    "url": f"/players/{region}/{path_id(name, tag)}" if name and tag else None})
    return out


def personal_matchups(conn: psycopg.Connection, gd: GameData, puuid: str, min_games: int = 2,
                      limit: int = 6) -> dict[str, list[dict]]:
    """The player's own record against lane opponents this season: the champion they played,
    the opponent, and how it went, hardest and easiest first."""
    season = datetime(datetime.now(UTC).year, 1, 1, tzinfo=UTC)
    rows = conn.execute(
        """SELECT champion_id, position, opponent_champion_id, count(*), sum(win::int)
             FROM participant_builds
            WHERE puuid = %s AND queue_id IN (420, 440, 400) AND NOT remake AND game_start >= %s
              AND opponent_champion_id IS NOT NULL AND position <> ''
            GROUP BY 1, 2, 3 HAVING count(*) >= %s""", (puuid, season, min_games)).fetchall()

    def view(c, pos, opp, n, w):
        me, them = gd.champion(c), gd.champion(opp)
        return {"champion": me.name, "icon": gd.champion_icon(c), "slug": me.slug,
                "opponent": them.name, "opponent_icon": gd.champion_icon(opp), "opponent_slug": them.slug,
                "role": POSITIONS.get(pos, ""), "position": pos, "games": n, "wins": w, "losses": n - w,
                "win_rate": round(100 * w / n)}

    hard = sorted(rows, key=lambda r: (r[4] - r[3] / 2) / r[3] ** 0.5)        # most losses beyond even
    easy = sorted(rows, key=lambda r: -(r[4] - r[3] / 2) / r[3] ** 0.5)
    return {"hard": [view(*r) for r in hard if r[4] < r[3] / 2][:limit],
            "easy": [view(*r) for r in easy if r[4] > r[3] / 2][:limit]}


# -- rank progression -----------------------------------------------------------------------

LADDER = ("IRON", "BRONZE", "SILVER", "GOLD", "PLATINUM", "EMERALD", "DIAMOND")
DIVISIONS = {"IV": 0, "III": 1, "II": 2, "I": 3}
APEX_START = 400 * len(LADDER)                       # Master 0 LP on the same scale
LP_PER_GAME = 22                                     # a typical win or loss near even MMR


def ladder_score(tier: str, division: str | None, lp: int) -> int:
    """One number for a rank: 400 per tier, 100 per division, plus LP (Master+ continue from
    Diamond I 100 LP)."""
    tier = tier.upper()
    if tier in LADDER:
        return 400 * LADDER.index(tier) + 100 * DIVISIONS.get(division or "IV", 0) + lp
    return APEX_START + lp


def ladder_label(score: float) -> str:
    score = round(score)
    if score >= APEX_START:
        return f"Master+ {score - APEX_START} LP"
    tier, rest = divmod(max(score, 0), 400)
    division, lp = divmod(rest, 100)
    return f"{LADDER[tier].title()} {('IV', 'III', 'II', 'I')[division]} {lp} LP"


def rank_history(conn: psycopg.Connection, puuid: str, queue: str = "RANKED_SOLO_5x5") -> dict:
    """The player's rank over the season, as points on the ladder scale.

    Riot's API only gives the current rank, so RiftWatch keeps a snapshot each time a player
    is updated. Snapshots are exact. Between two of them, each ranked game moves the line by a
    typical LP_PER_GAME up or down, scaled so the line meets the next snapshot exactly; before
    the first snapshot of the season the same estimate runs backwards with nothing to correct
    it. Points carry ``estimated`` so the chart can show the difference."""
    queue_id = {"RANKED_SOLO_5x5": 420, "RANKED_FLEX_SR": 440}[queue]
    snaps = conn.execute(
        """SELECT captured_at, tier, division, lp, wins, losses FROM rank_snapshots
            WHERE puuid = %s AND queue = %s ORDER BY captured_at""", (puuid, queue)).fetchall()
    if not snaps:
        return {"points": [], "snapshots": 0}
    season_start = datetime(snaps[-1][0].year, 1, 1, tzinfo=UTC)
    games = conn.execute(
        """SELECT game_start + make_interval(secs => duration_s), win FROM participant_builds
            WHERE puuid = %s AND queue_id = %s AND NOT remake AND game_start >= %s
            ORDER BY game_start""", (puuid, queue_id, season_start)).fetchall()
    kept = []
    for snap in snaps:                     # repeated updates with nothing new: keep the first
        if snap[0] >= season_start and (not kept or kept[-1][1:] != snap[1:]):
            kept.append(snap)
    snaps = kept
    anchors = [(t, ladder_score(tier, div, lp)) for t, tier, div, lp, _, _ in snaps]

    points: list[dict] = []

    def add(t, score, kind, win=None, estimated=True):
        points.append({"t": int(t.timestamp() * 1000), "score": round(score, 1), "kind": kind,
                       "win": win, "estimated": estimated, "label": ladder_label(score)})

    # Before the first snapshot: walk backwards from it.
    first_t, first_s = anchors[0]
    before = [g for g in games if g[0] <= first_t]
    score, back = first_s, []
    for t, win in reversed(before):
        back.append((t, score, win))
        score -= LP_PER_GAME if win else -LP_PER_GAME
        score = max(score, 0)
    if before:
        add(before[0][0] - (before[1][0] - before[0][0] if len(before) > 1 else timedelta(hours=1)),
            score, "start")
    for t, s, win in reversed(back):
        add(t, s, "game", win)
    add(first_t, first_s, "snapshot", estimated=False)

    # Between snapshots: typical steps, corrected to land on the next snapshot.
    for (t0, s0), (t1, s1) in zip(anchors, anchors[1:], strict=False):
        between = [g for g in games if t0 < g[0] <= t1]
        if between:
            steps = [LP_PER_GAME if win else -LP_PER_GAME for _, win in between]
            fix = (s1 - s0 - sum(steps)) / len(steps)
            score = s0
            for (t, win), step in zip(between, steps, strict=True):
                score += step + fix
                add(t, score, "game", win)
        add(t1, s1, "snapshot", estimated=False)

    # After the last snapshot (games stored since): typical steps forward.
    last_t, score = anchors[-1]
    for t, win in (g for g in games if g[0] > last_t):
        score = max(0, score + (LP_PER_GAME if win else -LP_PER_GAME))
        add(t, score, "game", win)

    real = [p for p in points if not p["estimated"]]
    peak = max(points, key=lambda p: p["score"])
    return {"points": points, "snapshots": len(real), "season": season_start.year,
            "peak": peak["label"], "current": ladder_label(anchors[-1][1]),
            "since": points[0]["t"], "tiers": [{"name": t.title(), "score": 400 * i}
                                                for i, t in enumerate(LADDER)] +
                                               [{"name": "Master+", "score": APEX_START}]}


# -- focus: the one thing to work on -------------------------------------------------------

FOCUS = {  # pattern -> (title, baseline metric, format, value of a row, higher is better)
    "farm_low": ("Farm", "cs_min", "{:.1f} CS/min", lambda r: r["cs_min"], True),
    "damage_low": ("Damage", "dmg_min", "{:,.0f} damage/min", lambda r: r["damage"] / r["minutes"], True),
    "vision_low": ("Vision", "vision_min", "{:.2f} vision/min", lambda r: r["vision"] / r["minutes"], True),
    "deaths_high": ("Staying alive", "deaths_10", "{:.1f} deaths per 10 min",
                    lambda r: r["deaths"] / (r["minutes"] / 10), False),
    "kp_low": ("Joining fights", "kp", "{:.0f}% kill participation", lambda r: r["kp"], True),
    "no_wards": ("Control wards", "control_wards", "{:.0f} control wards", lambda r: r["control_wards"], True),
    "cs_down": ("Laning", None, "{:+,.0f} gold at 15", lambda r: r.get("lead15"), True),
    "gold_down": ("Laning", None, "{:+,.0f} gold at 15", lambda r: r.get("lead15"), True),
}


def _spark(values: list[float], typical: float | None, higher: bool, w: int = 260, h: int = 54) -> str:
    """A small SVG line of the values (oldest first) with the typical value dashed."""
    lo = min(values + ([typical] if typical is not None else []))
    hi = max(values + ([typical] if typical is not None else []))
    span = (hi - lo) or 1
    x = lambda i: 4 + (w - 8) * i / max(1, len(values) - 1)  # noqa: E731
    y = lambda v: 4 + (h - 8) * (1 - (v - lo) / span)  # noqa: E731
    pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(values))
    dots = "".join(
        f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="2.6" class="{"ok" if typical is None or (v >= typical) == higher else "bad"}"/>'
        for i, v in enumerate(values))
    line = (f'<line x1="4" x2="{w - 4}" y1="{y(typical):.1f}" y2="{y(typical):.1f}" class="typical"/>'
            if typical is not None else "")
    return (f'<svg viewBox="0 0 {w} {h}" class="spark" role="img" aria-label="Game by game">{line}'
            f'<polyline points="{pts}" class="line"/>{dots}</svg>')


def focus(rows: list[dict], patterns: dict, table: dict, tier: str) -> dict | None:
    """The most frequent problem in the recent games, game by game against the rank's typical
    value, and whether it's getting better."""
    from riftwatch.web import insights

    for p in patterns.get("bad", []):
        spec = FOCUS.get(p["key"])
        if spec is None:
            continue
        title, metric, fmt, value, higher = spec
        games = [r for r in reversed(rows) if r["result_key"] != "remake"]
        values = [value(r) for r in games if value(r) is not None]
        if len(values) < 4:
            continue
        roles = Counter(r["position"] for r in games if r["position"])
        role = roles.most_common(1)[0][0] if roles else ""
        typical = None
        who = ""
        if metric:
            used, base = insights._baseline(table, tier, role)
            if base:
                typical = base[metric][1] * (100 if metric == "kp" else 1)
                who = f"{insights.TIER_NAME.get(used, used.title())} {insights.ROLE_NAME.get(role, 'players')}"
        else:
            typical, who = 0.0, "an even lane"
        half = len(values) // 2
        early, late = fmean(values[:half]), fmean(values[half:])
        better = (late > early) == higher
        return {
            "title": title, "games": p["games"], "of": p["of"], "phrase": p["phrase"],
            "average": fmt.format(fmean(values)), "typical": fmt.format(typical) if typical is not None else None,
            "who": who, "recent": fmt.format(late), "earlier": fmt.format(early),
            "trend": "better" if better and abs(late - early) > 1e-9 else "worse" if abs(late - early) > 1e-9 else "flat",
            "spark": _spark(values, typical, higher),
        }
    return None


# -- tilt check ------------------------------------------------------------------------------

SESSION_GAP_MIN = 60          # more than an hour between games starts a new session


def tilt(conn: psycopg.Connection, puuid: str, min_games: int = 30) -> dict | None:
    """How the player does deeper into a session and after losing streaks, this season."""
    season = datetime(datetime.now(UTC).year, 1, 1, tzinfo=UTC)
    games = conn.execute(
        """SELECT game_start, duration_s, win FROM participant_builds
            WHERE puuid = %s AND queue_id IN (420, 440) AND NOT remake AND game_start >= %s
            ORDER BY game_start""", (puuid, season)).fetchall()
    if len(games) < min_games:
        return None
    sessions: list[list[bool]] = []
    last_end = None
    for start, secs, win in games:
        if last_end is None or (start - last_end).total_seconds() > SESSION_GAP_MIN * 60:
            sessions.append([])
        sessions[-1].append(win)
        last_end = start + timedelta(seconds=secs)
    overall = sum(w for _, _, w in games) / len(games)
    by_index = defaultdict(lambda: [0, 0])
    after_two, after_win = [0, 0], [0, 0]
    for s in sessions:
        for i, win in enumerate(s):
            slot = by_index[min(i + 1, 4)]
            slot[0] += 1
            slot[1] += win
            if i >= 2 and not s[i - 1] and not s[i - 2]:
                after_two[0] += 1
                after_two[1] += win
            if i >= 1 and s[i - 1]:
                after_win[0] += 1
                after_win[1] += win

    def rate(pair):
        return round(100 * pair[1] / pair[0]) if pair[0] else None

    current = sessions[-1] if last_end and (datetime.now(UTC) - last_end).total_seconds() < 12 * 3600 else None
    out = {
        "games": len(games), "sessions": len(sessions),
        "per_session": round(len(games) / len(sessions), 1), "overall": round(100 * overall),
        "by_index": [{"label": f"{i}{'+' if i == 4 else ''}", "games": by_index[i][0], "win_rate": rate(by_index[i])}
                     for i in (1, 2, 3, 4) if by_index[i][0]],
        "after_two": {"games": after_two[0], "win_rate": rate(after_two)},
        "after_win": {"games": after_win[0], "win_rate": rate(after_win)},
        "current": {"games": len(current), "wins": sum(current)} if current else None,
    }
    late = by_index[4]
    advice = []
    if after_two[0] >= 10 and rate(after_two) <= out["overall"] - 5:
        advice.append(f"After two losses in a row you win {rate(after_two)}% (overall {out['overall']}%). "
                      "That's the moment to take a break.")
    if late[0] >= 10 and rate(late) <= out["overall"] - 5:
        advice.append(f"From the 4th game of a session you win {rate(late)}%. Shorter sessions may pay off.")
    out["advice"] = advice
    return out


# -- rank benchmarks ------------------------------------------------------------------------

LADDER_BUCKETS = ("IRON", "BRONZE", "SILVER", "GOLD", "PLATINUM", "EMERALD", "DIAMOND", "MASTER_PLUS")
BENCH = (  # metric, label, format, higher is better, scale
    ("cs_min", "CS per minute", "{:.1f}", True, 1),
    ("dmg_min", "Damage per minute", "{:,.0f}", True, 1),
    ("vision_min", "Vision per minute", "{:.2f}", True, 1),
    ("kp", "Kill participation", "{:.0f}%", True, 100),
    ("deaths_10", "Deaths per 10 minutes", "{:.2f}", False, 1),
    ("control_wards", "Control wards", "{:.0f}", True, 1),
)


def role_stats(conn: psycopg.Connection, puuid: str, position: str, games: int = 50) -> dict | None:
    """The player's per-minute numbers over their last ranked games in one role."""
    rows = _rows(conn, """SELECT * FROM participant_builds WHERE puuid = %s AND position = %s
                           AND queue_id IN (420, 440) AND NOT remake ORDER BY game_start DESC LIMIT %s""",
                 (puuid, position, games))
    if len(rows) < 5:
        return None
    minutes = sum(r["duration_s"] for r in rows) / 60
    return {"games": len(rows), "cs_min": sum(r["cs"] for r in rows) / minutes,
            "dmg_min": sum(r["damage"] for r in rows) / minutes,
            "vision_min": sum(r["vision_score"] for r in rows) / minutes,
            "kp": fmean((r["kills"] + r["assists"]) / max(1, r["team_kills"]) for r in rows),
            "deaths_10": sum(r["deaths"] for r in rows) / (minutes / 10),
            "control_wards": fmean(r["control_wards"] for r in rows)}


def benchmarks(table: dict, position: str, mine: dict | None = None, tier: str | None = None) -> dict:
    """Typical (median) numbers at each rank in one role, the rank each of the player's numbers
    matches, and the biggest step to the next rank."""
    from riftwatch.web import insights

    tiers = [t for t in LADDER_BUCKETS if (t, position) in table]
    rows = []
    for key, label, fmt, higher, scale in BENCH:
        medians = [table[(t, position)][key][1] * scale for t in tiers]
        row = {"label": label, "key": key, "higher": higher,
               "cells": [fmt.format(v) for v in medians], "games": [table[(t, position)][key][3] for t in tiers]}
        lo, hi = min(medians), max(medians)
        row["pct"] = [round(100 * (v - lo) / (hi - lo)) if hi > lo else 50 for v in medians]
        if mine:
            v = mine[key] * scale
            met = [t for t, m in zip(tiers, medians, strict=True) if (v >= m if higher else v <= m)]
            row["you"] = fmt.format(v)
            row["like"] = insights.TIER_NAME.get(met[-1], met[-1].title()) if met else "below Iron"
            row["met"] = [t in met for t in tiers]
        rows.append(row)
    step = None
    if mine and tier in tiers and tiers.index(tier) + 1 < len(tiers):
        nxt = tiers[tiers.index(tier) + 1]
        gaps = []
        for key, label, fmt, higher, scale in BENCH:
            target = table[(nxt, position)][key][1] * scale
            v = mine[key] * scale
            short = (target - v) if higher else (v - target)
            if short > 0 and target:
                gaps.append((short / abs(target), label, fmt.format(v), fmt.format(target)))
        if gaps:
            _, label, have, want = max(gaps)
            step = {"next": insights.TIER_NAME.get(nxt, nxt.title()), "label": label, "have": have, "want": want}
    return {"tiers": [insights.TIER_NAME.get(t, t.title()) for t in tiers], "tier_keys": tiers,
            "rows": rows, "step": step, "mine": mine}


# -- a game's event log ------------------------------------------------------------------------

def event_log(timeline: dict | None, players: list[dict], gd: GameData, me_pid: int | None,
              me_team: int | None) -> list[dict]:
    """Kills, objectives and towers for everyone, and the player's own finished items and
    level 6/11/16, in order."""
    from riftwatch.web.mapview import _describe

    if not timeline:
        return []
    champ_of = {p["participant_id"]: gd.champion(p["champion_id"]).name for p in players}
    team = me_team or 100
    out = []
    for frame in timeline.get("info", {}).get("frames", []):
        for ev in frame.get("events", []):
            kind, ts = ev.get("type"), ev.get("timestamp", 0)
            t = f"{ts // 60000}:{(ts // 1000) % 60:02d}"
            mine = me_pid is not None and me_pid in (ev.get("killerId"), ev.get("victimId"),
                                                     ev.get("participantId"), *(ev.get("assistingParticipantIds") or []))
            if kind == "CHAMPION_KILL":
                text = _describe(ev, champ_of, me_pid or -1, team)
                icon = "kill" if ev.get("killerId") == me_pid else "death" if ev.get("victimId") == me_pid else "fight"
            elif kind in ("ELITE_MONSTER_KILL", "BUILDING_KILL"):
                text = _describe(ev, champ_of, me_pid or -1, team)
                icon = "objective" if kind == "ELITE_MONSTER_KILL" else "tower"
                ours = (ev.get("killerTeamId") == team) if kind == "ELITE_MONSTER_KILL" else (ev.get("teamId") != team)
                icon += " ours" if ours else " theirs"
            elif kind == "ITEM_PURCHASED" and ev.get("participantId") == me_pid:
                it = gd.item(ev.get("itemId", 0))
                if not it or not (it.is_legendary or it.is_boots):
                    continue
                text, icon = f"{t} You finished {it.name}", "item"
            elif kind == "LEVEL_UP" and ev.get("participantId") == me_pid and ev.get("level") in (6, 11, 16):
                text, icon = f"{t} You reached level {ev['level']}", "level"
            else:
                continue
            if text:
                out.append({"t": ts, "text": text, "icon": icon, "mine": bool(mine)})
    return sorted(out, key=lambda e: e["t"])


def review_example() -> dict:
    """Illustrative game for the public guide. No player records or inference required."""
    series = [[minute * 60, blue] for minute, blue in enumerate([
        50, 50, 51, 48, 46, 47, 53, 54, 58, 57, 64, 59, 56, 48, 46, 47,
        51, 55, 60, 61, 67, 65, 60, 62, 39, 37, 41, 35, 29, 31, 19, 12, 4,
    ])]
    series.insert(24, [1439, 62])
    end = series[-1][0]
    plays = [
        {"clock": "13:00", "t": 780000, "text": "Red took the mid tower", "before": 56, "after": 48},
        {"clock": "20:00", "t": 1200000, "text": "Blue won the dragon fight", "before": 61, "after": 67},
        {"clock": "24:00", "t": 1440000, "text": "Red secured Baron", "before": 62, "after": 39, "turn": True},
        {"clock": "30:00", "t": 1800000, "text": "Red broke the base", "before": 31, "after": 19},
    ]
    marks = [dict(play, n=i) for i, play in enumerate(plays, 1)]
    return {"chart": win_chart(series, end, marks), "plays": plays,
            "end_s": end, "data": json.dumps({"series": series, "end": end, "team": None}),
            "turning": {"clock": "24:00", "t": 1440000, "text": "Red secured Baron",
                        "winner": "Blue", "before": 62, "after": 39, "kind": "swing"}}
