"""Champion statistics from the games RiftWatch has stored: a tier list and per-champion
builds, like the champion pages of op.gg and u.gg.

Ranked solo games only, remakes left out. Rates are over the games in scope (a patch, a rank
group): pick rate = games played / games in scope, ban rate = games banned / games in scope.
Win rates are shrunk towards 50% by PRIOR_GAMES (a champion 3-0 isn't a 100% champion), and a
champion's tier combines that win rate with how popular it is, ranked within its role.
"""

from __future__ import annotations

import math
import threading
import time
from collections import Counter, defaultdict
from statistics import median
from typing import Any

import psycopg
from psycopg.rows import dict_row

from riftwatch.stats import patches as patch_notes
from riftwatch.stats.mastery import breakdown

RANKED_SOLO = 420
PRIOR_GAMES = 40
MIN_GAMES = 20            # a champion needs this many games in a role to be listed
MIN_ROLE_SHARE = 0.08     # ... and this share of its own games
MIN_MATCHUP = 6           # matchups with fewer games aren't shown
CACHE_S = 600
RANKS = {
    "all": ("All ranks", None),
    "master_plus": ("Master+", ("MASTER_PLUS",)),
    "diamond_plus": ("Diamond+", ("DIAMOND", "MASTER_PLUS")),
    "emerald_plus": ("Emerald+", ("EMERALD", "DIAMOND", "MASTER_PLUS")),
    "platinum_plus": ("Platinum+", ("PLATINUM", "EMERALD", "DIAMOND", "MASTER_PLUS")),
    "gold_minus": ("Gold and below", ("IRON", "BRONZE", "SILVER", "GOLD")),
}
TIER_CUTS = ((0.05, "S+"), (0.17, "S"), (0.40, "A"), (0.70, "B"), (0.90, "C"), (1.01, "D"))

_cache: dict[tuple, tuple[float, Any]] = {}
_lock = threading.Lock()


def _cached(key: tuple, build, fresh: bool = False):
    now = time.monotonic()
    with _lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < CACHE_S and not fresh:
            return hit[1]
    value = build()
    with _lock:
        _cache[key] = (now, value)
    return value


cached = _cached           # for other pages' slow numbers, on the same 10-minute clock


def clear_cache() -> None:
    with _lock:
        _cache.clear()


def _scope(patch: str | None, rank: str, server: str = "") -> tuple[str, list]:
    """SQL selecting the match ids in scope, and its parameters."""
    where, params = ["queue_id = %s"], [RANKED_SOLO]
    where.append("NOT EXISTS (SELECT 1 FROM participant_builds rem "
                 "WHERE rem.match_id = matches.match_id AND rem.remake)")
    if patch:
        where.append("patch = %s")
        params.append(patch)
    if server:
        where.append("platform = %s")
        params.append(server)
    buckets = RANKS.get(rank, RANKS["all"])[1]
    if buckets:
        where.append("match_id IN (SELECT match_id FROM match_samples WHERE tier_bucket = ANY(%s))")
        params.append(list(buckets))
    return f"SELECT match_id FROM matches WHERE {' AND '.join(where)}", params


def patches(conn: psycopg.Connection) -> list[tuple[str, int]]:
    def build():
        rows = conn.execute("SELECT patch, count(*) FROM matches WHERE queue_id = %s "
                            "GROUP BY patch", (RANKED_SOLO,)).fetchall()
        return sorted(rows, key=lambda r: [int(x) for x in r[0].split(".") if x.isdigit()],
                      reverse=True)
    return _cached(("patches",), build)


def shrunk(wins: float, games: float) -> float:
    return (wins + PRIOR_GAMES * 0.5) / (games + PRIOR_GAMES)


def tier_list(conn: psycopg.Connection, patch: str | None = None, rank: str = "all",
              changes: dict[int, list[dict]] | None = None,
              systems: list[dict] | None = None, fresh: bool = False, *, server: str = "") -> dict:
    """Every champion in every role it's really played in, with win, pick and ban rates and a
    tier, plus its hardest lane matchups. With ``changes`` (champion id -> patch-note changes,
    see stats.patches) each changed champion's score is nudged for buffs and nerfs the data
    predates, and ``tier_raw`` keeps the tier the data alone gives. ``systems`` (item changes
    from stats.patches.systems) move each champion by how often it buys the item."""
    return _cached(("tiers", patch, rank, server, bool(changes or systems)),
                   lambda: _tier_list(conn, patch, rank, changes or {}, systems or [], server), fresh)


def _assign_tiers(group: list[dict], key: str, field: str) -> None:
    group.sort(key=lambda r: -r[key])
    for i, r in enumerate(group):
        share = (i + 0.5) / len(group)
        r[field] = next(t for cut, t in TIER_CUTS if share < cut)


def _tier_list(conn: psycopg.Connection, patch: str | None, rank: str,
               changes: dict[int, list[dict]], systems: list[dict], server="") -> dict:
    scope, params = _scope(patch, rank, server)
    total = conn.execute(f"SELECT count(*) FROM ({scope}) s", params).fetchone()[0]
    if not total:
        return {"games": 0, "rows": []}
    picks = conn.execute(
        f"""SELECT champion_id, position, count(*), sum(win::int), avg(kills)::float8,
                   avg(deaths)::float8, avg(assists)::float8
              FROM participant_builds JOIN ({scope}) s USING (match_id)
             WHERE NOT remake AND position <> '' GROUP BY 1, 2""", params).fetchall()
    bans = dict(conn.execute(
        f"""SELECT champion_id, count(DISTINCT match_id) FROM match_bans
              JOIN ({scope}) s USING (match_id) GROUP BY 1""", params).fetchall())
    matchups = conn.execute(
        f"""SELECT champion_id, position, opponent_champion_id, count(*), sum(win::int)
              FROM participant_builds JOIN ({scope}) s USING (match_id)
             WHERE NOT remake AND position <> '' AND opponent_champion_id IS NOT NULL
             GROUP BY 1, 2, 3 HAVING count(*) >= %s""", [*params, MIN_MATCHUP]).fetchall()
    worst: dict[tuple, list] = defaultdict(list)
    for champ, pos, opp, n, w in matchups:
        worst[(champ, pos)].append((shrunk(w, n), opp, n, w))
    per_champ = Counter()
    for champ, _, n, *_ in picks:
        per_champ[champ] += n
    rows = []
    for champ, pos, n, w, k, d, a in picks:
        if n < MIN_GAMES or n < MIN_ROLE_SHARE * per_champ[champ]:
            continue
        counters = sorted(worst[(champ, pos)])[:3]
        rows.append({"champion_id": champ, "position": pos, "games": n, "wins": w,
                     "win_rate": 100 * w / n, "win_rate_shrunk": 100 * shrunk(w, n),
                     "pick_rate": 100 * n / total, "ban_rate": 100 * bans.get(champ, 0) / total,
                     "role_share": 100 * n / per_champ[champ],
                     "kda": (k + a) / max(d, 0.01),
                     "counters": [{"champion_id": opp, "games": cn,
                                   "win_rate": 100 * cw / cn} for _, opp, cn, cw in counters]})
    counts = ([(patch, total)] if patch else
              conn.execute(f"SELECT patch, count(*) FROM matches JOIN ({scope}) pool USING (match_id) "
                           "WHERE patch IS NOT NULL GROUP BY patch", params).fetchall())
    # How often each champion in each role bought a changed item (bought at any point, from
    # the timeline's purchases, or finished with it).
    item_ids = sorted({i for c in systems for i in c["ids"]})
    bought: dict[tuple, dict[int, int]] = defaultdict(dict)
    if item_ids:
        for champ, pos, item, n in conn.execute(
                f"""SELECT b.champion_id, b.position, x.item, count(DISTINCT b.match_id)
                      FROM participant_builds b JOIN ({scope}) s USING (match_id),
                           LATERAL unnest(coalesce(b.purchases, '{{}}'::int[]) || coalesce(b.items, '{{}}'::int[])) x(item)
                     WHERE NOT b.remake AND b.position <> '' AND x.item = ANY(%s)
                     GROUP BY 1, 2, 3""", [*params, item_ids]):
            bought[(champ, pos)][item] = n
    for pos in {r["position"] for r in rows}:
        group = [r for r in rows if r["position"] == pos]
        mid_pick = median(r["pick_rate"] for r in group)
        for r in group:
            r["score_raw"] = (r["win_rate_shrunk"] - 50) + 1.5 * math.log(r["pick_rate"] / mid_pick)
            mine = changes.get(r["champion_id"], [])
            usage = {i: n / r["games"] for i, n in bought[(r["champion_id"], pos)].items()}
            item_shift, items = patch_notes.system_shift(systems, usage, counts)
            r["patch_changes"] = mine
            r["item_changes"] = items
            r["patch_mark"] = patch_notes.mark(mine, items)
            r["patch_shift"] = patch_notes.shift(mine, counts) + item_shift
            r["score"] = r["score_raw"] + r["patch_shift"]
        _assign_tiers(group, "score_raw", "tier_raw")
        _assign_tiers(group, "score", "tier")
        for i, r in enumerate(group):
            r["role_rank"] = i + 1
    rows.sort(key=lambda r: -r["score"])
    return {"games": total, "rows": rows}


def champion(conn: psycopg.Connection, champion_id: int, position: str | None = None,
             patch: str | None = None, rank: str = "all", is_legendary=None, is_boots=None,
             is_starter=None, *, server: str = "") -> dict:
    """Builds, runes, spells, skill order and matchups for one champion in one role."""
    key = ("champion", champion_id, position, patch, rank, server)
    return _cached(key, lambda: _champion(conn, champion_id, position, patch, rank,
                                          is_legendary or (lambda i: False),
                                          is_boots or (lambda i: False),
                                          is_starter or (lambda i: False), server))


def _champion(conn, champion_id, position, patch, rank, is_legendary, is_boots, is_starter, server=""):
    scope, params = _scope(patch, rank, server)
    total = conn.execute(f"SELECT count(*) FROM ({scope}) s", params).fetchone()[0] or 1
    with conn.cursor(row_factory=dict_row) as cur:
        all_rows = cur.execute(
            f"""SELECT match_id, participant_id, game_start, puuid, position, win, kills, deaths, assists, cs, damage, gold, duration_s,
                       items, spells, keystone, primary_style, sub_style, perks, skill_order,
                       purchases, purchase_s, opponent_champion_id
                  FROM participant_builds JOIN ({scope}) s USING (match_id)
                 WHERE champion_id = %s AND NOT remake""", [*params, champion_id]).fetchall()
    if not all_rows:
        return {"games": 0}
    roles = Counter(r["position"] for r in all_rows if r["position"])
    if position and position not in roles:
        return {"games": 0}
    position = position if position in roles else (roles.most_common(1)[0][0] if roles else "")
    rows = [r for r in all_rows if r["position"] == position] or all_rows
    n = len(rows)
    wins = sum(r["win"] for r in rows)
    bans = conn.execute(f"""SELECT count(DISTINCT match_id) FROM match_bans
                              JOIN ({scope}) s USING (match_id) WHERE champion_id = %s""",
                        [*params, champion_id]).fetchone()[0]
    minutes = sum(r["duration_s"] for r in rows) / 60 or 1

    def top(key_of, limit: int, min_games: int = 2):
        tally: dict[Any, list[int]] = defaultdict(lambda: [0, 0])
        for r in rows:
            key = key_of(r)
            if key is None:
                continue
            tally[key][0] += 1
            tally[key][1] += r["win"]
        best = sorted(((k, g, w) for k, (g, w) in tally.items() if g >= min_games),
                      key=lambda kgw: (-kgw[1], -kgw[2]))[:limit]
        return [{"key": k, "games": g, "wins": w, "win_rate": 100 * w / g,
                 "pick_rate": 100 * g / n} for k, g, w in best]

    def starting(r):
        items = [i for i, s in zip(r["purchases"] or [], r["purchase_s"] or [], strict=False)
                 if s <= 60 and is_starter(i)]
        return tuple(sorted(items)) or None

    def core(r, count=3):
        done = [i for i in (r["purchases"] or []) if is_legendary(i)]
        unique = list(dict.fromkeys(done))
        return tuple(unique[:count]) if len(unique) >= count else None

    def boots(r):
        return next((i for i in (r["purchases"] or []) if is_boots(i)), None)

    def nth_item(r, k):
        unique = list(dict.fromkeys(i for i in (r["purchases"] or []) if is_legendary(i)))
        return unique[k] if len(unique) > k else None

    def max_order(r):
        """Which of Q, W, E is maxed first, second, third (from the first 15 level-ups)."""
        order = (r["skill_order"] or "")[:15]
        if len(order) < 9:
            return None
        counts = {k: order.count(k) for k in "QWE"}
        reached = {}
        for k in "QWE":
            ups = [i for i, s in enumerate(order) if s == k]
            reached[k] = ups[4] if len(ups) >= 5 else 99 + (5 - counts[k]) * 10
        return tuple(sorted("QWE", key=lambda k: reached[k]))

    matchups: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["opponent_champion_id"]:
            matchups[r["opponent_champion_id"]][0] += 1
            matchups[r["opponent_champion_id"]][1] += r["win"]
    vs = [{"champion_id": c, "games": g, "wins": w, "win_rate": 100 * w / g,
           "shrunk": 100 * shrunk(w, g)} for c, (g, w) in matchups.items() if g >= MIN_MATCHUP]
    skill_strings = top(lambda r: (r["skill_order"] or "")[:15] if len(r["skill_order"] or "") >= 15 else None, 1)
    return {
        "mastery": breakdown(champion_id, rows),
        "power": _power_spikes(conn, rows, is_legendary),
        "guide": _guide(rows, is_legendary),
        "experience": _player_samples(conn, rows, scope, params, position),
        "games": n, "wins": wins, "win_rate": 100 * wins / n, "pick_rate": 100 * n / total,
        "ban_rate": 100 * bans / total, "position": position, "scope_games": total,
        "roles": [{"position": p, "games": g, "share": 100 * g / sum(roles.values())}
                  for p, g in roles.most_common()],
        "kda": (sum(r["kills"] for r in rows) + sum(r["assists"] for r in rows))
               / max(sum(r["deaths"] for r in rows), 1),
        "cs_min": sum(r["cs"] for r in rows) / minutes,
        "dmg_min": sum(r["damage"] for r in rows) / minutes,
        "runes": top(lambda r: (r["keystone"], r["primary_style"], r["sub_style"])
                     if r["keystone"] else None, 3),
        "rune_pages": top(lambda r: tuple(r["perks"]) if r["perks"] else None, 1),
        "spells": top(lambda r: tuple(sorted(r["spells"])) if r["spells"] else None, 2),
        "starting": top(starting, 3),
        "boots": top(boots, 3),
        "core": top(core, 5),
        "fourth": top(lambda r: nth_item(r, 3), 4),
        "fifth": top(lambda r: nth_item(r, 4), 4),
        "sixth": top(lambda r: nth_item(r, 5), 4),
        "skill_max": top(max_order, 2),
        "skill_order": skill_strings[0]["key"] if skill_strings else None,
        "counters": sorted(vs, key=lambda v: v["shrunk"])[:6],
        "best_against": sorted(vs, key=lambda v: -v["shrunk"])[:6],
    }


def leaderboard_names(conn: psycopg.Connection, puuids: list[str]) -> dict[str, tuple[str, str]]:
    """Riot IDs RiftWatch has seen for these players (from their newest stored game)."""
    rows = conn.execute(
        """SELECT DISTINCT ON (puuid) puuid, riot_name, riot_tag FROM participant_builds
            WHERE puuid = ANY(%s) AND riot_name IS NOT NULL ORDER BY puuid, game_start DESC""",
        (puuids,)).fetchall()
    return {p: (n, t) for p, n, t in rows}


PARTNER_ROLE = {"BOTTOM": "UTILITY", "UTILITY": "BOTTOM", "JUNGLE": "MIDDLE", "MIDDLE": "JUNGLE",
                "TOP": "JUNGLE"}


def partners(conn: psycopg.Connection, champion_id: int, position: str | None,
             min_games: int = MIN_MATCHUP, limit: int = 6, *, patch=None, rank="all", server="") -> dict:
    """The teammates in the partner role (support for an ADC, jungler for a mid laner...) this
    champion wins most with, ranked by win rate pulled towards 50% for small samples."""
    partner = PARTNER_ROLE.get(position or "")
    if partner is None:
        return {"role": None, "rows": []}
    scope, params = _scope(patch, rank, server)
    rows = conn.execute(
        f"""SELECT p.champion_id, count(*), sum(x.win::int)
             FROM participant_builds x JOIN ({scope}) pool ON pool.match_id = x.match_id
             JOIN participant_builds p ON p.match_id = x.match_id AND p.team_id = x.team_id
                                      AND p.position = %s
            WHERE x.champion_id = %s AND x.position = %s AND NOT x.remake
            GROUP BY 1 HAVING count(*) >= %s""",
        (*params, partner, champion_id, position, min_games)).fetchall()
    ranked = sorted(rows, key=lambda r: -shrunk(r[2], r[1]))[:limit]
    return {"role": partner, "rows": [{"champion_id": c, "adjusted": 100 * shrunk(w, n), "games": n, "wins": w, "win_rate": 100 * w / n}
                                      for c, n, w in ranked]}


def matchup_table(conn: psycopg.Connection, champion_id: int, position: str | None,
                  min_games: int = MIN_MATCHUP, *, patch=None, rank="all", server="") -> list[dict]:
    """Every lane opponent with enough ranked games: record, and the average gold and CS lead
    at 15 minutes (from the stored per-minute features)."""
    if not position:
        return []
    scope, params = _scope(patch, rank, server)
    rows = conn.execute(
        f"""SELECT x.opponent_champion_id, count(*), sum(x.win::int),
                  avg(f.gold_diff)::float8, avg(f.cs_diff)::float8, count(f.gold_diff), count(f.cs_diff)
             FROM participant_builds x JOIN ({scope}) pool ON pool.match_id = x.match_id
             LEFT JOIN participant_minute_features f
                    ON f.match_id = x.match_id AND f.participant_id = x.participant_id AND f.minute = 15
            WHERE x.champion_id = %s AND x.position = %s AND NOT x.remake
              AND x.opponent_champion_id IS NOT NULL
            GROUP BY 1 HAVING count(*) >= %s""", (*params, champion_id, position, min_games)).fetchall()
    return sorted(({"champion_id": opp, "games": n, "wins": w, "win_rate": 100 * w / n,
                    "shrunk": 100 * shrunk(w, n), "gold15": g, "cs15": cs, "lane_games": lg, "cs_games": cg}
                   for opp, n, w, g, cs, lg, cg in rows), key=lambda r: -r["games"])


def item_usage(conn: psycopg.Connection, champion_id: int, position: str | None,
               item_ids: list[int]) -> dict[int, float]:
    """Share of the champion's ranked games (in this role) in which it bought each item."""
    if not item_ids or not position:
        return {}
    n = conn.execute("""SELECT count(*) FROM participant_builds WHERE champion_id = %s AND position = %s
                          AND queue_id = %s AND NOT remake""", (champion_id, position, RANKED_SOLO)).fetchone()[0]
    if not n:
        return {}
    rows = conn.execute(
        """SELECT x.item, count(DISTINCT b.match_id)
             FROM participant_builds b,
                  LATERAL unnest(coalesce(b.purchases, '{}'::int[]) || coalesce(b.items, '{}'::int[])) x(item)
            WHERE b.champion_id = %s AND b.position = %s AND b.queue_id = %s AND NOT b.remake
              AND x.item = ANY(%s) GROUP BY 1""", (champion_id, position, RANKED_SOLO, item_ids)).fetchall()
    return {item: count / n for item, count in rows}


def main_position(conn: psycopg.Connection, champion_id: int) -> str | None:
    """The role a champion is played in most in stored ranked games."""
    row = conn.execute("""SELECT position FROM participant_builds WHERE champion_id = %s AND position <> ''
                            AND queue_id IN (420, 440) GROUP BY 1 ORDER BY count(*) DESC LIMIT 1""",
                       (champion_id,)).fetchone()
    return row[0] if row else None


def counter_picks(conn: psycopg.Connection, enemy_id: int, position: str,
                  min_games: int = MIN_MATCHUP) -> list[dict]:
    """Every champion seen laning against ``enemy_id`` in ``position`` with enough ranked games,
    best first (win rate pulled towards 50% for small samples), with the average gold and CS
    lead at 15 minutes."""
    rows = conn.execute(
        """SELECT x.champion_id, count(*), sum(x.win::int),
                  avg(f.gold_diff)::float8, avg(f.cs_diff)::float8
             FROM participant_builds x
             LEFT JOIN participant_minute_features f
                    ON f.match_id = x.match_id AND f.participant_id = x.participant_id AND f.minute = 15
            WHERE x.opponent_champion_id = %s AND x.position = %s AND x.queue_id IN (420, 440)
              AND NOT x.remake
            GROUP BY 1 HAVING count(*) >= %s""", (enemy_id, position, min_games)).fetchall()
    out = [{"champion_id": c, "games": n, "wins": w, "win_rate": 100 * w / n,
            "shrunk": 100 * shrunk(w, n), "gold15": g, "cs15": cs} for c, n, w, g, cs in rows]
    return sorted(out, key=lambda r: -r["shrunk"])


def win_rate_curves(conn: psycopg.Connection, champion_id: int, position: str | None, *, patch=None, rank="all", server="") -> dict:
    """Win rate by game length and by patch, for the champion page's charts."""
    if not position:
        return {"length": [], "patch": []}
    scope, params = _scope(patch, rank, server)
    length = conn.execute(
        f"""SELECT CASE WHEN duration_s < 1200 THEN 0 WHEN duration_s < 1500 THEN 1
                       WHEN duration_s < 1800 THEN 2 WHEN duration_s < 2100 THEN 3 ELSE 4 END b,
                  count(*), sum(win::int)
             FROM participant_builds JOIN ({scope}) pool USING (match_id) WHERE champion_id = %s AND position = %s
              AND NOT remake GROUP BY 1 ORDER BY 1""",
        (*params, champion_id, position)).fetchall()
    labels = ("under 20", "20-25", "25-30", "30-35", "35+")
    history, args = _scope(None, rank, server)
    by_patch = conn.execute(
        f"""SELECT patch, count(*), sum(win::int) FROM participant_builds JOIN ({history}) pool USING (match_id)
            WHERE champion_id = %s AND position = %s AND patch IS NOT NULL AND NOT remake
            GROUP BY 1""", (*args, champion_id, position)).fetchall()
    return {"length": [{"label": labels[b], "games": n, "win_rate": 100 * w / n} for b, n, w in length],
            "patch": _patch_history(by_patch)}


def mains(conn: psycopg.Connection, puuids: list[str], top: int = 3) -> dict[str, dict]:
    """Each player's most-played champions and role in stored ranked games."""
    if not puuids:
        return {}
    champs: dict[str, list[tuple[int, int]]] = defaultdict(list)
    roles: dict[str, Counter] = defaultdict(Counter)
    for puuid, champ, position, n in conn.execute(
            """SELECT puuid, champion_id, position, count(*) FROM participant_builds
                WHERE puuid = ANY(%s) AND queue_id IN (420, 440) AND NOT remake GROUP BY 1, 2, 3""",
            (puuids,)):
        champs[puuid].append((n, champ))
        if position:
            roles[puuid][position] += n
    out = {}
    for puuid, rows in champs.items():
        merged: Counter = Counter()
        for n, champ in rows:
            merged[champ] += n
        out[puuid] = {"champions": [{"champion_id": c, "games": n} for c, n in merged.most_common(top)],
                      "role": roles[puuid].most_common(1)[0][0] if roles[puuid] else None,
                      "games": sum(merged.values())}
    return out


def build_paths(conn: psycopg.Connection, champion_id: int, position: str | None, is_legendary,
                firsts: int = 4, seconds: int = 3, *, patch=None, rank="all", server="") -> list[dict]:
    """The most common first finished items, and for each the second items bought after it,
    with games and win rates."""
    if not position:
        return []
    return _cached(("paths", champion_id, position, firsts, seconds, patch, rank, server), lambda: _build_paths(conn, champion_id, position,
                                                                         is_legendary, firsts, seconds, patch, rank, server))


def _build_paths(conn, champion_id, position, is_legendary, firsts, seconds, patch=None, rank="all", server=""):
    scope, params = _scope(patch, rank, server)
    first: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    pair: dict[tuple[int, int], list[int]] = defaultdict(lambda: [0, 0])
    for purchases, items, win in conn.execute(
            f"""SELECT purchases, items, win FROM participant_builds JOIN ({scope}) pool USING (match_id)
                WHERE champion_id = %s AND position = %s AND NOT remake""", (*params, champion_id, position)):
        seq: list[int] = []
        for i in (purchases or []):
            if i and i not in seq and is_legendary(i):
                seq.append(i)
            if len(seq) == 2:
                break
        if not seq:
            continue
        first[seq[0]][0] += 1
        first[seq[0]][1] += win
        if len(seq) == 2:
            pair[(seq[0], seq[1])][0] += 1
            pair[(seq[0], seq[1])][1] += win
    out = []
    for item, (n, w) in sorted(first.items(), key=lambda kv: -kv[1][0])[:firsts]:
        if n < 10:
            continue
        nexts = sorted(((m, (pn, pw)) for (a, m), (pn, pw) in pair.items() if a == item and pn >= 5),
                       key=lambda kv: -kv[1][0])[:seconds]
        out.append({"item": item, "games": n, "win_rate": 100 * w / n,
                    "next": [{"item": m, "games": pn, "win_rate": 100 * pw / pn} for m, (pn, pw) in nexts]})
    return out


def matchup_detail(conn: psycopg.Connection, champion_id: int, opponent_id: int, position: str,
                   is_legendary, puuid: str | None = None, *, patch=None, rank="all", server="") -> dict:
    """One lane matchup in depth: the record overall and in Master+, the item starts and
    keystones that won it, recent Master+ games of it, and the player's own games of it."""
    from psycopg.rows import dict_row

    scope, params = _scope(patch, rank, server)
    with conn.cursor(row_factory=dict_row) as cur:
        rows = cur.execute(
            f"""SELECT b.*, s.tier_bucket FROM participant_builds b
                 JOIN ({scope}) pool ON pool.match_id = b.match_id
                 LEFT JOIN match_samples s ON s.match_id = b.match_id
                WHERE b.champion_id = %s AND b.opponent_champion_id = %s AND b.position = %s
                  AND NOT b.remake
                ORDER BY b.game_start DESC""", (*params, champion_id, opponent_id, position)).fetchall()

    def record(rs):
        return {"games": len(rs), "wins": sum(r["win"] for r in rs),
                "win_rate": 100 * sum(r["win"] for r in rs) / len(rs) if rs else None}

    starts: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
    keys: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        seq: list[int] = []
        for i in (r["purchases"] or []):
            if i and i not in seq and is_legendary(i):
                seq.append(i)
            if len(seq) == 2:
                break
        if len(seq) == 2:
            starts[tuple(seq)][0] += 1
            starts[tuple(seq)][1] += r["win"]
        if r["keystone"]:
            keys[r["keystone"]][0] += 1
            keys[r["keystone"]][1] += r["win"]

    def ranked(d, n):
        return [{"key": k, "games": g, "win_rate": 100 * w / g, "shrunk": 100 * shrunk(w, g)}
                for k, (g, w) in sorted(d.items(), key=lambda kv: -kv[1][0]) if g >= 3][:n]

    high = [r for r in rows if r["tier_bucket"] == "MASTER_PLUS"]
    return {"all": record(rows), "high": record(high), "builds": ranked(starts, 4), "keystones": ranked(keys, 3),
            "high_games": high[:10],
            "mine": [r for r in rows if puuid and r["puuid"] == puuid][:10]}


# Champion guide. Keep observations separate from the scores used for ordering.
GUIDE_MIN = 20


def _options(pairs, baseline, limit=3):
    totals = defaultdict(lambda: [0, 0])
    for key, win in pairs:
        if key:
            totals[key][0] += 1
            totals[key][1] += int(win)
    options = []
    for key, (n, wins) in totals.items():
        if n < GUIDE_MIN:
            continue
        estimate = (wins + PRIOR_GAMES * baseline) / (n + PRIOR_GAMES)
        options.append(dict(key=key, games=n, wins=wins, observed=100*wins/n,
                            estimate=100*estimate, delta=100*(estimate-baseline)))
    return sorted(options, key=lambda x: (-x["estimate"], -x["games"], x["key"]))[:limit]


def _guide(rows, legendary):
    base = sum(r["win"] for r in rows) / len(rows)
    builds, runes, skills, opponents = [], [], [], []
    situations = defaultdict(list)
    for r in rows:
        won = r["win"]
        bought = tuple(dict.fromkeys(i for i in r["purchases"] or () if i and legendary(i)))
        if len(bought) >= 2:
            builds.append((bought[:2], won))
        enemy = r["opponent_champion_id"]
        if enemy:
            opponents.append((enemy, won))
            if bought:
                situations[enemy].append((bought[0], won))
        perks = tuple((r["perks"] or ())[:6])
        if len(perks) == 6 and all(perks) and len(set(perks)) == 6:
            runes.append((perks, won))
        opening = (r["skill_order"] or "")[:3]
        if len(opening) == 3 and set(opening) <= set("QWE"):
            skills.append((opening, won))
    by_enemy = []
    for enemy, pairs in situations.items():
        choices = _options(pairs, sum(w for _, w in pairs) / len(pairs), 2)
        if choices:
            by_enemy.append(dict(enemy=enemy, choices=choices, games=len(pairs)))
    matchups = _options(opponents, base, len(opponents))
    return dict(builds=_options(builds, base), runes=_options(runes, base),
                skills=_options(skills, base),
                situations=sorted(by_enemy, key=lambda x: (-x["games"], x["enemy"])),
                counters=[x for x in reversed(matchups) if x["delta"] < 0][:5],
                favorable=[x for x in matchups if x["delta"] > 0][:5])


def _experience(records):
    """Compare player means, weighting each distinct player once."""
    groups = {"specialists": [], "occasional": []}
    for total, played, wins in records:
        if total < 20 or not 0 < played <= total or not 0 <= wins <= played:
            continue
        if played / total >= .7:
            groups["specialists"].append((played, wins))
        elif played / total <= .2:
            groups["occasional"].append((played, wins))
    report = {}
    for key, values in groups.items():
        n = len(values)
        games = sum(g for g, _ in values)
        rates = [100*w/g for g, w in values]
        mean = sum(rates)/n if n >= 10 and games >= 50 else None
        report[key] = dict(players=n, games=games, rate=mean)
    a, b = report["specialists"]["rate"], report["occasional"]["rate"]
    report["gap"] = a-b if a is not None and b is not None else None
    return report


def _player_samples(conn, rows, scope, params, position):
    counts = defaultdict(lambda: [0, 0])
    for r in rows:
        if r.get("puuid"):
            counts[r["puuid"]][0] += 1
            counts[r["puuid"]][1] += int(r["win"])
    if not counts:
        return _experience([])
    histories = conn.execute(
        f"""SELECT puuid, count(*) FROM participant_builds JOIN ({scope}) pool USING (match_id)
             WHERE position = %s AND NOT remake AND puuid = ANY(%s)
             GROUP BY puuid HAVING count(*) >= 20""", [*params, position, list(counts)]).fetchall()
    return _experience((total, *counts[player]) for player, total in histories)


def _item_windows(row, legendary):
    """First three distinct completed items. Never infer purchase order from inventory."""
    items, stamps = row["purchases"] or (), row["purchase_s"] or ()
    if len(items) != len(stamps):
        return []
    completed = []
    seen = set()
    last = 0
    for item, second in zip(items, stamps):
        if type(second) is not int or second < last or second > row["duration_s"]:
            return []
        last = second
        if len(completed) == 3 or not item or item in seen or not legendary(item):
            continue
        if not second:
            return []
        seen.add(item)
        completed.append(second)
    return completed


def _power_spikes(conn, rows, legendary):
    """Compare damage in adjacent three-minute windows in the same game."""
    targets = {}
    timings = defaultdict(list)
    for row in rows:
        key = (row["match_id"], row["participant_id"])
        for slot, second in enumerate(_item_windows(row, legendary), 1):
            timings[slot].append(second)
            minute = second // 60
            if minute >= 3 and (minute + 4) * 60 <= row["duration_s"]:
                targets.setdefault(key, []).append((slot, minute))

    values = defaultdict(dict)
    if len(targets) >= GUIDE_MIN:
        match_ids, players = zip(*targets)
        for mid, pid, minute, damage in conn.execute(
                """SELECT f.match_id, f.participant_id, f.minute, f.damage_to_champions
                     FROM unnest(%s::text[], %s::smallint[]) AS k(match_id, participant_id)
                     JOIN participant_minute_features f USING (match_id, participant_id)""",
                (list(match_ids), list(players))):
            values[mid, pid][minute] = damage

    pairs = defaultdict(list)
    for key, windows in targets.items():
        for slot, m in windows:
            points = [values[key].get(t) for t in (m-3, m, m+1, m+4)]
            if any(x is None or x < 0 for x in points) or points != sorted(points):
                continue
            a, b, c, d = points
            pairs[slot].append(((b-a)/3, (d-c)/3))

    out = []
    for slot, times in timings.items():
        if len(times) < GUIDE_MIN:
            continue
        seconds = round(median(times))
        sample = pairs[slot]
        before = after = None
        if len(sample) >= GUIDE_MIN:
            before = round(sum(a for a, _ in sample)/len(sample))
            after = round(sum(b for _, b in sample)/len(sample))
        out.append(dict(slot=slot, timing=f"{seconds // 60}:{seconds % 60:02d}",
                        completions=len(times), paired=len(sample), before=before, after=after))
    scale = max([v or 0 for x in out for v in (x["before"], x["after"])] + [1])
    return dict(items=out, scale=scale)


def _patch_history(records):
    """Use Wilson intervals so undefeated samples still show uncertainty."""
    out = []
    for patch, n, wins in records:
        parts = patch.split(".")
        if len(parts) != 2 or not all(p.isdigit() for p in parts) or n < 10:
            continue
        p = wins / n
        z = 1.96
        denom = 1 + z*z/n
        center = (p + z*z/(2*n)) / denom
        radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
        out.append(dict(patch=patch, label=f"{int(parts[0])+10}.{parts[1]}", games=n,
                        wins=wins, win_rate=100*p, low=max(0, 100*(center-radius)),
                        high=min(100, 100*(center+radius))))
    out.sort(key=lambda row: tuple(map(int, row["patch"].split("."))))
    out = out[-8:]
    for i, row in enumerate(out):
        row["change"] = row["win_rate"] - out[i-1]["win_rate"] if i else None
    return out
