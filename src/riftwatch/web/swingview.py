"""How the site reads Swing: the Win chance tab (everyone's Swing, the moments that moved the
game and why, the player's items and choices), the profile's Swing panel (where a player gains
and loses it against their role, and the costly habits that repeat) and a champion's choices.

Every number shown is from winprob: the network's chances, Swing's shares, the Shapley split of
each moment, and the choice values (winprob.choices). Nothing here is estimated anew.
"""

from __future__ import annotations

import json
from collections import Counter
from statistics import fmean
from typing import Any

import psycopg

from riftwatch.web.gamedata import POSITIONS, GameData
from riftwatch.winprob import choices
from riftwatch.winprob import swing as swing_calc
from riftwatch.winprob.state import team_of

PART_TIPS = {"draft": "how much the two drafts favoured your team before the game began",
             "kills": "kills and assists",
             "deaths": "your deaths, and half of what your team lost while you were dead",
             "objectives": "dragons, Baron, Elder, heralds, voidgrubs, Atakhan",
             "structures": "towers and inhibitors",
             "items": "finishing items, valued by what they give against this enemy team",
             "economy": "gold and XP earned between fights, and the final push"}
SKILLS = {"Q": "Q", "W": "W", "E": "E"}


def part_keys(sw: dict) -> list[str]:
    """The parts worth showing: draft and items only when the network reads them."""
    return [k for k in swing_calc.PARTS if sw.get("reads_items") or k not in ("draft", "items")]


def parts(v: dict, keys: list[str]) -> list[dict]:
    return [{"key": k, "name": swing_calc.PART_NAMES[k], "value": v.get(k, 0.0), "tip": PART_TIPS[k]} for k in keys]


def tooltip(v: dict, keys: list[str]) -> str:
    """'Kills +4.1, Deaths -3.0, ...' for a tooltip."""
    return ", ".join(f"{swing_calc.PART_NAMES[k]} {v.get(k, 0.0):+.1f}" for k in keys)


def _team_name(side: int, mine: int | None) -> str:
    if mine:
        return "your team" if side == mine else "the enemy"
    return "blue" if side == 100 else "red"


def explain(m: dict, moments: list[dict], side: int, names: dict[int, str], norms: dict,
            mine: int | None = None) -> dict[str, Any]:
    """Why one moment moved the chance as much as it did, seen from ``side``: the Shapley split
    of the jump, its leverage, and for a death who did the damage, where, the timer, the gold
    held and what the enemy took meanwhile."""
    sign = 1 if side == 100 else -1
    why = sorted(((swing_calc.group_name(g), round(sign * v, 1)) for g, v in (m.get("why") or {}).items()),
                 key=lambda x: -abs(x[1]))
    why = [{"label": label, "value": value} for label, value in why if abs(value) >= 0.05]
    lines = []
    lev = swing_calc.leverage(m, norms)
    if lev is not None and m["swing"] >= 0.5:
        stage = ("the first 10 minutes", "minutes 10-20", "minutes 20-30", "after 30 minutes")[min(int(m["t"] // 600_000), 3)]
        kind = {"kills": "kill", "objectives": "objective", "structures": "structure", "items": "finished item"}.get(m["part"], "moment")
        lines.append(f"{lev:.1f}x the swing of a typical {kind} in {stage}"
                     + (": a big moment" if lev >= 2 else ": a smaller one than usual" if lev <= 0.5 else ""))
    death = m.get("death")
    if death and m.get("lost"):
        victim = m["lost"][0]
        who = "you" if mine is not None and victim == mine else names.get(victim, "they")
        text = f"{'You' if who == 'you' else who} died at level {death['level']}"
        if death.get("zone"):
            text += f" in {death['zone'].replace('their', 'your' if who == 'you' else 'their')}"
        foes = death.get("enemies", 0)
        text += f" to {foes} enem{'y' if foes == 1 else 'ies'}"
        if death.get("sources"):
            text += " (" + ", ".join(f"{names.get(s['pid'], '?')} {s['share']}%" for s in death["sources"][:3])
            text += f" of {death['damage']:,} damage)"
        lines.append(text + ".")
        kinds = death.get("kinds") or {}
        if kinds:
            main = max(kinds, key=kinds.get)
            if kinds[main] >= 60:
                lines.append(f"{kinds[main]}% of it was {main} damage.")
        out = f"{'You were' if who == 'you' else who + ' was'} out for {death['timer']} s"
        if death.get("held", 0) >= 300:
            out += f", holding about {death['held']:,} gold"
        if death.get("allies_dead"):
            out += f"; {death['allies_dead']} teammate{'s were' if death['allies_dead'] > 1 else ' was'} already dead"
        lines.append(out + ".")
        lost = [moments[j] for j in death.get("while_dead") or [] if j < len(moments)]
        if lost:
            team = "your team" if mine is not None and victim == mine else "their team"
            lines.append(f"While {'you were' if who == 'you' else 'they were'} dead, the enemy took "
                         + ", ".join(f"{x['text'].split(' took ')[-1].split(' destroyed ')[-1]} ({x['clock']}, -{x['swing']:.1f})"
                                     for x in lost)
                         + f": {death['while_dead_cost']:.1f} points off {team}'s chance.")
    if m.get("dead"):
        down = ", ".join("you" if mine is not None and p == mine else names.get(p, "?") for p in m["dead"])
        lines.append(f"Taken while {down} {'were' if len(m['dead']) > 1 or down == 'you' else 'was'} dead.")
    farm = farm_lines(m, names, mine)
    return {"why": why, "lines": lines, "leverage": lev, "farm": farm}


def farm_lines(m: dict, names: dict[int, str], mine: int | None = None) -> list[dict]:
    """The farm each laner or jungler gave up to make this play (winprob.farm), the player's
    own first: who, the CS, gold and XP, how long they were away and its worth."""
    from riftwatch.winprob.farm import ROLE_NAMES

    rows = []
    for f in sorted(m.get("farm") or [], key=lambda f: (f["pid"] != mine, -abs(f["cost"]))):
        if f["cs"] < 1 and abs(f["cost"]) < 0.05:
            continue
        you = mine is not None and f["pid"] == mine
        who = "You" if you else names.get(f["pid"], "A champion")
        dead = f["pid"] in (m.get("lost") or [])
        what = "dying cost" if dead else "this play cost"
        when = (f"the {f['window'][0]}-{f['window'][1]} window, shared by {f['plays']} plays" if f.get("plays", 1) > 1
                else f"{f['window'][0]}-{f['window'][1]}")
        worth = f.get("worth", f["cost"])
        text = (f"{who}: {what} about {f['cs']:.0f} CS of farm ({f['gold']:,} gold, {f['xp']:,} XP; {when}), "
                f"worth {worth:.1f} points of win chance.")
        if "typical_cs" in f:
            kind = "death" if dead else "play"
            plays = f.get("plays", 1)
            text += (f" A typical {kind} window like it gives up about {f['typical_cs'] * plays:.0f} CS, which the "
                     "chance already expects, so ")
            text += (f"{abs(f['cost']):.1f} more is charged to it." if f["cost"] >= 0.05
                     else f"it's credited {abs(f['cost']):.1f} for costing less." if f["cost"] <= -0.05
                     else "it's about even.")
        rows.append({"pid": f["pid"], "you": you, "who": who, "dead": dead, "cs": f["cs"], "gold": f["gold"],
                     "xp": f["xp"], "cost": f["cost"], "worth": worth, "away": f["away"],
                     "charged": "typical_cs" in f, "text": text})
    return rows


def swing_view(conn: psycopg.Connection, sw: dict, players: list[dict], gd: GameData, me: dict | None,
               model=None, norms: dict | None = None) -> dict:
    """The Win chance tab: the chart, everyone's Swing by team, the moments that moved the
    game most and why, and the player's plays, deaths, items and choices."""
    from riftwatch.web.views import win_chart

    norms = norms or {}
    by_pid = {p["participant_id"]: p for p in players}
    names = {pid: gd.champion(p["champion_id"]).name for pid, p in by_pid.items()}
    my_team = me["team_id"] if me else None
    my_pid = me["participant_id"] if me else None
    keys = part_keys(sw)
    moments = sw["moments"]
    events = [m for m in moments if m["part"] != "items"]
    order = sorted(sorted(events, key=lambda m: -m["swing"])[:8], key=lambda m: m["t"])
    numbered = {(m["t"], m["text"]): i + 1 for i, m in enumerate(order)}

    def how(m: dict) -> str | None:
        """The player's part in a moment: their kill, an assist, their death, or taking part."""
        if my_pid is None:
            return None
        if my_pid in m.get("lost", []):
            return "you died"
        if my_pid in m.get("dead", []):
            return "while you were dead"
        if m["part"] in ("kills", "fights") and my_pid in m["players"]:
            return None if m.get("by") == my_pid else "assist"
        if m["part"] == "items":
            return None
        if my_pid in m["players"]:
            return "you helped"
        return None

    def moment(m: dict, amount: float | None = None) -> dict:
        side = my_team or m["team"]
        return {"n": numbered.get((m["t"], m["text"])), "clock": m["clock"], "text": m["text"], "how": how(m),
                "part": m["part"], "swing": m["swing"], "team": m["team"], "before": m["before"],
                "after": m["after"], "good": (m["team"] == my_team) if my_team else None, "amount": amount,
                "spread": m.get("spread"),
                **explain(m, moments, side, names, norms, my_pid)}

    peak = max([abs(v["total"]) for v in sw["players"].values()] + [1])
    teams = []
    for team_id, label in ((100, "Blue"), (200, "Red")):
        rows = []
        for p in players:
            v = sw["players"].get(str(p["participant_id"]))
            if p["team_id"] != team_id or v is None:
                continue
            rows.append({"name": p["riot_name"] or "Unknown", "champion": names[p["participant_id"]],
                         "icon": gd.champion_icon(p["champion_id"]),
                         "position": POSITIONS.get(p["position"] or "", ""),
                         "total": v["total"], "bar": round(50 * abs(v["total"]) / peak),
                         "parts": parts(v, keys), "spark": spark(v.get("line") or [], 80, 20),
                         "me": me is not None and p["participant_id"] == my_pid})
        rows.sort(key=lambda r: -r["total"])
        if rows:
            teams.append({"id": team_id, "label": label, "win": sw["winner"] == team_id, "players": rows})
    mine = None
    if me is not None and str(my_pid) in sw["players"]:
        v = sw["players"][str(my_pid)]
        everyone = sorted((x["total"] for x in sw["players"].values()), reverse=True)
        mine = {"total": v["total"], "rank": everyone.index(v["total"]) + 1, "parts": parts(v, keys),
                "best": [moment(moments[b["moment"]], b["swing"]) for b in v.get("best", [])],
                "worst": [moment(moments[b["moment"]], b["swing"]) for b in v.get("worst", [])],
                "strongest": swing_calc.PART_NAMES[max(keys, key=lambda k: v.get(k, 0))],
                "weakest": swing_calc.PART_NAMES[min(keys, key=lambda k: v.get(k, 0))],
                "spark": spark(v.get("line") or []),
                "deaths": _deaths_summary(moments, my_pid),
                "farm": v.get("farm"),
                "items": item_view(conn, model, gd, sw, me, players) if sw.get("reads_items") else [],
                "choices": choice_view(conn, model, gd, me, players),
                "reliability": norms.get("_choices") or {},
                "opponent": _opponent(sw, me, players, names, keys)}
    turn = turning_point(sw)
    key = (turn["t"], turn["text"]) if turn else None
    marks = [{"t": m["t"], "after": m["after"], "n": i + 1, "turn": (m["t"], m["text"]) == key}
             for i, m in enumerate(order)]
    if turn is not None:
        turn["n"] = numbered.get(key)
        turn["how"] = how(moments[turn["index"]])
        turn["good"] = (sw["winner"] == my_team) if my_team else None
        if turn["n"] is None:                         # not among the biggest eight: mark it anyway
            marks.append({"t": turn["t"], "after": moments[turn["index"]]["after"], "n": "T", "turn": True})
    highlights = list(order)
    if turn and turn["n"] is None:
        highlights.append(moments[turn["index"]])
        highlights.sort(key=lambda m: m["t"])
    plays = [{"t": m["t"], "clock": m["clock"], "text": m["text"],
              "before": m["before"], "after": m["after"], "how": how(m),
              "turn": (m["t"], m["text"]) == key} for m in highlights]
    values = [v for _, v in sw["series"]]
    return {"end_s": sw["end_s"], "plays": plays, "chart": win_chart(sw["series"], sw["end_s"], marks),
            "data": json.dumps({"series": sw["series"], "end": sw["end_s"], "team": my_team}),
            "teams": teams, "moments": [moment(m) for m in order], "me": mine, "turning": turn,
            "start": sw.get("start", 50.0), "reads_items": bool(sw.get("reads_items")),
            "my_start": (sw.get("start", 50.0) if my_team != 200 else 100 - sw.get("start", 50.0)) if my_team else None,
            "peak_blue": max(values), "low_blue": min(values)}


def highlights(conn: psycopg.Connection, model, gd: GameData, n: int = 6, recent: int = 1500,
               fresh: bool = False) -> list[dict]:
    """The plays that moved a game's chance most in the most recent stored ranked solo games,
    one per game (for the home page), cached for ten minutes."""
    if model is None:
        return []
    from riftwatch.stats import champions as champ_stats

    ver = swing_calc.version(model)

    def build() -> list[dict]:
        rows = conn.execute("""
            WITH recent AS (SELECT match_id, max(game_start) AS game_start FROM participant_builds
                             WHERE queue_id = 420 AND NOT remake GROUP BY match_id ORDER BY 2 DESC LIMIT %s)
            SELECT s.match_id, r.game_start, (s.data->>'winner')::int, m
              FROM recent r JOIN match_swing s USING (match_id), jsonb_array_elements(s.data->'moments') m
             WHERE s.version = %s AND m->>'part' <> 'items' AND jsonb_typeof(m->'by') = 'number'
             ORDER BY (m->>'swing')::float DESC LIMIT 80""", (recent, ver)).fetchall()
        picked, seen = [], set()
        for match_id, start, winner, m in rows:
            if match_id in seen:
                continue
            seen.add(match_id)
            picked.append((match_id, start, winner, m))
            if len(picked) == n:
                break
        if not picked:
            return []
        who = {(mid, pid): (champ, name) for mid, pid, champ, name in conn.execute(
            "SELECT match_id, participant_id, champion_id, riot_name FROM participant_builds WHERE match_id = ANY(%s)",
            ([p[0] for p in picked],))}
        out = []
        for match_id, start, winner, m in picked:
            champ, name = who.get((match_id, m["by"]), (0, None))
            team = m.get("team") or 100
            before = m["before"] if team == 100 else 100 - m["before"]
            after = m["after"] if team == 100 else 100 - m["after"]
            out.append({"match_id": match_id, "clock": m["clock"], "text": m["text"], "swing": m["swing"],
                        "before": round(before), "after": round(after), "won": winner == team,
                        "champion": gd.champion(champ).name if champ else "", "icon": gd.champion_icon(champ) if champ else "",
                        "player": name or "Unknown", "when": start.strftime("%b %d") if start else ""})
        return out
    return champ_stats.cached(("swing_highlights", ver, n), build, fresh)


def turning_point(sw: dict) -> dict[str, Any] | None:
    """The moment that decided the game, from the winner's side of the win-chance curve:

    * a **comeback** or **lead change**: the last moment that took the winner from behind (under
      50%) to ahead, when they never fell behind again after it, with the lowest chance they
      came back from;
    * otherwise (they led all game, or the lead changed between events) the single moment that
      moved the chance most towards the winner.
    """
    moments = [(i, m) for i, m in enumerate(sw.get("moments") or []) if m.get("part") != "items"]
    winner, series = sw.get("winner"), sw.get("series") or []
    if winner not in (100, 200) or not moments or not series:
        return None

    def mine(v: float) -> float:                       # blue's chance as the winner's
        return v if winner == 100 else 100 - v
    curve = [(t, mine(v)) for t, v in series]
    low_t, low = min(curve, key=lambda x: x[1])
    behind = [t for t, v in curve if v < 50]
    last_behind = behind[-1] if behind else None
    label = "Blue" if winner == 100 else "Red"
    pick, kind = None, "swing"
    if last_behind is not None:
        crossings = [(i, m) for i, m in moments
                     if mine(m["before"]) < 50 <= mine(m["after"]) and m["t"] / 1000 >= last_behind - 1]
        if crossings:
            pick, kind = crossings[-1], ("comeback" if low < 35 else "lead")
    if pick is None:
        toward = [(i, m) for i, m in moments if mine(m["after"]) > mine(m["before"])]
        if not toward:
            return None
        pick = max(toward, key=lambda x: mine(x[1]["after"]) - mine(x[1]["before"]))
    i, m = pick
    return {"index": i, "t": m["t"], "clock": m["clock"], "text": m["text"], "kind": kind, "winner": label,
            "before": round(mine(m["before"])), "after": round(mine(m["after"])), "swing": m["swing"],
            "low": round(low), "low_clock": f"{int(low_t // 60)}:{int(low_t % 60):02d}",
            "led_all_game": not behind}


def _opponent(sw: dict, me: dict, players: list[dict], names: dict[int, str], keys: list[str]) -> dict | None:
    """The lane opponent's Swing beside the player's, part by part."""
    opp = next((p for p in players if me.get("position") and p["team_id"] != me["team_id"]
                and p["position"] == me["position"]), None)
    v = sw["players"].get(str(opp["participant_id"])) if opp else None
    if not v:
        return None
    mine = sw["players"][str(me["participant_id"])]
    return {"champion": names[opp["participant_id"]], "total": v["total"],
            "parts": [{"name": swing_calc.PART_NAMES[k], "mine": mine.get(k, 0.0), "theirs": v.get(k, 0.0),
                       "gap": round(mine.get(k, 0.0) - v.get(k, 0.0), 1)} for k in keys]}


def _deaths_summary(moments: list[dict], pid: int) -> dict | None:
    deaths = [m for m in moments if pid in m.get("lost", [])]
    if not deaths:
        return None
    lost = sum(m["swing"] for m in deaths)
    after = sum((m.get("death") or {}).get("while_dead_cost", 0) for m in deaths)
    return {"count": len(deaths), "swing": round(lost, 1), "while_dead": round(after, 1),
            "costly": sum(1 for m in deaths if (m.get("death") or {}).get("while_dead"))}


def spark(line: list[float], width: int = 220, height: int = 44) -> str | None:
    """A player's running Swing over the game, as a small inline chart."""
    if len(line) < 2:
        return None
    top = max(max(line), 1.0)
    low = min(min(line), -1.0)

    def y(v: float) -> float:
        return 3 + (height - 6) * (top - v) / (top - low)
    pts = " ".join(f"{(width - 2) * i / (len(line) - 1) + 1:.1f},{y(v):.1f}" for i, v in enumerate(line))
    return (f'<svg viewBox="0 0 {width} {height}" class="sw-spark" role="img" aria-label="Your Swing over the game">'
            f'<line x1="0" x2="{width}" y1="{y(0):.1f}" y2="{y(0):.1f}" class="zero"/>'
            f'<polyline points="{pts}" class="{"up" if line[-1] >= 0 else "down"}"/></svg>')


def item_view(conn, model, gd: GameData, sw: dict, me: dict, players: list[dict]) -> list[dict]:
    """Each finished item: what finishing it did to the chance, what the network says the
    champion's other common items would have done at that moment, and what players on the
    champion got from it at that slot beyond the game state (winprob.choices)."""
    my_pid = me["participant_id"]
    catalog = getattr(model, "catalog", None)
    enemy = [p["champion_id"] for p in players if p["team_id"] != me["team_id"]]
    ctx = choices.enemy_context(catalog, enemy)
    out = []
    for m in sw["moments"]:
        if m["part"] != "items" or m.get("by") != my_pid:
            continue
        item, slot = m["item"], m["slot"]
        alts = [{**a, "icon": gd.item_icon(a["item"])} for a in m.get("alternatives") or []]
        best_alt = max(alts, key=lambda a: a["swing"], default=None)
        row = {"clock": m["clock"], "slot": slot, "item": item, "icon": gd.item_icon(item),
               "name": (gd.item(item).name if gd.item(item) else m["text"].split(" finished ")[-1]),
               "gain": m.get("gain", 0.0), "alternatives": alts[:3],
               "network_best": best_alt if best_alt and best_alt["swing"] > m.get("gain", 0.0) + 0.1 else None,
               "why": [{"label": swing_calc.group_name(g), "value": round(v * (1 if me["team_id"] == 100 else -1), 2)}
                       for g, v in sorted((m.get("why") or {}).items(), key=lambda kv: -abs(kv[1]))
                       if abs(v) >= 0.02]}
        if slot <= 3 and model is not None:
            found_ctx = ctx
            mine = choices.one(conn, model, me["champion_id"], "item", slot, str(item), ctx)
            if mine is None or mine["games"] < choices.MIN_SHOWN:
                found_ctx, mine = "all", choices.one(conn, model, me["champion_id"], "item", slot, str(item))
            opts = choices.options(conn, model, me["champion_id"], "item", slot, found_ctx, limit=4)
            row["stats"] = {"context": choices.CONTEXTS[found_ctx], "mine": mine,
                            "options": [{**o, "name": gd.item(int(o["choice"])).name if gd.item(int(o["choice"])) else o["choice"],
                                         "icon": gd.item_icon(int(o["choice"])), "is_mine": o["choice"] == str(item)}
                                        for o in opts]}
        out.append(row)
    return out


def choice_view(conn, model, gd: GameData, me: dict, players: list[dict]) -> list[dict]:
    """The first ability maxed, the keystone and the summoner spells: what each did beyond the
    game state for players on this champion, beside the best common options."""
    if model is None:
        return []
    champ = me["champion_id"]
    picked = {"skill": choices.first_max(me.get("skill_order")),
              "keystone": str(me["keystone"]) if me.get("keystone") else None,
              "spells": "+".join(str(s) for s in sorted(me.get("spells") or [])) or None}

    def label(kind: str, choice: str) -> str:
        if kind == "skill":
            return f"{choice} first"
        if kind == "keystone":
            return gd.rune_name(int(choice))
        return " + ".join(gd.spell_name(int(s)) for s in choice.split("+"))

    out = []
    for kind in ("skill", "keystone", "spells"):
        if not picked[kind]:
            continue
        opts = choices.options(conn, model, champ, kind, limit=4)
        if not opts:
            continue
        mine = choices.one(conn, model, champ, kind, 0, picked[kind])
        out.append({"kind": choices.KIND_NAMES[kind], "choice": label(kind, picked[kind]), "mine": mine,
                    "options": [{**o, "label": label(kind, o["choice"]), "is_mine": o["choice"] == picked[kind]}
                                for o in opts]})
    return out


# -- the profile's Swing panel ----------------------------------------------------------------

def role_parts(conn, model, fresh: bool = False) -> dict[str, dict[str, float]]:
    """Average of each part of Swing by role over every stored game (cached ten minutes)."""
    from riftwatch.stats import champions as champ_stats

    def build():
        rows = conn.execute("""
            SELECT b.position, count(*), avg(ps.total), avg(ps.draft), avg(ps.kills), avg(ps.deaths),
                   avg(ps.objectives), avg(ps.structures), avg(ps.items), avg(ps.economy)
              FROM player_swing ps JOIN participant_builds b USING (match_id, participant_id)
             WHERE ps.version = %s AND NOT b.remake AND b.position <> '' GROUP BY 1""",
                            (swing_calc.version(model),)).fetchall()
        return {r[0]: {"games": r[1], "total": r[2], **dict(zip(swing_calc.PARTS, r[3:], strict=True))} for r in rows}
    return champ_stats.cached(("swing_roles_parts", swing_calc.version(model)), build, fresh)


def swing_profile(conn: psycopg.Connection, gd: GameData, puuid: str, model, norms: dict,
                  games: int = 20) -> dict | None:
    """Where a player gains and loses Swing over their recent games against players in the
    same role, and the costly habits that keep coming up in their deaths."""
    if model is None:
        return None
    mine = conn.execute("""SELECT b.match_id, b.participant_id, b.position, b.team_id, b.champion_id
                             FROM participant_builds b JOIN match_timelines t USING (match_id)
                            WHERE b.puuid = %s AND NOT b.remake AND b.queue_id IN (420, 440)
                            ORDER BY b.game_start DESC LIMIT %s""", (puuid, games)).fetchall()
    if len(mine) < 3:
        return None
    data = swing_calc.for_matches(conn, model, [r[0] for r in mine], lambda c: gd.champion(c).name)
    rows = [(r, data[r[0]]) for r in mine if r[0] in data]
    if len(rows) < 3:
        return None
    keys = part_keys(rows[0][1])
    role = Counter(r[2] for r, _ in rows if r[2]).most_common(1)
    role = role[0][0] if role else None
    typical = role_parts(conn, model).get(role or "", {})
    avg = {k: fmean(d["players"][str(r[1])].get(k, 0.0) for r, d in rows) for k in [*keys, "total"]}
    compare = [{"key": k, "name": swing_calc.PART_NAMES[k], "tip": PART_TIPS[k], "mine": round(avg[k], 1),
                "typical": round(typical[k], 1) if k in typical else None,
                "gap": round(avg[k] - typical[k], 1) if k in typical else None} for k in keys]
    patterns = _patterns(rows, (norms.get("habits") or {}).get(role or "", {}))
    worst = min((c for c in compare if c["gap"] is not None), key=lambda c: c["gap"], default=None)
    best = max((c for c in compare if c["gap"] is not None), key=lambda c: c["gap"], default=None)
    from riftwatch.winprob import trades

    plays = trades.player([(r[1], r[2], d) for r, d in rows], norms.get("_trades"), model)
    clutch = _clutch(rows, gd)
    trend = [{"total": d["players"][str(r[1])]["total"], "win": d["winner"] == r[3],
              "champion": gd.champion(r[4]).name, "match_id": r[0]} for r, d in reversed(rows)]
    top = max([abs(t["total"]) for t in trend] + [1])
    for t in trend:
        t["height"] = round(50 * abs(t["total"]) / top)
    return {"games": len(rows), "role": POSITIONS.get(role or "", ""), "avg": round(avg["total"], 1), "trend": trend,
            "typical": round(typical["total"], 1) if typical else None, "parts": compare,
            "peak": max([abs(c["mine"]) for c in compare] + [abs(c["typical"] or 0) for c in compare] + [1]),
            "worst": worst if worst and worst["gap"] < -0.5 else None,
            "best": best if best and best["gap"] > 0.5 else None, "patterns": patterns, "plays": plays,
            "clutch": clutch}


def _clutch(rows, gd: GameData) -> dict[str, Any] | None:
    """In how many of the player's games they were in the moment that decided it (the turning
    point): making the play for the side that won, or dying in it."""
    made, died, examples = [], [], []
    for (match_id, pid, _, team, champ), data in rows:
        tp = turning_point(data)
        if tp is None:
            continue
        m = data["moments"][tp["index"]]
        winner = data.get("winner")
        entry = {"match_id": match_id, "clock": tp["clock"], "text": tp["text"], "champion": gd.champion(champ).name,
                 "win": winner == team}
        if pid in (m.get("lost") or []):
            died.append({**entry, "kind": "died"})
        elif pid in (m.get("players") or []) and m.get("team") == winner == team:
            made.append({**entry, "kind": "made"})
    if not made and not died:
        return None
    return {"games": len(rows), "made": len(made), "died": len(died),
            "examples": (made[:2] + died[:1]) if made else died[:2]}


def _patterns(rows, typical: dict) -> list[dict]:
    """Costly habits in the player's deaths (winprob.habits): how often each comes up, what
    those deaths cost their team per game, and the same for players in their role. Ordered by
    how much more they cost this player than is typical."""
    from riftwatch.winprob import habits

    found = {key: {"deaths": 0, "games": set(), "cost": 0.0, "examples": []} for key, *_ in habits.HABITS}
    total = 0
    for (match_id, pid, _, _, _), data in rows:
        for m, cost, keys in habits.deaths(data, pid):
            total += 1
            for key in keys:
                f = found[key]
                f["deaths"] += 1
                f["games"].add(match_id)
                f["cost"] += cost
                f["examples"].append((cost, match_id, m["clock"], m["text"]))
    out, used = [], set()
    for key, title, detail, _ in habits.HABITS:
        f = found[key]
        if f["deaths"] < 2:
            continue
        per_game = f["cost"] / len(rows)
        norm = typical.get(key) or {}
        examples = sorted(f["examples"], reverse=True)
        ex = next((e for e in examples if (e[1], e[2]) not in used), examples[0])
        used.add((ex[1], ex[2]))
        out.append({"key": key, "title": title, "detail": detail, "deaths": f["deaths"], "of": total,
                    "games": len(f["games"]), "cost": round(f["cost"], 1), "per_game": round(per_game, 1),
                    "share": round(100 * f["deaths"] / max(1, total)),
                    "typical": round(norm["per_game"], 1) if "per_game" in norm else None,
                    "typical_share": round(100 * norm["share"]) if "share" in norm else None,
                    "excess": round(per_game - norm["per_game"], 1) if "per_game" in norm else None,
                    "example": {"match_id": ex[1], "clock": ex[2], "text": ex[3], "cost": round(ex[0], 1)}})
    out.sort(key=lambda p: -(p["excess"] if p["excess"] is not None else p["per_game"]))
    return out[:4]


# -- a champion's choices ------------------------------------------------------------------

def champion_choices(conn, model, gd: GameData, champion_id: int) -> list[dict] | None:
    """For a champion page: the items at each slot, the first ability maxed, keystones and
    summoner spells that did best beyond the game state."""
    if model is None:
        return None
    out = []
    for slot in (1, 2, 3):
        opts = choices.options(conn, model, champion_id, "item", slot, limit=5)
        if opts:
            out.append({"title": f"{('1st', '2nd', '3rd')[slot - 1]} item", "kind": "item",
                        "options": [{**o, "label": gd.item(int(o["choice"])).name if gd.item(int(o["choice"])) else o["choice"],
                                     "icon": gd.item_icon(int(o["choice"]))} for o in opts]})
    labels = {"skill": lambda c: f"{c} first", "keystone": lambda c: gd.rune_name(int(c)),
              "spells": lambda c: " + ".join(gd.spell_name(int(s)) for s in c.split("+"))}
    icons = {"keystone": lambda c: gd.rune_icon(int(c)), "skill": lambda c: None,
             "spells": lambda c: gd.spell_icon(int(c.split("+")[0]))}
    for kind in ("skill", "keystone", "spells"):
        opts = choices.options(conn, model, champion_id, kind, limit=4)
        if opts:
            out.append({"title": choices.KIND_NAMES[kind], "kind": kind,
                        "options": [{**o, "label": labels[kind](o["choice"]), "icon": icons[kind](o["choice"])}
                                    for o in opts]})
    return out or None


def team_of_pid(pid: int) -> int:
    return team_of(pid)


# -- what the logistic layer learned, for the Swing page -----------------------------------

def context_view(weights: dict[str, float] | None) -> list[dict] | None:
    """The context layer's weights grouped and in plain words, each also as roughly how many
    percentage points it moves an even game (log-odds x 25 near 50%)."""
    if not weights:
        return None
    from riftwatch.winprob.state import CLASSES, ITEM_FLAG_NAMES, ITEM_FLAGS

    def row(key: str, label: str, floor: bool = False) -> dict | None:
        if key not in weights:
            return None
        v = weights[key]
        if floor and v == 0:        # from wp5 these can't go negative (model.RISING)
            label += " (held at zero, so a take never counts against the taker)"
        return {"label": label, "value": round(v, 3), "pts": round(25 * v, 1)}
    items = [row("items_diff", "One more finished item than the enemy (beyond its gold)")]
    items += [row(f"{f}_diff", f"...if it gives {ITEM_FLAG_NAMES[f]}, compared with an average item")
              for f in ITEM_FLAGS if f != "items"]
    matchups = [row("armor vs physical", "Armor item, per share of enemy damage that's physical"),
                row("magic resist vs magic", "Magic resist item, per share of enemy damage that's magic"),
                row("armor pen vs armor", "Armor penetration item, per enemy armor item"),
                row("magic pen vs magic resist", "Magic penetration item, per enemy magic resist item"),
                row("anti-heal vs lifesteal", "Anti-heal item, per enemy lifesteal item")]
    names = {"Marksman": "marksmen"}
    early = [row(f"{c.lower()}s_diff", f"One more {c.lower()} than the enemy, at the start") for c in CLASSES]
    late = [row(f"{c.lower()}s_diff x minute", f"...for every 30 minutes the game goes on ({names.get(c, c.lower() + 's')})")
            for c in CLASSES]
    momentum = [row("gold_moved (late)", "Gold lead gained in the last 2 minutes, per 1,000"),
                row("xp_moved (late)", "XP lead gained in the last 2 minutes, per 1,000"),
                row("kills_moved (late)", "Kill lead gained in the last 3 minutes, per kill", floor=True),
                row("towers_moved (late)", "Towers gained in the last 3 minutes, per tower", floor=True)]
    groups = [("Items", items), ("Items against the enemy team", matchups),
              ("Team classes", early), ("How classes scale", late),
              ("Momentum, from minute 20 (fully from 30)", momentum)]
    return [{"title": t, "rows": [r for r in rows if r]} for t, rows in groups if any(rows)]


# -- the Swing rating, the ladder, champions and sessions -----------------------------------

def _role_means(validation: dict | None) -> dict[str, float]:
    return (validation or {}).get("role_means") or {}


def player_rating(conn, model, puuid: str, validation: dict | None) -> dict | None:
    """A player's Swing rating (winprob.validate): their average against their role's,
    pulled towards zero, with a margin; and their main role."""
    from riftwatch.winprob import validate

    if model is None or not validation or "rating" not in validation:
        return None
    means = _role_means(validation)
    rows = conn.execute("""SELECT b.position, count(*), sum(ps.total)
                             FROM player_swing ps JOIN participant_builds b USING (match_id, participant_id)
                            WHERE b.puuid = %s AND ps.version = %s AND NOT b.remake AND b.position <> ''
                            GROUP BY 1""", (puuid, swing_calc.version(model))).fetchall()
    n = sum(r[1] for r in rows)
    if n < 3:
        return None
    adjusted = sum(total - count * means.get(pos, 0.0) for pos, count, total in rows) / n
    main = max(rows, key=lambda r: r[1])[0]
    return {**validate.rating(adjusted, n, validation["rating"]), "role": POSITIONS.get(main, "")}


def ladder(conn, model, gd: GameData, validation: dict | None, min_games: int = 10, per_role: int = 15) -> dict | None:
    """Players RiftWatch has seen with the highest Swing rating in their main role."""
    from riftwatch.web.site import PLATFORM_REGION as platform_region
    from riftwatch.web.views import path_id
    from riftwatch.winprob import validate

    if model is None or not validation or "rating" not in validation:
        return None
    means = _role_means(validation)
    acc: dict[str, dict] = {}
    for puuid, pos, count, total, champ, name, tag, match_id in conn.execute("""
            SELECT b.puuid, b.position, count(*), sum(ps.total),
                   mode() WITHIN GROUP (ORDER BY b.champion_id), max(b.riot_name), max(b.riot_tag), max(b.match_id)
              FROM player_swing ps JOIN participant_builds b USING (match_id, participant_id)
             WHERE ps.version = %s AND NOT b.remake AND b.position <> ''
             GROUP BY 1, 2""", (swing_calc.version(model),)):
        a = acc.setdefault(puuid, {"n": 0, "adj": 0.0, "roles": Counter(), "name": name, "tag": tag,
                                   "match": match_id, "champs": Counter()})
        a["n"] += count
        a["adj"] += total - count * means.get(pos, 0.0)
        a["roles"][pos] += count
        a["champs"][champ] += count
    boards: dict[str, list[dict]] = {}
    for a in acc.values():
        if a["n"] < min_games or not a["name"]:
            continue
        role = a["roles"].most_common(1)[0][0]
        r = validate.rating(a["adj"] / a["n"], a["n"], validation["rating"])
        region = platform_region.get((a["match"] or "").split("_")[0].lower(), "na")
        champ = a["champs"].most_common(1)[0][0]
        boards.setdefault(role, []).append({
            **r, "name": a["name"] + "#" + (a["tag"] or ""), "url": f"/players/{region}/{path_id(a['name'], a['tag'] or '')}",
            "region": region.upper(), "champion": gd.champion(champ).name, "icon": gd.champion_icon(champ)})
    return {POSITIONS[role]: sorted(boards[role], key=lambda r: -r["value"])[:per_role]
            for role in POSITIONS if role in boards}


def champion_table(conn, model, puuid: str) -> dict[int, dict]:
    """The player's average Swing on each champion, beside the average for everyone on that
    champion in that role."""
    if model is None:
        return {}
    ver = swing_calc.version(model)
    mine = conn.execute("""SELECT b.champion_id, b.position, count(*), avg(ps.total)
                             FROM player_swing ps JOIN participant_builds b USING (match_id, participant_id)
                            WHERE b.puuid = %s AND ps.version = %s AND NOT b.remake GROUP BY 1, 2""",
                        (puuid, ver)).fetchall()
    if not mine:
        return {}
    typical = {(c, pos): (avg, n) for c, pos, avg, n in conn.execute("""
        SELECT b.champion_id, b.position, avg(ps.total), count(*)
          FROM player_swing ps JOIN participant_builds b USING (match_id, participant_id)
         WHERE ps.version = %s AND NOT b.remake AND b.champion_id = ANY(%s) GROUP BY 1, 2""",
        (ver, list({r[0] for r in mine})))}
    out: dict[int, dict] = {}
    for champ, pos, n, avg in mine:
        t = out.setdefault(champ, {"games": 0, "sum": 0.0, "typical_sum": 0.0, "typical_n": 0})
        t["games"] += n
        t["sum"] += avg * n
        ta, tn = typical.get((champ, pos), (None, 0))
        if ta is not None and tn >= 20:
            t["typical_sum"] += ta * n
            t["typical_n"] += n
    return {c: {"games": t["games"], "avg": round(t["sum"] / t["games"], 1),
                "typical": round(t["typical_sum"] / t["typical_n"], 1) if t["typical_n"] else None}
            for c, t in out.items()}


def session_recap(conn, gd: GameData, puuid: str, model, gap_minutes: int = 60) -> dict | None:
    """The player's latest session (games with less than an hour between them): record,
    total Swing, the best play and costliest moment of it, and what their deaths cost."""
    from datetime import timedelta

    from riftwatch.web.views import ago
    from riftwatch.winprob import habits

    if model is None:
        return None
    recent = conn.execute("""SELECT match_id, participant_id, game_start, duration_s, win, champion_id
                               FROM participant_builds WHERE puuid = %s AND NOT remake AND queue_id IN (420, 440)
                              ORDER BY game_start DESC LIMIT 15""", (puuid,)).fetchall()
    if not recent:
        return None
    session = [recent[0]]
    for row in recent[1:]:
        prev_end = row[2] + timedelta(seconds=row[3])
        if (session[-1][2] - prev_end).total_seconds() > gap_minutes * 60:
            break
        session.append(row)
    data = swing_calc.for_matches(conn, model, [r[0] for r in session], lambda c: gd.champion(c).name)
    games, best, worst, deaths, cost, death_share = [], None, None, 0, 0.0, 0.0
    for match_id, pid, _, _, win, champ in reversed(session):
        d = data.get(match_id)
        v = d["players"].get(str(pid)) if d else None
        games.append({"match_id": match_id, "win": win, "champion": gd.champion(champ).name,
                      "icon": gd.champion_icon(champ), "swing": v["total"] if v else None})
        if not d or not v:
            continue
        death_share += v.get("deaths", 0.0)
        for kind, items in (("best", v.get("best", [])), ("worst", v.get("worst", []))):
            for b in items:
                m = d["moments"][b["moment"]]
                candidate = {"swing": b["swing"], "clock": m["clock"], "text": m["text"], "match_id": match_id,
                             "champion": gd.champion(champ).name}
                if kind == "best" and (best is None or b["swing"] > best["swing"]):
                    best = candidate
                if kind == "worst" and (worst is None or b["swing"] < worst["swing"]):
                    worst = candidate
        for _, c, _ in habits.deaths(d, pid):
            deaths += 1
            cost += c
    swung = [g["swing"] for g in games if g["swing"] is not None]
    wins = sum(1 for g in games if g["win"])
    return {"games": games, "wins": wins, "losses": len(games) - wins, "when": ago(session[0][2]),
            "total": round(sum(swung), 1) if swung else None, "avg": round(sum(swung) / len(swung), 1) if swung else None,
            "best": best, "worst": worst, "deaths": deaths, "death_cost": round(cost, 1),
            "death_cost_per_game": round(cost / max(1, len(swung)), 1),
            "death_share": round(death_share / max(1, len(swung)), 1)}


def feature_game(conn: psycopg.Connection, gd: GameData, play: dict | None,
                 width: int = 600, height: int = 210) -> dict | None:
    """The home page's showcase: the game behind the biggest recent play, as a broadcast-style
    win-chance graph (blue's chance over the game, shaded blue above 50% and red below) with its
    three largest Swing moments numbered on the line and credited to the player who made them."""
    from riftwatch.stats import champions as champ_stats

    return champ_stats.cached(("swing_feature", play["match_id"] if play else None),
                              lambda: _feature_game(conn, gd, play, width, height))


def _feature_game(conn: psycopg.Connection, gd: GameData, play: dict | None, width: int, height: int) -> dict | None:
    if not play:                 # no highlights for the current model: the latest games worked out will do
        row = conn.execute("""
            WITH recent AS (SELECT match_id FROM match_swing ORDER BY created_at DESC LIMIT 1500)
            SELECT r.match_id, (SELECT max(game_start) FROM participant_builds p WHERE p.match_id = r.match_id)
              FROM recent r JOIN match_swing s USING (match_id), jsonb_array_elements(s.data->'moments') m
             WHERE m->>'part' <> 'items' AND jsonb_typeof(m->'by') = 'number'
               AND EXISTS (SELECT 1 FROM participant_builds p WHERE p.match_id = r.match_id AND p.queue_id = 420)
             ORDER BY (m->>'swing')::float DESC LIMIT 1""").fetchone()
        if not row:
            return None
        play = {"match_id": row[0], "when": row[1].strftime("%b %d") if row[1] else ""}
    row = conn.execute("SELECT data FROM match_swing WHERE match_id = %s", (play["match_id"],)).fetchone()
    sw = row[0] if row else None
    series = (sw or {}).get("series") or []
    if len(series) < 2:
        return None
    end = max(float(sw.get("end_s") or 0), float(series[-1][0]), 60.0)
    ranked = sorted((m for m in sw.get("moments") or [] if m.get("part") != "items" and isinstance(m.get("by"), int)),
                    key=lambda m: -abs(m.get("swing") or 0))
    moments: list[dict] = []
    for m in ranked:                 # the biggest moments, at least two minutes apart so the marks don't stack
        if all(abs(m["t"] - o["t"]) >= 120_000 for o in moments):
            moments.append(m)
        if len(moments) == 3:
            break
    moments.sort(key=lambda m: m["t"])
    who = {pid: (champ, name) for pid, champ, name in conn.execute(
        "SELECT participant_id, champion_id, riot_name FROM participant_builds WHERE match_id = %s", (play["match_id"],))}

    def geom(w: int, h: int) -> dict:
        pad, top, bottom = 4, 10, h - 24

        def x(t: float) -> float:
            return round(pad + (w - 2 * pad) * t / end, 1)

        def y(blue: float) -> float:
            return round(top + (bottom - top) * (100 - blue) / 100, 1)
        line = " ".join(f"{'M' if i == 0 else 'L'}{x(t)},{y(v)}" for i, (t, v) in enumerate(series))
        mid = y(50)
        return {"width": w, "height": h, "top": top, "bottom": bottom, "mid": mid, "line": line,
                "area": f"{line} L{x(series[-1][0])},{mid} L{x(series[0][0])},{mid} Z",
                "ticks": [{"x": x(s), "label": f"{s // 60}:00"} for s in range(0, int(end) + 1, 600)],
                "dots": [{"n": n, "cx": x(m["t"] / 1000), "cy": y(m["after"])} for n, m in enumerate(moments, 1)]}

    marks = []
    for n, m in enumerate(moments, 1):
        champ, name = who.get(m["by"], (0, None))
        marks.append({"n": n, "clock": m["clock"], "text": m["text"],
                      "before": m.get("before"), "after": m["after"], "swing": round(abs(m["swing"]), 1),
                      "side": "b" if (m.get("team") or 100) == 100 else "r", "player": name or "Unknown",
                      "champion": gd.champion(champ).name if champ else "", "icon": gd.champion_icon(champ) if champ else ""})
    winner = sw.get("winner")
    return {"match_id": play["match_id"], "when": play.get("when", ""), "minutes": round(end / 60), "marks": marks,
            "winner": "Blue" if winner == 100 else "Red" if winner == 200 else None,
            "wide": geom(width, height), "narrow": geom(340, 230)}
