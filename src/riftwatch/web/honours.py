"""Per-match honours from stored scoreboard rows. No extra API or database calls."""
from collections import Counter


def honours(players, scores):
    """Return (badge, contribution tags) by participant id for a complete match."""
    result = {p["participant_id"]: (None, []) for p in players}
    if (len(result) != 10 or len(players) != 10 or any(p.get("remake") for p in players)
            or Counter(p["team_id"] for p in players) != {100: 5, 200: 5}):
        return result
    for side in (100, 200):
        team = [p for p in players if p["team_id"] == side]
        ranked = sorted(team, key=lambda p: (-scores[p["participant_id"]], p["participant_id"]))
        damage = sum(p["damage"] for p in team)
        gold = sum(p.get("gold") or 0 for p in team)
        taken = sum(p.get("damage_taken") or 0 for p in team)
        leaders = {k: max(p[k] for p in team) for k in ("damage", "assists", "vision_score", "cs", "kills")}
        for rank, p in enumerate(ranked, 1):
            badge = ("MVP" if p["win"] else "ACE") if rank == 1 else None
            minutes = max(1, p["duration_s"] / 60)
            actions = p["kills"] + p["assists"]
            tags = []

            def add(label, why):
                tags.append({"label": label, "why": why})

            if p["deaths"] == 0 and actions >= 8:
                add("Untouchable", f"{actions} takedowns without dying")
            if p["vision_score"] == leaders["vision_score"] and p["vision_score"] >= max(15, 1.5 * minutes):
                add("Vision leader", f"Team-high vision score of {p['vision_score']} ({p['vision_score']/minutes:.1f} per minute)")
            if damage and p["damage"] == leaders["damage"] and p["damage"] >= damage * 0.30:
                add("Damage carry", f"{p['damage']:,} champion damage, {p['damage']/damage:.0%} of the team total")
            if p["assists"] == leaders["assists"] and p["assists"] >= 10:
                add("Playmaker", f"Team-high {p['assists']} assists")
            if p["kills"] == leaders["kills"] and p["kills"] >= 10:
                add("Finisher", f"Team-high {p['kills']} kills")
            if p["team_kills"] >= 10 and actions >= 0.75 * p["team_kills"]:
                add("Always there", f"Participated in {actions} of {p['team_kills']} team kills")
            if p["cs"] == leaders["cs"] and p["cs"] >= 8 * minutes and minutes >= 10:
                add("Farm leader", f"Team-high {p['cs']} CS ({p['cs']/minutes:.1f} per minute)")
            # Reward contributions that are easy to miss on a KDA leaderboard.
            spent = p.get("gold") or 0
            absorbed = p.get("damage_taken") or 0
            if (taken and absorbed >= .33 * taken and absorbed >= 15000 and
                    p["deaths"] <= 3 and actions >= 6 and minutes >= 15):
                add("Raid boss", f"Took {absorbed:,} damage ({absorbed/taken:.0%} of the team total) "
                    f"and died {p['deaths']} times")
            if damage and p["damage"] >= 20000 and p["damage"] >= .32*damage and p["deaths"] >= 7:
                add("Glass cannon", f"Dealt {p['damage']/damage:.0%} of team champion damage with {p['deaths']} deaths")
            if gold and spent and spent <= .16*gold and p["team_kills"] >= 12 and actions >= .7*p["team_kills"] and p["deaths"] <= 3:
                add("Team backbone", f"Joined {actions} of {p['team_kills']} kills on {spent/gold:.0%} of team gold with {p['deaths']} deaths")
            if damage and spent and gold and p["damage"] >= 10000 and p["damage"]/damage - spent/gold >= .08:
                add("Gold efficient", f"Dealt {p['damage']/damage:.0%} of team champion damage "
                    f"with {spent/gold:.0%} of team gold")
            if (p.get("wards_killed") or 0) >= 8 and minutes >= 15:
                add("Vision denial", f"Cleared {p['wards_killed']} enemy wards in {minutes:.0f} minutes")
            if not p["win"] and actions >= 10 and p["team_kills"] and actions >= .8*p["team_kills"] and p["deaths"] <= 3:
                add("Last stand", f"Helped secure {actions} of {p['team_kills']} kills in a loss "
                    f"with {p['deaths']} deaths")
            if not tags and not badge:
                add(f"Team #{rank}", f"Performance score {scores[p['participant_id']]:.1f}/10, ranked {rank} of 5 on this team")
            result[p["participant_id"]] = badge, tags[:2]
    return result


def timeline_tags(player, tags, lane, team_lead, swing):
    """Use the same thresholds on history cards and full scoreboards."""
    if player.get("remake") or player.get("duration_s",0) < 900:
        return tags
    early, mid = (lane.get(m,{}).get("gold") for m in (10,15))
    extra = []
    def add(label, why):
        extra.append(dict(label=label, why=why))
    if swing:
        play = swing.get("total",0) - swing.get("draft",0)
        if player["win"] and team_lead is not None and team_lead <= -3000 and play >= 10:
            add("Comeback king", f"Won from {abs(team_lead):,} team gold behind at 15 minutes. "
                f"Your estimated Swing excluding draft was +{play:.1f} points over the game.")
        if swing.get("objectives",0) >= 6:
            add("Objective king", f"Estimated +{swing['objectives']:.1f} win chance points from objectives")
        best = (swing.get("best") or [{}])[0].get("swing",0)
        if best >= 12:
            add("Clutch", f"Your biggest play added an estimated {best:.1f} points of win chance")
    if early is not None and mid is not None and early >= 700 and mid >= 1500:
        add("Lane kingdom", f"Ahead of your role opponent by {early:,} gold at 10 minutes and {mid:,} at 15")
    elif early is not None and early >= 1000:
        add("Early aggressor", f"Led your role opponent by {early:,} gold at 10 minutes")
    return (extra + [t for t in tags if not t["label"].startswith("Team #")])[:2] if extra else tags
