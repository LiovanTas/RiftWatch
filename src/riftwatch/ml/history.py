"""History visible at the decision minute, partitioned by match and player."""
import pandas as pd


def enrich(rows, *, experimental=False):
    keys = ["match_id", "participant_id"]
    if rows.duplicated([*keys, "minute"]).any():
        raise ValueError("Duplicate player-minute")
    frame = rows.sort_values([*keys, "minute"])
    grouped = frame.groupby(keys, sort=False)
    history = {}
    for lag in (1, 3):
        valid = frame.minute.sub(grouped.minute.shift(lag)).eq(lag)
        for col in ("u", "v", "cs", "total_gold", "team_kill_diff", "level_diff_opp",
                    "cs_diff_opp", "current_gold", "deaths"):
            feature = "f_" + col
            if feature in frame:
                history[f"f_history_{col}_{lag}"] = grouped[feature].diff(lag).where(valid)
    if experimental:
        # Use only recorded snapshots at or before this decision. Displacement does
        # not reveal the path, and net spend also includes sales and refunds.
        if {"f_total_gold", "f_current_gold"} <= set(frame):
            history["f_history_net_spend"] = history["f_history_total_gold_1"] - history["f_history_current_gold_1"]
            history["f_history_unspent_share"] = frame.f_current_gold / frame.f_total_gold.where(frame.f_total_gold > 0)
        if {"f_u","f_v"} <= set(frame):
            for lag in (1,3):
                u, v = history[f"f_history_u_{lag}"], history[f"f_history_v_{lag}"]
                history[f"f_history_displacement_{lag}"] = (u*u+v*v)**.5
        if {"f_dragon_up_in", "f_in_river", "f_current_gold"} <= set(frame):
            preparing = frame.f_dragon_up_in.between(0, 1.5)
            history["f_history_dragon_gold"] = frame.f_current_gold.where(preparing, 0)
            history["f_history_dragon_river"] = frame.f_in_river.where(preparing, 0)
    # The previous action is observable. Never read this minute's decision or outcomes.
    for col in frame:
        if col.startswith("f_prev1_"):
            history["f_history_rate_" + col[8:]] = grouped[col].ewm(
                alpha=0.45, adjust=True).mean().droplevel(keys)
    return pd.concat([rows, pd.DataFrame(history).reindex(rows.index)], axis=1)
