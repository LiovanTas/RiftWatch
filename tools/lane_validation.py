"""Offline, match-grouped 5-fold evaluation. Snapshots have no chronological order."""
import argparse
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean
from zlib import crc32


def paired(rows):
    by_match = defaultdict(list)
    for row in rows:
        if row["minute"] == 15 and row["match_id"]:
            by_match[row["match_id"]].append(row)
    for mid, pair in by_match.items():
        if len(pair) != 2 or {r["team_id"] for r in pair} != {100, 200}:
            continue
        if any(not r["champion_id"] or r["f_total_gold"] is None
               or not isfinite(r["f_total_gold"]) or r["f_total_gold"] <= 0 for r in pair):
            continue
        a, b = sorted(pair, key=lambda r: r["team_id"])
        yield (crc32(mid.encode()) % 5, a["champion_id"], b["champion_id"],
               a["f_total_gold"] - b["f_total_gold"])


def evaluate(games, minimum=150):
    errors = []
    for fold in range(5):
        totals = defaultdict(float)
        counts = defaultdict(int)
        for group, a, b, gap in games:
            if group != fold:
                totals[a] += gap
                totals[b] -= gap
                counts[a] += 1
                counts[b] += 1
        for group, a, b, gap in games:
            if group != fold or min(counts[a], counts[b]) < minimum:
                continue
            predicted = totals[a] / (counts[a]+50) - totals[b] / (counts[b]+50)
            errors.append((abs(gap), abs(gap-predicted)))
    return len(errors), tuple(round(mean(col), 1) for col in zip(*errors))


def main():
    import pyarrow.parquet as pq
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for role in ("TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"):
        table = pq.read_table(args.directory / (role+".parquet"),
                              columns=["match_id","team_id","minute","champion_id","f_total_gold"],
                              filters=[("minute", "=", 15)])
        games = list(paired(table.to_pylist()))
        n, mae = evaluate(games)
        print(role, n, "of", len(games), "covered. MAE (even, adjusted)", mae or "unavailable")


if __name__ == "__main__":
    main()
