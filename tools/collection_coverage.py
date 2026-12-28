"""Summarize recent collector yield by seed region and tier, excluding partial rounds."""
import argparse
from collections import Counter, deque
from pathlib import Path
import re

ROW = re.compile(r"(\w+) ([A-Z]+) [IV]+: players (\d+)/(\d+), \+(\d+) new games")
END = re.compile(r"([\d,]+)/[\d,]+ ranked timelines \(\+([\d,]+)\)")


def coverage(lines, window=10):
    rounds = deque(maxlen=window)
    batch = Counter()
    total = skipped = 0
    for line in lines:
        if "ranked timelines stored. Target" in line:
            batch.clear()
        if row := ROW.search(line):
            region, tier, _, _, games = row.groups()
            batch[region, tier] += int(games)
        if end := END.search(line):
            total, added = [int(s.replace(",", "")) for s in end.groups()]
            if batch and sum(batch.values()) == added:
                rounds.append(batch)
            else:
                skipped += 1
            batch = Counter()
    counts = Counter()
    for group in rounds:
        counts.update(group)
    return total, len(rounds), skipped, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--window", type=int, default=10)
    args = parser.parse_args()
    if args.window <= 0:
        parser.error("window must be positive")
    with args.log.open(encoding="utf-8-sig", errors="replace") as stream:
        total, n, skipped, counts = coverage(stream, args.window)
    print(f"Last completed total {total:,}. Using {n} reconciled batches. Excluded {skipped} unmatched batches.")
    if not n:
        raise SystemExit("No reconciled batches available")
    print("New games by seed group. A seed tier is not a match rank.")
    for axis in (0, 1):
        groups = Counter()
        for key, value in counts.items():
            groups[key[axis]] += value
        print(" | ".join(f"{k} {v} ({v/max(1,sum(groups.values())):.1%})"
                         for k, v in groups.most_common()))


if __name__ == "__main__":
    main()
