"""Summarize workspace diagnostics without accessing player data or credentials."""
import json
from collections import Counter
from pathlib import Path


def describe(result):
    lines = [f"Training patches {', '.join(result['train'])}. Test patch {result['test']}."]
    for row in result["roles"]:
        role, n, total = row["role"], row["covered"], row["total"]
        label = f"{role} {n:,}/{total:,}"
        if not n or row["se"] is None:
            lines.append(f"{label} insufficient data")
            continue
        change = row["even"] - row["adjusted"]
        radius = 1.96 * row["se"]
        lines.append(f"{label} MAE {row['even']:.1f} to {row['adjusted']:.1f} gold. "
                     f"Reduction {change:+.1f} [{change-radius:+.1f}, {change+radius:+.1f}]")
    tiers = [r for r in result.get("tiers", []) if r["tier"]!="UNKNOWN" and r["covered"]]
    if tiers:
        better = sum(r["even"]>r["adjusted"] for r in tiers)
        lines.append(f"Lower MAE in {better}/{len(tiers)} role and seed-tier groups.")
        for t in sorted({r["tier"] for r in tiers}):
            group = [r for r in tiers if r["tier"]==t]
            n = sum(r["covered"] for r in group)
            gain = sum((r["even"]-r["adjusted"])*r["covered"] for r in group)/n
            lines.append(f"{t} {n:,} eligible role observations, mean reduction {gain:+.1f} gold")
    if "timelines" in result:
        lines.append(f"Seed-tier benchmark at {result['timelines']:,} timelines. Positive gain means less error.")
        for r in result["roles"]:
            n = r.get("paired", 0)
            if n < 100 or r.get("rank_se") is None:
                lines.append(f"{r['role']} {n} paired games, insufficient data")
                continue
            gain = r["pooled"] - r["ranked"]
            margin = 1.96*r["rank_se"]
            lines.append(f"{r['role']} {n:,} paired games, pooled {r['pooled']:.1f}, "
                         f"tier {r['ranked']:.1f}, gain {gain:+.1f} [{gain-margin:+.1f}, {gain+margin:+.1f}]")
    lines.append("Approximate 95% intervals assume independent games and fixed training data.")
    return lines


def main():
    root = Path(__file__).resolve().parents[1] / "out"
    data = json.loads((root / "workspace-coverage.json").read_text(encoding="utf8"))
    if "error" in data:
        raise SystemExit(data["error"])
    print(data["utc"], f"{data['total']:,} ranked timelines")
    for field in ("patch", "region", "seed_tier"):
        counts = Counter()
        for row in data["groups"]:
            counts[row[field]] += row["games"]
        print(field, " | ".join(f"{x} {n:,}" for x,n in counts.most_common(10)))
    holdout = root / "lane-holdout.json"
    if "validation_error" in data:
        raise SystemExit(data["validation_error"])
    rating = root / "rating-holdout.json"
    if "rating_error" in data:
        print("Rating evaluation failed",data["rating_error"])
    elif rating.exists():
        report = json.loads(rating.read_text(encoding="utf8"))
        print("Next recorded same-role win AUC on",report["test"])
        for role, values in report["roles"].items():
            print(role, values)
    draft = root / "draft-holdout.json"
    if "draft_error" in data:
        print("Draft evaluation failed", data["draft_error"])
    elif draft.exists():
        result=json.loads(draft.read_text(encoding="utf8"))
        print("Draft Brier score on",result["test"],"(lower is better)")
        for role, values in result["roles"].items():
            print(role, values)
    if holdout.exists():
        print(*describe(json.loads(holdout.read_text(encoding="utf8"))), sep="\n")


if __name__ == "__main__":
    main()
