"""Public metrics for the installed decision models. No player or match identifiers."""
import json
import math
from pathlib import Path

ROLES = {"TOP": "Top", "JUNGLE": "Jungle", "MIDDLE": "Mid", "BOTTOM": "Bot", "UTILITY": "Support"}


def installed(directory):
    rows = []
    for role, label in ROLES.items():
        path = Path(directory) / f"{role}.metrics.json"
        if not (Path(directory) / f"{role}.joblib").is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            stats = data["decision"]
            numbers = [float(stats[k]) for k in ("accuracy","top2_accuracy","baseline_by_minute_accuracy")]
            if not all(math.isfinite(n) and 0 <= n <= 1 for n in numbers):
                continue
            rows.append(dict(role=label, games=int(data["test_games"]), last=int(data["last_minute"]),
                             accuracy=round(numbers[0]*100,1), top2=round(numbers[1]*100,1),
                             baseline=round(numbers[2]*100,1)))
        except (ValueError, TypeError, KeyError, OSError, OverflowError):
            continue
    return rows
