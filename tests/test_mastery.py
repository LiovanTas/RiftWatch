from datetime import datetime, timezone
from types import SimpleNamespace

from riftwatch.stats.mastery import record, breakdown


def save(path, mid, points=50000, observed=1100, queue=420, champion=8):
    record("na1", {"gameQueueConfigId": queue, "gameId": mid},
           [SimpleNamespace(champion_id=8, puuid="private-player")],
           [(None, None, {"championId": champion, "championPoints": points})],
           path=path, observed=observed)


def game(mid):
    return dict(match_id=f"NA1_{mid}", game_start=datetime.fromtimestamp(1000, timezone.utc),
                duration_s=900, win=mid <= 12)


def test_match_time_only(tmp_path):
    path = tmp_path / "scores.sqlite3"
    for mid, timestamp in enumerate([999, 1000, 1839, 1840, 1901], 1):
        save(path, mid, observed=timestamp)
    save(path, 6, champion=7)
    save(path, 7, queue=440)
    save(path, 8, points=None)
    rows = [game(n) for n in range(1, 9)] + [game(2)]
    assert breakdown(8, rows, path=path) == [dict(label="50k to under 200k", games=2, rate=None)]
    assert not breakdown(9, rows, path=path)
    assert b"private-player" not in path.read_bytes()


def test_scoped_rates_and_repeated_scouts(tmp_path):
    path = tmp_path / "scores.sqlite3"
    rows = [game(i) for i in range(1, 21)]
    assert breakdown(8, rows, path=path) == []
    for i in range(1, 21):
        save(path, i, points=0)
        save(path, i, points=200000)
    assert breakdown(8, rows, path=path) == [dict(label="Under 10k", games=20, rate=60)]
    assert breakdown(8, rows[:19], path=path)[0]["rate"] is None


def test_mastery_display_hides_small_samples():
    from jinja2 import Environment, FileSystemLoader
    from pathlib import Path
    templates = Path(__file__).resolve().parents[1] / "src/riftwatch/web/templates"
    tpl = Environment(loader=FileSystemLoader(templates), autoescape=True).get_template("_mastery.html")
    assert "No matching games" in tpl.render(s={"mastery": []})
    html = tpl.render(s={"mastery": [dict(label="Under 10k", games=5, rate=None),
                                     dict(label="200k+", games=21, rate=50.0)]})
    assert "Pending" in html and "50.0%" in html
