"""Champion guidance regression tests. No production database or network access."""
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from jinja2 import Environment, FileSystemLoader, select_autoescape

from riftwatch.stats import champions as cs


def example(i):
    return dict(win=i % 2 == 0, purchases=[1, 101, 101, 202], skill_order="QWEQ",
                perks=[1, 2, 3, 4, 5, 6, 99], opponent_champion_id=8 if i < 20 else 9)


def test_guide_order_and_threshold():
    data = [example(i) for i in range(40)]
    for i, row in enumerate(data):
        row["win"] = i >= 20
    result = cs._guide(data, lambda item: item > 100)
    assert result["builds"][0]["key"] == (101, 202)
    assert result["skills"][0]["key"] == "QWE"
    assert result["runes"][0]["key"] == (1, 2, 3, 4, 5, 6)
    assert result["situations"][0]["choices"][0]["key"] == 101
    assert result["counters"][0]["key"] == 8
    assert result["favorable"][0]["key"] == 9
    assert result["counters"][0]["estimate"] == pytest.approx(100/3)
    assert not any(cs._guide(data[:19], bool).values())
    for r in data:
        r.update(purchases=None, items=[101, 202], perks=[1], skill_order="Q")
    guide = cs._guide(data, bool)
    assert not any(guide[k] for k in ("skills", "runes", "situations", "builds"))


def test_experience_groups():
    records = [(20, 14, 7)] * 10 + [(25, 5, 2)] * 10 + [(19, 19, 19), (50, 25, 25)]
    report = cs._experience(records)
    assert report["gap"] == pytest.approx(10)
    assert report["specialists"]["players"] == 10
    assert cs._experience(records[1:])["gap"] is None
    assert cs._experience([(20, 1, 1)] * 40)["occasional"]["rate"] is None


class Sample:
    """Run the scoped SELECTs against a small relational fixture."""
    def __init__(self):
        self.db = sqlite3.connect(":memory:")
        self.db.executescript("""
        CREATE TABLE matches(match_id, platform, patch, queue_id);
        CREATE TABLE match_samples(match_id, tier_bucket);
        CREATE TABLE participant_builds(match_id, champion_id, opponent_champion_id, position,
            win, team_id, remake, participant_id, puuid, patch, duration_s, purchases, items,
            game_start, keystone);
        CREATE TABLE participant_minute_features(match_id, participant_id, minute, gold_diff, cs_diff);
        """)
        self.db.execute("CREATE TABLE match_bans(match_id, champion_id)")
        for i in range(25):
            platform = "na1" if i == 20 else "kr"
            patch = "16.2" if i == 21 else "16.3"
            self.db.execute("INSERT INTO matches VALUES (?,?,?,?)", (i, platform, patch, 440 if i == 22 else 420))
            self.db.execute("INSERT INTO match_samples VALUES (?,?)", (i, "GOLD" if i == 23 else "DIAMOND"))
            for cid, pos in [(1, "BOTTOM"), (2, "UTILITY")]:
                self.db.execute("INSERT INTO participant_builds VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                (i, cid, 8, pos, i < 12, 100, i == 24, cid, "p"+str(cid),
                                 patch, 1400, None, None, i, 8005))
            self.db.execute("INSERT INTO participant_minute_features VALUES (?,?,?,?,?)",
                            (i, 1, 15, 50, None if i == 1 else 3))

        for field in ("kills", "deaths", "assists", "cs", "damage", "gold", "spells", "primary_style",
                      "sub_style", "perks", "skill_order", "purchase_s"):
            self.db.execute(f"ALTER TABLE participant_builds ADD COLUMN {field}")
        self.db.execute("UPDATE participant_builds SET kills=3, deaths=2, assists=4, cs=100, damage=500, gold=9000")

    def execute(self, sql, params):
        sql = sql.replace("::int", "").replace("::float8", "")
        sql = sql.replace("= ANY(%s)", "IN (SELECT value FROM json_each(%s))")
        return self.db.execute(sql.replace("%s", "?"),
                               [json.dumps(p) if isinstance(p, list) else p for p in params])

    def cursor(self, **kwargs):
        return self

    def __enter__(self):
        self.db.row_factory = lambda cur, row: {d[0]: x for d, x in zip(cur.description, row)}
        return self

    def __exit__(self, *args):
        self.db.row_factory = None


def test_same_scope_across_panels():
    conn = Sample()
    filters = dict(server="kr", patch="16.3", rank="diamond_plus")
    scope, args = cs._scope(**filters)
    assert len(conn.execute(scope, args).fetchall()) == 20
    duo = cs.partners(conn, 1, "BOTTOM", **filters)["rows"][0]
    assert (duo["games"], duo["win_rate"]) == (20, 60)
    assert 50 < duo["adjusted"] < 60
    lane = cs.matchup_table(conn, 1, "BOTTOM", **filters)[0]
    assert (lane["games"], lane["lane_games"], lane["cs_games"]) == (20, 20, 19)
    curves = cs.win_rate_curves(conn, 1, "BOTTOM", **filters)
    assert curves["length"][0]["games"] == 20
    assert cs.matchup_detail(conn, 1, 8, "BOTTOM", bool, **filters)["all"]["games"] == 20
    assert cs._build_paths(conn, 1, "BOTTOM", bool, 4, 3, **filters) == []
    cs.clear_cache()
    try:
        assert cs.tier_list(conn, **filters)["games"] == 20
        assert cs.tier_list(conn, **{**filters, "server": "na1"})["games"] == 1
        champion = cs.champion(conn, 1, "BOTTOM", **filters)
        assert champion["games"] == 20 and champion["experience"]["specialists"]["players"] == 1
        assert cs.champion(conn, 1, "MIDDLE", **filters)["games"] == 0
    finally:
        cs.clear_cache()
    assert cs._player_samples(conn, [dict(puuid="p1", win=True)]*20, scope, args, "BOTTOM")["specialists"]["players"] == 1
    assert len(conn.execute(*cs._scope("16.3", "diamond_plus", "na1")).fetchall()) == 1
    conn.db.close()


WEB = Path(__file__).resolve().parents[1] / "src/riftwatch/web"


def render_guide():
    env = Environment(loader=FileSystemLoader(WEB / "templates"), autoescape=select_autoescape(["html"]))
    env.filters["ordinal"] = env.filters["patchname"] = str
    for template in ("champion.html", "champions.html", "matchup.html"):
        env.get_template(template)
    data = [example(i) for i in range(40)]
    obj = lambda i: SimpleNamespace(name=f"Example {i}", slug=f"example{i}")
    icon = lambda i: "/icon.png"
    gd = SimpleNamespace(champion=obj, item=obj, rune_name=lambda i: f"Rune {i}",
                         item_icon=icon, rune_icon=icon, champion_icon=icon)
    return env.get_template("_champion_guide.html").render(
        gd=gd, champ=obj(1), role_name="Bottom", servers={"kr": "KR"}, server="kr",
        rank="diamond_plus", patch="16.3", matchup_rows=[dict(champion_id=8, lane_games=30,
        cs_games=28, gold15=45, cs15=2.1)], s=dict(games=40, position="BOTTOM",
        guide=cs._guide(data, lambda i: i > 100), experience=cs._experience([])))


def test_guide_template():
    html = render_guide()
    assert "Too few players" in html and "Rune 6" in html and "Rune 99" not in html
    assert "server=kr" in html and "rank=diamond_plus" in html and "patch=16.3" in html


@pytest.mark.parametrize("width", [360, 1440])
def test_guide_layout(width):
    pw = pytest.importorskip("playwright.sync_api")
    with pw.sync_playwright() as driver:
        if not Path(driver.chromium.executable_path).exists():
            pytest.skip("Chromium missing")
        browser = driver.chromium.launch()
        page = browser.new_page(viewport=dict(width=width, height=860))
        page.set_default_timeout(4000)
        page.set_content("<!doctype html>" + render_guide())
        page.add_style_tag(path=str(WEB / "static/site.css"))
        page.focus(".cg-intro summary")
        page.keyboard.press("Enter")
        assert page.locator(".cg-intro details[open]").count() == 1
        for theme in ["dark", "light"]:
            page.evaluate("t => document.documentElement.dataset.theme = t", theme)
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        browser.close()
