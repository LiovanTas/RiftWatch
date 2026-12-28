"""Real draft scoring, projected composition and keyboard interactions on local fixtures."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlparse

import pytest
from jinja2 import Environment, FileSystemLoader, select_autoescape

from riftwatch.web import draft, draft_lab as lab
from tests.test_draft import evidence


WEB = Path(__file__).resolve().parents[1] / "src/riftwatch/web"


def champ(cid):
    return SimpleNamespace(id=cid, key=str(cid), name=f"Pick {cid}", slug=f"pick{cid}",
                           tags=["Tank" if cid == 4 else "Mage"])


GD = SimpleNamespace(champion=champ, champion_icon=lambda cid: "/static/icon-32.png")


def samples():
    stats = {i: dict(physical=10 if i == 1 else 80, magic=80 if i == 1 else 10, true=10,
                     cc=2, soak=400, short=60, short_wins=24, long=60, long_wins=36)
             for i in range(1, 9)}
    spells = lab.tools([dict(name="Leap", description="Dashes forward to stun enemies."),
                        dict(name="Shield", description="Knocks nearby enemies back.")])
    return dict(stats=stats, spells={"4": spells})


def payload():
    player = dict(champs={1: dict(role_games=20, games=25, role_wins=13),
                          2: dict(role_games=6, games=8, role_wins=6),
                          5: dict(role_games=25, games=30, role_wins=20)})
    ev = evidence(player=player, lane_opponent=8, lane={1: (55, 44), 2: (29, 29), 5: (100, 100)},
                  pairs={(1, 4, True): (50, 35), (2, 4, True): (29, 27)})
    ev.role_table[7] = (300, 160)
    d = draft.Draft("MIDDLE", bans=[5], allies=[(4, "TOP")], enemies=[(8, "MIDDLE")])
    with patch.object(draft, "gather", return_value=ev), patch.object(lab, "_cache", samples()):
        result = draft.suggest(None, GD, d, {})
    return dict(result, me="Sample#EU")


def test_pool_practice_and_lane_gates():
    data = payload()
    a = data["analysis"]
    assert [p["id"] for p in a["pool"]] == [1, 2]
    assert [p["label"] for p in a["pool"]] == ["Main", "Practice"]
    assert [p["name"] for p in a["practices"]] == ["Pick 7"]
    assert [c["name"] for c in a["counters"]] == ["Pick 1"]
    options = {o["id"]: o for o in a["options"]}
    assert set(options).isdisjoint({4, 5, 8})
    assert options[1]["partners"][0]["shift"] == 5
    assert not options[2]["partners"]
    assert all(part["key"] != "lane" for pick in data["picks"] for part in pick["parts"])


def test_both_sides_and_missing_evidence():
    cache = samples()
    t = lab.team([1, 4, 4], GD, cache)
    assert t["damage"] == [45, 45, 10]
    assert t["cc"] == 4 and t["soak"] == 400 and t["front"] == ["Pick 4"]
    assert t["short"] == 44 and t["long"] == 56
    assert t["engage"] == ["Pick 4 Q - Leap"] and t["peel"] == ["Pick 4 W - Shield"]
    assert t["control"] and t["known"] == 1
    cache["stats"][1]["long"] = 29
    assert "timed" not in lab.team([1], GD, cache)
    assert "damage" not in lab.team([1], GD, {})
    assert lab.team([], GD, {})["covered"] == 0


@pytest.mark.parametrize("width", [360, 1440])
@pytest.mark.parametrize("complete", [False, True])
def test_preview_interactions(width, complete):
    pw = pytest.importorskip("playwright.sync_api")
    env = Environment(loader=FileSystemLoader(WEB/"templates"), autoescape=select_autoescape(["html"]))
    env.filters["ordinal"] = env.filters["patchname"] = str
    html = env.get_template("draft.html").render(regions=["na"], region="na", nav="draft",
                   role="MIDDLE", me="Sample#EU", champs_json="[]", positions=[("MIDDLE", "Mid")])
    calls = []

    def serve(route):
        u = urlparse(route.request.url)
        if u.hostname != "fixture.test":
            return route.abort()
        if u.path == "/draft":
            return route.fulfill(body=html, content_type="text/html")
        if u.path == "/api/draft/suggest":
            calls.append(u.query)
            response = payload()
            if complete:
                response["analysis"]["complete"] = True
                for option in response["analysis"]["options"]:
                    if option["id"] == 1:
                        option["chance"] = 53.7
            return route.fulfill(json=response)
        asset = WEB/u.path.lstrip("/")
        return route.fulfill(path=str(asset)) if asset.is_file() else route.abort()

    with pw.sync_playwright() as driver:
        if not Path(driver.chromium.executable_path).exists():
            pytest.skip("Chromium missing")
        browser = driver.chromium.launch()
        page = browser.new_page(viewport=dict(width=width, height=900))
        page.set_default_timeout(6000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("**/*", serve)
        page.goto("http://fixture.test/draft")
        page.select_option(".dl-select", "1")
        assert "How to win with Pick 1" in page.inner_text(".dl-preview")
        if complete:
            assert "53.7%" in page.inner_text(".dl-edge")
            assert page.locator(".dl-edge meter").get_attribute("value") == "53.7"
        else:
            assert "four allies" in page.inner_text(".dl-edge")
        assert "Balances damage types" in page.inner_text(".dl-pool")
        assert "45% magic" in page.inner_text(".dl-preview")
        assert "Pick 7" in page.inner_text(".dl-notes")
        assert "35W 15L" in page.inner_text(".dl-preview")
        page.locator(".dl-sides summary").first.focus()
        page.keyboard.press("Enter")
        assert "Shield" in page.inner_text(".dl-preview")
        page.click('[data-try="2"]')
        assert page.input_value(".dl-select") == "2"
        if complete:
            assert "unavailable" in page.inner_text(".dl-edge")
            assert not page.locator(".dl-edge meter").count()
        assert page.locator(".dl-select").evaluate("el => el === document.activeElement")
        assert "10% magic" in page.inner_text(".dl-preview")
        assert "35W 15L" not in page.inner_text(".dl-preview")
        assert len(calls) == 1
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert not errors
        browser.close()
