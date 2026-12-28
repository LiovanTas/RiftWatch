"""Exercise both champion layouts without Riot, Postgres or external requests."""
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlencode, urlparse

import pytest
from jinja2 import Environment, FileSystemLoader, select_autoescape

pw = pytest.importorskip("playwright.sync_api")
WEB = Path(__file__).resolve().parents[1] / "src/riftwatch/web"


def serve(route):
    url = urlparse(route.request.url)
    if url.hostname != "fixture.test":
        return route.abort()
    if url.path.startswith("/static/"):
        asset = WEB / "static" / Path(url.path).name
        return route.fulfill(path=str(asset)) if asset.is_file() else route.abort()
    q = {k: v[0] for k, v in parse_qs(url.query).items()}

    def qs(**kw):
        return urlencode({k: v for k, v in {**q, **kw}.items() if v is not None})

    env = Environment(loader=FileSystemLoader(WEB / "templates"), autoescape=select_autoescape(["html"]))
    env.filters["ordinal"] = env.filters["patchname"] = str
    rows = [
        dict(name=name, slug=name.lower().replace("'", ""), position=role,
             role=role.title(), icon="/static/icon-32.png", games=n, wins=n // 2,
             win_rate=50., pick_rate=2., ban_rate=4., tier="S", score=1.,
             kda=2.3, counters=[], patch_mark=None)
        for name, role, n in [("Kai'Sa", "BOTTOM", 100), ("Jinx", "BOTTOM", 700),
                              ("Ezreal", "BOTTOM", 1050), ("Ekko", "JUNGLE", 300)]
    ]
    page = env.get_template("champions.html").render(
        gd=SimpleNamespace(loaded=False, position_icon=lambda _: "/static/icon-32.png"),
        regions=["na"], region="na", positions=[("BOTTOM", "Bot")],
        ranks=[("all", "All"), ("gold", "Gold")], rank=q.get("rank", "all"),
        servers={"": "All regions", "kr": "KR"}, server=q.get("server", ""),
        nav="champions", games=10000, view=q.get("view", "board"),
        patches=[("16.24", 10000)], patch="16.24", selection=q.get("patch"),
        tiers=[("S", "Strong")], adjusted=False, rows=rows, qs=qs)
    route.fulfill(body=page, content_type="text/html; charset=utf-8")


@pytest.mark.parametrize("width", [360, 1440])
def test_champion_comparison(width):
    with pw.sync_playwright() as driver:
        if not Path(driver.chromium.executable_path).is_file():
            pytest.skip("Chromium missing")
        browser = driver.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": width, "height": 850})
        page.set_default_timeout(5000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("**/*", serve)
        page.goto("http://fixture.test/champions?rank=gold&server=kr&private=hidden")
        assert not errors
        page.fill("#tier-search", "kaisa")
        assert page.locator(".tile:visible").count() == 1
        page.click("#tier-toggle")
        assert page.input_value("#tier-first") == "kaisa.BOTTOM"
        assert page.locator("#tier-second option").count() == 2
        page.select_option("#tier-second", "jinx.BOTTOM")
        assert "40.4\u201359.6%" in page.inner_text("#tier-result")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.click("#tier-copy")
        shared = page.input_value("#tier-link")
        assert "private" not in shared and "patch=16.24" in shared and "rank=gold" in shared
        assert "server=kr" in shared
        page.goto(shared)
        page.get_by_text("Table", exact=True).first.click()
        page.wait_for_selector("#tier-body")
        assert page.input_value("#tier-second") == "jinx.BOTTOM"
        assert "server=kr" in page.locator("#tier-result a").first.get_attribute("href")
        assert "role=bottom" in page.locator("#tier-result a").first.get_attribute("href")
        page.select_option("#tier-min", "500")
        assert page.locator("#tier-body tr:visible").count() == 2
        assert "unavailable" in page.inner_text("#tier-message")
        page.select_option("#tier-min", "1000")
        assert page.is_hidden("#tier-copy")
        page.select_option("#tier-min", "2500")
        assert page.is_visible("[data-no-champions]")
        page.click("#tier-clear")
        assert page.locator("#tier-body tr:visible").count() == 4
        assert not errors
        browser.close()
