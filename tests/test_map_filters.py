from pathlib import Path
from types import SimpleNamespace

import pytest
from jinja2 import Template

from riftwatch.web import mapview

WEB = Path(__file__).resolve().parents[1] / "src/riftwatch/web"


class History:
    def execute(self, sql, args):
        if "participant_builds" in sql:
            return SimpleNamespace(fetchall=lambda: [("a", 1, 100), ("b", 6, 200)])

        def event(game, victim, killer, minute, x, y):
            return game, dict(position=dict(x=x, y=y), timestamp=minute * 60000,
                              victimId=victim, killerId=killer)

        return [
            event("a", 1, 6, 14, 1000, 1000),
            event("a", 1, 6, 15, 1000, 1000),
            event("a", 6, 1, 25, 7500, 7500),
            event("b", 6, 1, 25, mapview.X1 + mapview.X0 - 1000,
                  mapview.Y1 + mapview.Y0 - 1000),
            event("a", 2, 6, 20, 1200, 1200),
            ("a", dict(victimId=1, timestamp=0, position={"x": 10})),
            ("a", dict(victimId=1, position={"x": 10, "y": 10})),
        ]


def sample():
    return mapview.death_map(History(), SimpleNamespace(version="test"), "player")


def test_relative_zones_and_counts():
    data = sample()
    assert (data["games"], data["deaths"], data["kills"]) == (2, 3, 1)
    a, b, kill, mirrored = data["points"]
    assert a["game"] == b["game"] != mirrored["game"]
    assert all(a[key] == mirrored[key] for key in ("x", "y", "zone"))
    assert kill["zone"] != a["zone"]
    assert data["zones"][0]["share"] == 100


@pytest.mark.parametrize("width", [360, 1440])
def test_map_controls(width):
    pw = pytest.importorskip("playwright.sync_api")
    template = (WEB / "templates/profile.html").read_text(encoding="utf8")
    start = template.index('<div class="panel deathmap"')
    fragment = template[start:template.index("{% if rows %}", start)]
    html = Template(fragment).render(region="na", profile_base="/profile/sample")

    def serve(route):
        if "/api/players/" in route.request.url:
            return route.fulfill(json=sample())
        if route.request.url == "http://fixture.test/":
            return route.fulfill(body="<!doctype html>" + html, content_type="text/html")
        return route.abort()

    with pw.sync_playwright() as driver:
        if not Path(driver.chromium.executable_path).exists():
            pytest.skip("Install Chromium for UI checks")
        browser = driver.chromium.launch()
        page = browser.new_page(viewport=dict(width=width, height=800))
        page.set_default_timeout(5000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("**/*", serve)
        page.goto("http://fixture.test/")
        page.add_style_tag(path=str(WEB / "static/site.css"))
        page.add_script_tag(path=str(WEB / "static/site.js"))
        page.wait_for_selector(".dm-grid i")
        assert "3 deaths across 2 of 2 games" in page.inner_text(".dm-tools")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        for phase in ("early", "mid", "late"):
            page.click(f'[data-dm=phase] [data-v={phase}]')
            assert page.locator(".dm-stage i").count() == 1
        page.click('[data-dm=filter] [data-v=all]')
        assert page.locator(".dz b").all_text_contents() == ["50%", "50%"]
        page.select_option(".dm-tools select", sample()["points"][0]["zone"])
        assert page.locator(".dm-stage i").count() == 1
        page.click(".dm-tools button")
        page.click('[data-v=kill]')
        assert page.locator(".dm-heat i.kill").count() == 1
        assert page.inner_text(".dz b") == "100%"
        page.click('[data-v=mid]')
        assert "No recorded events" in page.inner_text(".dm-side")
        assert page.is_disabled(".dm-tools select")
        assert not errors
        browser.close()
