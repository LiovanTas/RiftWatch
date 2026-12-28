"""Exercise real templates and site scripts with isolated local responses."""
from urllib.parse import urlparse

import pytest
from jinja2 import Environment, FileSystemLoader, select_autoescape

from tests.test_preview_cards import WEB, cards


def recovery():
    env = Environment(loader=FileSystemLoader(WEB/"templates"),autoescape=select_autoescape(["html"]))
    env.filters["ordinal"] = env.filters["patchname"] = str
    return env.get_template("error.html").render(regions=["na","euw"], region="na",
        nav="error", title="Player not found", message="Check the spelling and tag, then try again.")


def serve(route):
    u = urlparse(route.request.url)
    if u.hostname != "fixture.test":
        return route.abort()
    if u.path == "/":
        return route.fulfill(body=recovery(),content_type="text/html")
    if u.path.startswith("/static/"):
        return route.fulfill(path=str(WEB/u.path.lstrip("/")))
    if u.path == "/api/autocomplete":
        if "q=Fail" in u.query:
            return route.fulfill(status=503)
        return route.fulfill(json=dict(players=[dict(name="Fay",tag="999",region="euw",icon="/static/icon-32.png"),
                                                dict(name="Faye",tag="123",region="na",icon="/static/icon-32.png")],
                                       champions=[dict(name="Fiora",slug="fiora",icon="/static/icon-32.png")]))
    return route.fulfill(body="")


@pytest.mark.parametrize("width,theme",[(320,"light"),(390,"dark"),(861,"dark"),(1440,"light")])
def test_navigation(width,theme):
    pw = pytest.importorskip("playwright.sync_api")
    with pw.sync_playwright() as driver:
        browser = driver.chromium.launch()
        page = browser.new_page(viewport=dict(width=width,height=780),reduced_motion="reduce")
        page.set_default_timeout(4000)
        errors = []
        page.on("pageerror",lambda e: errors.append(str(e)))
        page.route("**/*",serve)
        page.goto("http://fixture.test/")
        page.evaluate("theme=>document.documentElement.dataset.theme=theme", theme)
        page.evaluate("""localStorage.setItem('rw-recent', JSON.stringify([
          {name:'Faye',tag:'123',region:'na',icon:'/static/icon-32.png'},
          {name:'Failover',tag:'456',region:'euw',icon:'/static/icon-32.png'}]))""")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.keyboard.press("Tab")
        assert page.evaluate("document.activeElement.className") == "skip-content"
        if width < 860:
            page.click(".nav-trigger")
            assert page.is_visible("#sections a[href='/draft']")
            page.keyboard.press("Tab")
            page.keyboard.press("Escape")
            assert page.evaluate("document.activeElement.className") == "nav-trigger"
            assert not page.is_visible("#sections")
        trigger = ".tabbar [data-palette]" if width <= 860 else ".cmd-btn"
        page.click(trigger)
        assert page.evaluate("document.activeElement.id") == "q-top"
        assert page.locator(".palette .box").evaluate("el=>getComputedStyle(el).animationName") == "none"
        page.select_option("#region-top","euw")
        assert "Failover" in page.inner_text("#q-top-results")
        page.fill("#q-top","Fa")
        page.locator("#q-top-results .champ").wait_for()
        assert "Fay #999" in page.inner_text("#q-top-results")
        assert "Faye" not in page.inner_text("#q-top-results")
        page.fill("#q-top","Fail")
        page.get_by_text("Offline results from this device").wait_for()
        page.select_option("#region-top","na")
        page.fill("#q-top","Fa")
        page.locator("#q-top-results .champ").wait_for()
        assert page.locator("#q-top-results [role=option]").count() == 2
        assert page.evaluate("""() => {
          const r = document.querySelector('#q-top-results').getBoundingClientRect();
          return r.top >= document.querySelector('#q-top').getBoundingClientRect().bottom &&
                 r.right <= innerWidth && r.bottom <= innerHeight;
        }""")
        page.focus("#q-top")
        page.keyboard.press("ArrowDown")
        assert page.get_attribute("#q-top","aria-activedescendant") == "q-top-results-0"
        page.keyboard.press("Escape")
        assert not page.is_visible("#palette")
        assert page.locator(trigger).evaluate("el => el === document.activeElement")
        page.evaluate("html=>document.querySelector('.recovery').innerHTML=html",cards())
        page.route("**/detail/*", lambda r:r.fulfill(body="<p>Match recovered</p>"))
        page.route("**/detail/*", lambda r:r.fulfill(status=503), times=1)
        page.locator(".m-expand").first.click()
        page.click("[data-game-retry]")
        page.get_by_text("Match recovered").wait_for()
        assert not errors
        browser.close()
