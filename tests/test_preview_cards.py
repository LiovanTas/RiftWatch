from types import SimpleNamespace
from unittest.mock import patch

import pytest
from jinja2 import Environment, FileSystemLoader, select_autoescape

from riftwatch.web import draft, draft_lab
from tests.test_draft_lab import WEB, payload


def test_full_lineup():
    analysis = payload()["analysis"]
    assert all(len(o["plan"]) == 2 and "chance" not in o for o in analysis["options"])
    assert any("Balances damage types" in p["fit"] for p in analysis["pool"])
    d = draft.Draft("MIDDLE", allies=[(n,None) for n in range(10,14)],
                    enemies=[(n,None) for n in range(20,25)])
    draft_lab.evaluate_preview(analysis, d, None)
    assert analysis["complete"] and not any("chance" in o for o in analysis["options"])
    model = SimpleNamespace(catalog=SimpleNamespace(champions=dict.fromkeys(range(1,30))))
    with patch("riftwatch.web.pregame.draft_chances",
               return_value=[.6,.48]*len(analysis["options"])) as predict:
        draft_lab.evaluate_preview(analysis, d, model)
    pairs = predict.call_args.args[1]
    assert pairs[0] == pairs[1][::-1]
    assert all(o["chance"] == 56 for o in analysis["options"])


def cards():
    env = Environment(loader=FileSystemLoader(WEB/"templates"),autoescape=select_autoescape(["html"]))
    env.filters["ordinal"] = env.filters["patchname"] = str
    item = dict(id=1,name="Test item",text="Armor <safe>",icon="/item.png")
    m = dict(position="MIDDLE", champion="Ahri", champion_slug="ahri", champion_icon="/icon.png",
             score=8.2, score_pct=82, rank_in_game=2, spells=[None,None], honours=[], notes=[],
             kills=12, deaths=2, assists=10, kda=11, kp=68, damage=28800, vision=24, control_wards=2,
             cs=201, cs_min=7.1, level=16, queue="Ranked Solo", when="1 hour ago", duration="28:17",
             items=[item]*5+[None], trinket=item, swing=2.6, blue=[], red=[], match_id="TEST_1")
    rows = [dict(m,result="Victory",result_key="win"),dict(m,result="Defeat",result_key="loss")]
    return env.get_template("_match_rows.html").render(groups=[dict(day="Today",rows=rows,wins=1,losses=1)],
                                                       detail_base="/detail")


@pytest.mark.parametrize("width,theme", [(360,"light"),(1440,"dark")])
def test_cards(width,theme):
    pw = pytest.importorskip("playwright.sync_api")
    with pw.sync_playwright() as driver:
        browser = driver.chromium.launch()
        page = browser.new_page(viewport=dict(width=width,height=800),has_touch=True)
        page.set_default_timeout(4000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        html = f'<!doctype html><html data-theme="{theme}"><body>{cards()}</body></html>'
        page.route("**/*",lambda r: r.fulfill(body=html,content_type="text/html")
                   if r.request.resource_type=="document" else r.fulfill(body=""))
        page.goto("http://fixture.test/")
        page.add_style_tag(path=str(WEB/"static/site.css"))
        page.add_script_tag(path=str(WEB/"static/site.js"))
        assert page.locator(".portrait .missing-icon").first.inner_text() == "Ah"
        page.locator(".m-stats span").first.focus()
        assert "Creep score" in page.inner_text("#tip")
        page.keyboard.press("Escape")
        assert not page.is_visible("#tip")
        page.locator(".m-items .slot").first.tap()
        assert "<safe>" in page.inner_text("#tip")
        assert page.evaluate("document.querySelector('#tip').getBoundingClientRect().right <= innerWidth")
        assert page.evaluate("Array.from(document.querySelectorAll('.match .row')).every(r=>r.scrollWidth<=r.clientWidth)")
        page.locator(".m-expand").first.click()
        assert page.locator(".m-expand").first.get_attribute("aria-expanded") == "true"
        assert not errors
        browser.close()
