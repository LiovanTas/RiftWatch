from pathlib import Path
from urllib.parse import urlencode

import pytest
from jinja2 import Environment, FileSystemLoader, select_autoescape

from riftwatch.stats.champions import _item_windows, _patch_history, _power_spikes

WEB = Path(__file__).resolve().parents[1] / "src/riftwatch/web"


def game(i):
    return dict(match_id=f"KR_{i}", participant_id=1+i%10, purchases=[1, 2, 2, 3, 4],
                purchase_s=[30, 630, 750, 1230, 1830], duration_s=1900)


class Features:
    def __init__(self, missing=False):
        self.missing = missing

    def execute(self, sql, args):
        assert "damage_to_champions" in sql
        for mid, pid in zip(*args, strict=True):
            assert pid == game(int(mid.split("_")[1]))["participant_id"]
            for m, value in [(7, 200), (10, 500), (11, 5000), (14, 5600),
                             (17, 6000), (20, 6600), (21, 6700), (24, 7000)]:
                if self.missing and mid == "KR_0" and m == 14:
                    continue
                yield mid, pid, m, value


def power(n=20, missing=False):
    return _power_spikes(Features(missing), [game(i) for i in range(n)], lambda x: x >= 2)


def test_paired_windows_skip_purchase_minute_and_short_games():
    a, b, c = power()["items"]
    assert a["timing"] == "10:30"
    assert (a["before"], a["after"], a["paired"]) == (100, 200, 20)
    assert (b["before"], b["after"]) == (200, 100)
    assert c["timing"] == "30:30" and c["after"] is None and c["paired"] == 0
    assert power(19)["items"] == []
    short = power(missing=True)["items"][0]
    assert short["paired"] == 19 and short["before"] is None and short["after"] is None


def test_unreliable_purchase_order():
    r = game(0)
    for bad in (None, [100], [0, 1, 2, 3, 4], [1, 10, 9, 11, 12], [1, 2, 3, 4, 4000]):
        assert _item_windows(dict(r, purchase_s=bad), bool) == []
    assert _item_windows(dict(r, purchases=None), bool) == []


def test_history_numeric_sort_and_small_sample_uncertainty():
    history = _patch_history([("16.10", 20, 20), ("16.9", 10, 0), ("16.11", 9, 9)])
    assert [e["label"] for e in history] == ["26.9", "26.10"]
    assert history[0]["change"] is None and history[1]["change"] == 100
    assert history[0]["high"] > 0 and history[1]["low"] < 100
    assert len(_patch_history([(f"16.{i}", 50, 25) for i in range(1, 12)])) == 8


@pytest.mark.parametrize("width", [360, 1440])
def test_timing_and_history_links(width):
    pw = pytest.importorskip("playwright.sync_api")
    env = Environment(loader=FileSystemLoader(WEB / "templates"), autoescape=select_autoescape(["html"]))
    history = _patch_history([("16.9", 1000, 502), ("16.10", 1234, 610)])
    template = env.from_string('{% include "_power_chart.html" %}{% include "_patch_history.html" %}')
    html = template.render(s=dict(games=20, position="BOTTOM", power=power()),
                           curves=dict(patch=history), patch="16.10",
                           qs=lambda **kw: urlencode(dict(server="kr", rank="diamond_plus", **kw)))
    with pw.sync_playwright() as driver:
        if not Path(driver.chromium.executable_path).exists():
            pytest.skip("Chromium missing")
        browser = driver.chromium.launch()
        page = browser.new_page(viewport=dict(width=width, height=900))
        page.set_default_timeout(4000)
        page.set_content('<!doctype html><main class="container">'+html+'</main>')
        page.add_style_tag(path=str(WEB / "static/site.css"))
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert page.locator(".power-bar").count() == 4
        assert "26.10" in page.inner_text(".patch-records a[aria-current]")
        assert "patch=16.9&role=bottom" in page.locator(".patch-records a").last.get_attribute("href")
        page.focus(".power-chart summary")
        page.keyboard.press("Enter")
        assert page.locator(".power-chart details[open]").count() == 1
        browser.close()
