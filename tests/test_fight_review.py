from pathlib import Path

import pytest

from riftwatch.web.mapview import fight_windows


def frame(stamp, extra):
    return dict(timestamp=stamp, participantFrames={
        str(pid): {"totalGold": 1000 + (extra if pid == 1 else 0)}
        for pid in range(1, 11)
    })


def review(frames, team=100, me=1):
    teams = {pid: 100 if pid <= 5 else 200 for pid in range(1, 11)}
    names = {pid: f"Player {pid}" for pid in teams}
    events = [dict(type="CHAMPION_KILL", position={"x": 500, "y": 500},
                   timestamp=t, killerId=k, victimId=v, assistingParticipantIds=a,
                   shutdownBounty=b)
              for t, k, v, a, b in [(65000, 2, 6, [1, 3], 200), (72000, 7, 1, [8], 300)]]
    return fight_windows(events, teams, names, team, frames=frames, me=me)[0]


def test_fight_perspective():
    frames = [frame(60000, -100), frame(120000, 200)]
    result = review(frames)
    assert result["personal"] == dict(kills=0, deaths=1, assists=1)
    assert result["lead"] == dict(start="1:00", end="2:00", before=-100, after=200, change=300)
    assert result["sequence"][0]["assists"] == ["Player 1", "Player 3"]
    assert [e["time"] for e in result["sequence"]] == ["1:05", "1:12"]
    red = review(frames, 200, 7)
    assert red["lead"]["change"] == -300
    assert (red["shutdown"], red["enemy_shutdown"]) == (300, 200)
    assert red["personal"]["kills"] == 1
    assert review(frames, me=4)["personal"] == dict(kills=0, deaths=0, assists=0)


def test_no_inferred_lead_on_missing_or_ambiguous_data():
    first = frame(60000, 0)
    incomplete = frame(120000, 100)
    del incomplete["participantFrames"]["2"]["totalGold"]
    for frames in ([], [first], [first, incomplete], [first, frame(180000, 200)],
                   [first, frame(72000, 0)], [frame(65000, 0), frame(120000, 0)]):
        assert review(frames)["lead"] is None


@pytest.mark.parametrize("width", [360, 1440])
def test_fight_replay(width):
    pw = pytest.importorskip("playwright.sync_api")
    static = Path(__file__).resolve().parents[1] / "src/riftwatch/web/static"
    data = dict(minutes=[dict(minute=i, events=[], pos={}) for i in range(3)],
                players=[], first=1, map="/map.png", me=1,
                fights=[review([frame(60000, -100), frame(120000, 200)])])
    html = """<!doctype html><div class="detail-root"><div class="d-tabs">
        <button data-pane="map">Review</button></div>
        <div class="d-pane" data-pane="map" data-map-url="/testmap"></div></div>"""

    def serve(route):
        if route.request.url.endswith("/testmap"):
            return route.fulfill(json=data)
        if route.request.url.endswith("/"):
            return route.fulfill(body=html, content_type="text/html")
        return route.abort()

    with pw.sync_playwright() as driver:
        if not Path(driver.chromium.executable_path).is_file():
            pytest.skip("Chromium missing")
        browser = driver.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": 900})
        page.set_default_timeout(4000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("**/*", serve)
        page.goto("http://fixture.test/")
        page.add_style_tag(path=str(static / "site.css"))
        page.add_script_tag(path=str(static / "site.js"))
        page.click(".d-tabs button")
        try:
            page.wait_for_selector(".rw-fight")
        finally:
            assert not errors
        assert "Your K/D/A 0 / 1 / 1" in page.inner_text(".rw-fight")
        assert "(+300)" in page.inner_text(".rw-fight")
        page.focus(".rw-fight summary")
        page.keyboard.press("Enter")
        assert page.locator(".rw-fight li:visible").count() == 2
        assert "Assisted by Player 1, Player 3" in page.inner_text(".rw-fight")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        browser.close()
