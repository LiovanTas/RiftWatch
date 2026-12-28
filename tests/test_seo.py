from types import SimpleNamespace
from xml.etree import ElementTree as ET

from fastapi import FastAPI
from fastapi.testclient import TestClient

from riftwatch.web import seo


def test_public_urls_ignore_untrusted_hosts_and_exclude_player_data():
    app = FastAPI()
    gd = SimpleNamespace(champions={1: SimpleNamespace(slug="ahri"), 2: SimpleNamespace(slug="kaisa")})
    base = seo.origin("Example.ORG")
    seo.register(app, base, lambda: gd)
    client = TestClient(app, base_url="https://untrusted.test")
    assert "Sitemap: https://example.org/sitemap.xml" in client.get("/robots.txt").text
    doc = ET.fromstring(client.get("/sitemap.xml").content)
    urls = [loc.text for loc in doc.findall(".//{*}loc")]
    assert len(urls) == len(set(urls))
    assert base + "/champions/ahri" in urls and base + "/lol-match-review" in urls
    assert all(url.startswith("https://example.org/") for url in urls)
    for template in ["profile.html", "game.html", "recap.html", "error.html"]:
        assert seo.canonical(base, template) == ""
    assert not any("players/" in url or "games/" in url for url in urls)


def test_no_fake_domain_or_host_header_fallback():
    for bad in ("", "localhost", "a.test/path", "a.test:80", "a.test\nDisallow: /", "https://a.test"):
        assert seo.origin(bad) == ""
    app = FastAPI()
    seo.register(app, "", lambda: None)
    client = TestClient(app)
    assert client.get("/sitemap.xml").status_code == 404
    assert "Sitemap:" not in client.get("/robots.txt").text


def test_review_route_has_working_example_and_canonical_url(monkeypatch, tmp_path):
    from riftwatch.web import site

    monkeypatch.setenv("SITE_DOMAIN", "league.example.org")
    app = FastAPI()
    services = SimpleNamespace(pool=None, settings=SimpleNamespace(models_dir=tmp_path))
    site.register(app, services, coach=None, advisor=None, brain=None, gd=SimpleNamespace(champions={}))
    response = TestClient(app).get("/lol-match-review")
    assert response.status_code == 200
    assert 'rel="canonical" href="https://league.example.org/lol-match-review"' in response.text
    assert 'data-jump-win="1440"' in response.text
    assert 'data-rewind' in response.text
    assert 'aria-label="Key play"' in response.text
    assert response.text.count('data-play-ms=') == 4
    assert 'value="1440000" data-turn="1"' in response.text
    assert 'max="1920"' in response.text
    assert 'OP.GG and U.GG' in response.text
    assert response.text.count('id="q-big"') == 1
