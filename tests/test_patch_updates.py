import httpx
import pytest

from riftwatch.riot.ddragon import DataDragon
from riftwatch.web import gamedata as gd


@pytest.fixture
def source(tmp_path,monkeypatch):
    options = {"version":"16.9.1", "block":None}
    calls = []

    def respond(req):
        path = req.url.path
        calls.append(path)
        if options["block"] and path.endswith(options["block"]):
            return httpx.Response(503)
        if path.endswith("versions.json"):
            return httpx.Response(200,json=[options["version"]])
        version = path.split("/")[2]
        docs = {"champion.json":{"data":{"A":{"key":"1","id":"A","name":"Hero"+version}}},
                "summoner.json":{"data":{"B":{"key":"2","id":"B","name":"Spell"}}},
                "item.json":{"data":{"7":{"name":"Item"+version}}},
                "runesReforged.json":[{"id":11,"name":"Rune","icon":"icon","slots":[]}]}
        name = path.split("/")[-1]
        return httpx.Response(200,json={"data":{}} if options.get("bad")==name else docs[name])

    dd = DataDragon(cache_dir=tmp_path,transport=httpx.MockTransport(respond))
    monkeypatch.setattr(gd, "_shared", gd.GameData(dd).load())
    yield dd, options, calls
    dd.close()


def test_new_version_offline_partial_hotfix_and_recovery(source):
    dd, options, calls = source
    old = gd.shared()
    assert old.loaded
    options.update(version="16.10.1", block="item.json")
    assert not gd.refresh() and gd.shared() is old
    options.update(block=None)
    assert gd.refresh()
    current = gd.shared()
    assert current.item(7).name == "Item16.10.1"
    assert current.champion(1).name == "Hero16.10.1"
    assert "16.9.1" in old.champion_icon(1)
    assert "16.10.1" in current.spell_icon(2)
    before = len(calls)
    assert not gd.refresh() and len(calls) == before+1
    options.update(version="16.10.2",bad="summoner.json")
    assert not gd.refresh() and gd.shared() is current
    options.update(bad=None)
    assert gd.refresh() and gd.shared().version == "16.10.2"
    options.update(version="16.9.1")
    assert not gd.refresh() and gd.shared().version == "16.10.2"
    options.update(block="versions.json")
    assert not gd.refresh()
    assert gd.GameData(dd).load().version == "16.10.2"


def test_cold_start_uses_previous_complete_release(source):
    dd, options, _ = source
    options.update(version="16.10.1",block="runesReforged.json")
    dd.versions(refresh=True)
    assert gd.GameData(dd).load().version == "16.9.1"
    options.update(block="versions.json")
    dd._versions = None
    assert gd.GameData(dd).load().version == "16.9.1"
    options.update(block=None,version="../../invalid")
    assert not gd.refresh()
    assert gd.shared().version == "16.9.1"


def test_offline_empty_cache_recovers(source,monkeypatch):
    dd,options,_ = source
    options["block"]="versions.json"
    dd.cache_dir = dd.cache_dir/"new"
    dd._versions = None
    monkeypatch.setattr(gd,"_shared",gd.GameData(dd).load())
    assert not gd.shared().loaded
    options.update(block=None)
    assert gd.refresh() and gd.shared().loaded


def test_scope():
    known = {"16.9":100000, "16.11":0, "16.10":100}
    assert gd.stats_patch(None,known) == "16.10"
    assert gd.stats_patch("",known) == "16.10"
    assert gd.stats_patch("16.9",known) == "16.9"
    assert gd.stats_patch("all",known) is None
    assert gd.stats_patch(None,{}) is None


def test_running_site_switches_snapshot_and_clears_board(source, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from riftwatch.web import site

    dd, options, calls = source
    app = FastAPI()
    services = SimpleNamespace(pool=None, settings=SimpleNamespace(models_dir=tmp_path))
    site.register(app, services, coach=None, advisor=None, brain=None)
    client = TestClient(app)
    flushed = []
    monkeypatch.setattr(site.champ_stats, "clear_cache", lambda: flushed.append(True))
    assert client.get("/api/patch").json()["patch"] == "26.9"
    options.update(version="16.10.1")
    app.state.update_patch()
    assert client.get("/api/patch").json() == dict(version="16.10.1", patch="26.10",
                                                   automatic=True, interval_seconds=600)
    app.state.update_patch()
    assert flushed == [True]
