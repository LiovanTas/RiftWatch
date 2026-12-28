from types import SimpleNamespace
from unittest.mock import MagicMock
from riftwatch.web import collection as worker


def setup_job(folder,monkeypatch,counts):
    (folder/"out").mkdir()
    (folder/"collect-ranked.enabled").touch()
    (folder/".env").write_text("RIOT_API_KEY=sample-secret")
    manager=MagicMock()
    conn=manager.__enter__.return_value
    conn.execute.return_value.fetchone.side_effect=[(n,) for n in counts]
    monkeypatch.setattr(worker,"connect",lambda url:manager)
    monkeypatch.setattr(worker.shutil,"disk_usage",lambda path:SimpleNamespace(free=100*1024**3))
    stop=MagicMock()
    stop.is_set.return_value=False
    stop.wait.side_effect=lambda _: setattr(stop.is_set,"return_value",True)
    return SimpleNamespace(database_url="test",riot_api_key="sample-secret"),stop


def test_key_rejection_redacted_no_repeated_calls(tmp_path,monkeypatch):
    settings,stop=setup_job(tmp_path,monkeypatch,[True,100,100])
    run=MagicMock(return_value=[SimpleNamespace(error="RiotAuthError: sample-secret")])
    monkeypatch.setattr(worker.crawl,"crawl_regions",run)
    worker.collect(tmp_path,tmp_path,settings,object(),stop)
    assert run.call_count==1 and stop.wait.call_args.args==(15,)
    log=(tmp_path/"out/ranked-collection.log").read_text()
    assert "key rejected" in log and "sample-secret" not in log


def test_single_job_and_pause_flags(tmp_path,monkeypatch):
    settings,stop=setup_job(tmp_path,monkeypatch,[False])
    run=MagicMock()
    monkeypatch.setattr(worker.crawl,"crawl_regions",run)
    worker.collect(tmp_path,tmp_path,settings,None,stop)
    assert not run.called and stop.wait.call_args.args==(30,)
    assert worker.enabled(tmp_path,tmp_path)
    (tmp_path/"out/stop-collection").touch()
    assert not worker.enabled(tmp_path,tmp_path)


def test_saved_timeline_features_and_target(tmp_path,monkeypatch):
    settings,stop=setup_job(tmp_path,monkeypatch,[True,199999,200000])
    run=MagicMock(return_value=[SimpleNamespace(error=None)])
    extract=MagicMock()
    monkeypatch.setattr(worker.crawl,"crawl_regions",run)
    monkeypatch.setattr(worker.store,"extract_pending",extract)
    worker.collect(tmp_path,tmp_path,settings,object(),stop)
    assert extract.call_count==run.call_count==1
    assert "target reached" in (tmp_path/"collection-status.json").read_text()


def test_replacing_rejected_key_resumes_without_restarting(tmp_path,monkeypatch):
    settings,stop=setup_job(tmp_path,monkeypatch,[True,199999,199999,200000])
    run=MagicMock(side_effect=[[SimpleNamespace(error="RiotAuthError: rejected")],
                               [SimpleNamespace(error=None)]])
    monkeypatch.setattr(worker.crawl,"crawl_regions",run)
    monkeypatch.setattr(worker.store,"extract_pending",MagicMock())
    client=MagicMock()
    monkeypatch.setattr(worker,"RiotClient",client)
    def save(delay):
        assert delay==15
        (tmp_path/".env").write_text("RIOT_API_KEY=changed-secret")
    stop.wait.side_effect=save
    worker.collect(tmp_path,tmp_path,settings,object(),stop)
    assert run.call_count==2 and not (tmp_path/"collection-rejected.json").exists()
    client.assert_called_once_with("changed-secret")
    client.return_value.close.assert_called_once()


def test_dashboard_auth_warning_clears_after_restart(tmp_path):
    from datetime import datetime,timezone
    import json
    from tools.training_status import collector_summary
    log=tmp_path/"ranked-collection.log"
    log.write_text("Riot key rejected")
    now=datetime.now(timezone.utc)
    for state in ("waiting for saved key","collecting"):
        (tmp_path/"collection-status.json").write_text(json.dumps(dict(state=state,utc=now.isoformat())))
        _,label,warning=collector_summary(tmp_path,log,now.timestamp())
        assert bool(warning)==(state!="collecting")
        assert "restart" not in warning


def test_dashboard_displays_verified_in_batch_progress(tmp_path):
    import json
    from datetime import datetime, timezone
    from tools.training_status import collector_summary
    now=datetime.now(timezone.utc)
    log=tmp_path/"ranked-collection.log"
    log.write_text("75,638 ranked timelines stored")
    (tmp_path/"collection-status.json").write_text(json.dumps(dict(
        state="collecting",utc=now.isoformat(),total=76001,added=363)))
    count,state,_=collector_summary(tmp_path,log,now.timestamp())
    assert count=="76,001" and "363 saved" in state
    old=collector_summary(tmp_path,log,now.timestamp()+100)
    assert old[0]=="76,001" and "saved this batch" not in old[1]
    log.write_text("Riot key rejected\nna1 GOLD I: players 2/2, +2 new games (2 this run)")
    assert not collector_summary(tmp_path,log,now.timestamp()+100)[2]


def test_progress_counts_from_database_instead_of_downloads(tmp_path,monkeypatch):
    import json
    settings,stop=setup_job(tmp_path,monkeypatch,[True,199997,199999,200000])
    def run(*args,progress,**kwargs):
        progress("na1 GOLD II: players 2/2, +10 new games (10 this run)")
        report=json.loads((tmp_path/"collection-status.json").read_text())
        assert report["added"]==2 and report["total"]==199999
        return [SimpleNamespace(error=None)]
    monkeypatch.setattr(worker.crawl,"crawl_regions",run)
    monkeypatch.setattr(worker.store,"extract_pending",MagicMock())
    worker.collect(tmp_path,tmp_path,settings,object(),stop)
    assert "target reached" in (tmp_path/"collection-status.json").read_text()


def test_extraction_progress_is_aggregate_only(tmp_path,monkeypatch):
    import json
    settings,stop=setup_job(tmp_path,monkeypatch,[True,199995,200000])
    monkeypatch.setattr(worker.crawl,"crawl_regions",MagicMock(return_value=[SimpleNamespace(error=None)]))
    def extract(conn,limit,progress):
        progress("features: 50/120")
        progress("bad item: private")
        counts=json.loads((tmp_path/"collection-status.json").read_text())
        assert counts["processed"]==50 and counts["queued"]==120
        assert "private" not in str(counts)
    monkeypatch.setattr(worker.store,"extract_pending",extract)
    worker.collect(tmp_path,tmp_path,settings,object(),stop)
    assert "target reached" in (tmp_path/"collection-status.json").read_text()

def test_resaving_after_rejection_allows_one_fresh_attempt(tmp_path, monkeypatch):
    import os
    settings, stop = setup_job(tmp_path, monkeypatch, [True, 199999, 199999, 200000])
    run = MagicMock(side_effect=[[SimpleNamespace(error="RiotAuthError: rejected")],
                                 [SimpleNamespace(error=None)]])
    monkeypatch.setattr(worker.crawl, "crawl_regions", run)
    monkeypatch.setattr(worker.store, "extract_pending", MagicMock())
    def resave(delay):
        assert stop.wait.call_count == 1 and delay == 15
        env = tmp_path / ".env"
        stamp = env.stat().st_mtime_ns + 2_000_000_000
        os.utime(env, ns=(stamp, stamp))
    stop.wait.side_effect = resave
    worker.collect(tmp_path, tmp_path, settings, object(), stop)
    assert run.call_count == 2
    assert not (tmp_path / "collection-rejected.json").exists()
