import json
from unittest.mock import MagicMock

from riftwatch.web.coverage import snapshot


def test_aggregate_coverage_uses_live_lane_query_without_exporting_ids():
    conn = MagicMock()
    conn.execute.return_value.fetchall.side_effect = [
        [("16.9","na1","GOLD",4), ("16.10","kr","UNKNOWN",6)],
        [("private_id",4)],
    ]
    conn.execute.return_value.__iter__.return_value = [("private_id",1,2,-30,-130,20,234,210)]
    result = snapshot(conn)
    assert result["total"] == 10
    assert result["middle_sample"] == result["eligible"] == 1
    assert "private_id" not in json.dumps(result)
    assert "lane_strength" in conn.execute.call_args.args[0]


def test_no_snapshots():
    conn = MagicMock()
    conn.execute.return_value.fetchall.side_effect = [[], []]
    assert snapshot(conn) == dict(total=0, groups=[], middle_sample=0, eligible=0)


def test_holdout_numeric_order_and_support():
    from riftwatch.web.coverage import validation_window, temporal_check
    groups = [dict(patch=p,games=500) for p in ("16.10","16.9","16.11","bad","16.9","16.10")]
    patches = validation_window(groups)
    assert patches == ["16.9","16.10"]
    conn = MagicMock()
    assert temporal_check(conn, ["16.9"]) is None
    conn.execute.return_value.fetchall.return_value = [("TOP",None,20,0,None,None,None,0,None,None,None), ("TOP","GOLD",20,0,None,None,None,0,None,None,None)]
    result = temporal_check(conn, patches)
    assert result["roles"][0]["even"] is None
    assert result["tiers"][0]["tier"] == "GOLD"
    assert conn.execute.call_args.args[1] == ("16.10", "16.10", ["16.9"], "16.10")
    assert "first_game" in conn.execute.call_args.args[0]


def test_report_separates_weak_evidence_and_worse_predictions():
    from tools.coverage_report import describe
    rows = [dict(role="JUNGLE", total=20, covered=0, se=None),
            dict(role="TOP", total=40, covered=20, se=2, even=1000, adjusted=1010)]
    lines = describe(dict(train=["16.9"], test="16.10", roles=rows))
    assert "insufficient data" in lines[1]
    assert "Reduction -10.0 [-13.9, -6.1]" in lines[2]


def test_unavailable_database_is_retryable_and_redacted():
    import pytest
    import psycopg
    from fastapi import HTTPException
    from riftwatch.web.app import check_database
    pool=MagicMock()
    pool.connection.side_effect=psycopg.OperationalError("private database address")
    with pytest.raises(HTTPException) as err:
        check_database(pool)
    assert err.value.status_code==503 and "private" not in err.value.detail
    assert err.value.headers["Retry-After"]=="5"
    pool.connection.assert_called_once_with(timeout=2)


def test_workspace_log_freshness(tmp_path):
    from tools.workspace_health import activity
    path=tmp_path/"collection.log"
    assert activity(path,0)=="no log"
    path.write_text("test")
    now=path.stat().st_mtime
    assert activity(path,now+599).startswith("recent")
    assert activity(path,now+600).startswith("stale")


def test_rank_report_uses_paired_games_and_marks_sparse_groups():
    from tools.coverage_report import describe
    common = dict(total=201, covered=200, even=900, adjusted=890, se=4,
                  pooled=880, ranked=875, rank_se=1)
    lines = describe(dict(train=["16.23"], test="16.24", timelines=100001, tiers=[],
                          roles=[dict(common, role="TOP", paired=120),
                                 dict(common, role="JUNGLE", paired=99)]))
    assert any("TOP 120 paired games" in line and "gain +5.0" in line for line in lines)
    assert any("JUNGLE 99 paired games, insufficient data" in line for line in lines)
