from tools.collection_coverage import coverage


def test_exclude_unreconciled_restarts_and_pending_rows():
    row = "kr GOLD I: players 2/2, +5 new games (5 this run)"
    end = "66,600/200,000 ranked timelines (+5)."
    lines = [row, row, end, row, "66,595 ranked timelines stored. Target 200,000.", row, end, row]
    assert coverage(lines) == (66600, 1, 1, {("kr", "GOLD"): 5})


def test_window_counts_only_latest_complete_batches():
    row = "na1 IRON IV: players 2/2, +0 new games (0 this run)"
    end = "200/200,000 ranked timelines (+0)."
    assert coverage([row, end, row.replace("na1", "euw1"), end], 1) == (
        200, 1, 0, {("euw1", "IRON"): 0})
