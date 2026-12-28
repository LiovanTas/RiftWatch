import os
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from tools import replay_worker as worker
from riftwatch.brain import data, features, registry, train


def test_channel_isolation_and_deduplication():
    def get(key, endpoint, **params):
        if params.get("id") == "missing":
            return []
        if endpoint == "channels":
            assert params["forHandle"] == "@test"
            return [{"contentDetails": {"relatedPlaylists": {"uploads": "list"}}}]
        assert params["playlistId"] == "list"
        return [{"contentDetails": {"videoId": "x"}}] * 2
    assert worker.discover("test", ["missing", "@test"], get) == {
        "@test": ["https://www.youtube.com/watch?v=x"]}


def test_file_lifecycle(tmp_path):
    path = tmp_path / "game.mp4"
    path.write_bytes(b"test")
    old = time.time() - 200
    os.utime(path, (old, old))
    def scan(prev, done):
        return worker.ready(tmp_path, prev, done, {".mp4"})
    seen, queue = scan({}, {})
    assert not queue
    assert scan(seen, {})[1] == [path]
    assert not scan(seen, seen)[1]
    path.write_bytes(b"changed")
    assert not scan(seen, {})[1]


def test_existing_video_not_reprocessed(monkeypatch, tmp_path):
    from riftwatch.vision import library
    path = tmp_path / "video.mp4"
    path.write_bytes(b"video")
    db = MagicMock()
    monkeypatch.setattr(library, "process_one", MagicMock())
    for view, status in [("player", "pending"), ("spectator", "done")]:
        db.execute.return_value.fetchone.return_value = (1, view, status)
        worker.ingest(db, path)
    library.process_one.assert_not_called()
    db.execute.return_value.fetchone.return_value = (1, "spectator", "pending")
    worker.ingest(db, path)
    library.process_one.assert_called_once_with(db, 1, str(path))


def test_candidate_from_synthetic_situations(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    n = 500
    df = pd.DataFrame({c: rng.random(n) for c in features.VARIANTS["full"]})
    for label in data.LABELS:
        df[label] = rng.integers(0, 2, n).astype(float)
    df = df.assign(video_id=np.repeat(np.arange(5), 100), t=np.arange(n), tier="MASTER",
                   patch="15.1", view="spectator", champion="Jax", opponent_champion="Fiora")
    checks = [SimpleNamespace(video_id=i, ok=True) for i in range(4)]
    monkeypatch.setattr(data, "check", lambda *a: checks)
    monkeypatch.setattr(data, "load", lambda *a, **kw: df)
    config = train.TrainConfig
    monkeypatch.setattr(train, "TrainConfig", lambda jobs: config(
        jobs=jobs, bags=1, search=False, families=("trees",), folds=2, max_iter=3,
        importance=False, learning_curve=False))
    settings = SimpleNamespace(models_dir=tmp_path)
    state = {}
    worker.fit(None, settings, state)
    assert "training" not in state
    checks.append(SimpleNamespace(video_id=4, ok=True))
    worker.fit(None, settings, state)
    assert state["training"]["games"] == 5
    assert registry.current(tmp_path) is None
    assert registry.load(tmp_path, state["training"]["candidate"]).units
    worker.fit(None, settings, state)
    assert len(registry.versions(tmp_path)) == 1
