"""``riftwatch`` command line."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from datetime import UTC, datetime

import psycopg
from dotenv import load_dotenv

from riftwatch import __version__
from riftwatch.baselines import build as baseline_build
from riftwatch.baselines import crawl as baseline_crawl
from riftwatch.coach.llm import Coach, CoachError
from riftwatch.coach.pipeline import ReportError, game_report, recent_report
from riftwatch.config import ConfigError, Settings
from riftwatch.db import migrate as migrations
from riftwatch.db import repo
from riftwatch.db.connection import connect
from riftwatch.features import store as feature_store
from riftwatch.ingest import Ingestor, NotFound
from riftwatch.report.terminal import render
from riftwatch.riot.api import QUEUE_NAMES, RiotApi, parse_queues
from riftwatch.riot.client import RiotApiError, RiotClient
from riftwatch.riot.routing import account_region, match_region, parse_riot_id


def _api(settings: Settings) -> RiotApi:
    return RiotApi(RiotClient(settings.require_riot_key()))


def _platform(settings: Settings, args: argparse.Namespace) -> str:
    return args.region or settings.default_platform


def _rank_text(rank: dict | None) -> str:
    if not rank:
        return "unranked (solo/duo)"
    division = f" {rank['rank']}" if rank.get("rank") and rank["tier"] not in repo.APEX else ""
    wins, losses = rank.get("wins", 0), rank.get("losses", 0)
    wr = f", {100 * wins / (wins + losses):.0f}% WR" if wins + losses else ""
    return f"{rank['tier'].title()}{division} {rank.get('leaguePoints', 0)} LP ({wins}W {losses}L{wr})"


def _client_stats(api: RiotApi) -> str:
    s = api.client.stats
    parts = [f"{s['requests']} API requests"]
    rl = sum(v for k, v in s.items() if k.startswith("429"))
    parts.append(f"{rl} rate-limited (429)")
    if s["retries"]:
        parts.append(f"{s['retries']} retries")
    lines = [", ".join(parts)]
    for hit in api.client.rate_limited:
        lines.append(f"    429 from {hit['type']} limit on {hit['routing']} {hit['method']}: "
                     f"retry-after {hit['retry_after']}, app count {hit['app_count']}, "
                     f"method count {hit['method_count']}")
    return "\n".join(lines)


def cmd_doctor(settings: Settings, _args: argparse.Namespace) -> int:
    """Report what is configured and reachable, without calling the Riot API."""
    ok = True
    platform = settings.default_platform
    print(f"riftwatch {__version__}")
    print(
        f"default region   {platform} "
        f"(match-v5: {match_region(platform)}, account-v1: {account_region(platform)})"
    )
    print(f"riot api key     {'set' if settings.riot_api_key else 'MISSING'}")
    ok &= settings.riot_api_key is not None
    print(f"anthropic key    {'set' if settings.anthropic_api_key else 'missing (coach only)'}")
    print(f"coach model      {settings.coach_model}")
    try:
        with connect(settings.database_url) as conn:
            todo = migrations.pending(conn)
        state = f"{len(todo)} pending migration(s)" if todo else "schema up to date"
        print(f"database         reachable, {state}")
        ok &= not todo
    except Exception as exc:  # any connection failure is a diagnosis, not a crash
        print(f"database         UNREACHABLE: {exc}".splitlines()[0])
        print("                 start it with: docker compose up -d db")
        ok = False
    return 0 if ok else 1


def cmd_db_migrate(settings: Settings, _args: argparse.Namespace) -> int:
    with connect(settings.database_url) as conn:
        applied = migrations.migrate(conn)
    if applied:
        for version in applied:
            print(f"applied {version}")
    else:
        print("nothing to apply")
    return 0


def cmd_db_status(settings: Settings, _args: argparse.Namespace) -> int:
    with connect(settings.database_url) as conn:
        done = migrations.applied_versions(conn)
    for m in migrations.discover():
        print(f"[{'x' if m.version in done else ' '}] {m.version}")
    return 0


def cmd_lookup(settings: Settings, args: argparse.Namespace) -> int:
    riot_id = parse_riot_id(args.riot_id)
    platform = _platform(settings, args)
    api = _api(settings)
    with connect(settings.database_url) as conn:
        ing = Ingestor(conn, api)
        account = ing.resolve(riot_id, platform)
        rank = ing.refresh_rank(account["puuid"], platform)
        cached = len(repo.player_match_ids(conn, account["puuid"], limit=100_000))
    print(f"{account['gameName']}#{account['tagLine']}  ({platform})")
    print(f"  rank     {_rank_text(rank)}")
    print(f"  puuid    {account['puuid']}")
    print(f"  cached   {cached} match(es)")
    return 0


def cmd_sync(settings: Settings, args: argparse.Namespace) -> int:
    riot_id = parse_riot_id(args.riot_id)
    api = _api(settings)
    with connect(settings.database_url) as conn:
        result = Ingestor(conn, api).sync(
            riot_id, _platform(settings, args), count=args.count,
            queues=None if args.all_queues else parse_queues(args.queues),
            with_timeline=not args.no_timelines, progress=print,
        )
    print(f"{result.riot_id}: {_rank_text(result.rank)}")
    print(f"  {len(result.new_matches)} new match(es), {result.already_cached} already cached")
    print(f"  {_client_stats(api)}")
    _import_recordings(settings, quiet=True)
    return 0


def _import_recordings(settings: Settings, quiet: bool = False) -> None:
    """Import live recordings and link them to synced matches (cheap; runs after sync)."""
    from riftwatch.live.recorder import default_dir
    from riftwatch.live.store import import_dir

    directory = default_dir()
    if not directory.exists():
        if not quiet:
            print(f"no recordings yet in {directory}")
        return
    with connect(settings.database_url) as conn:
        report = import_dir(conn, directory)
    if report.imported or not quiet:
        print(f"live recordings: {report.imported} imported, {report.linked} linked to matches")
    for name, why in report.skipped if not quiet else []:
        print(f"  skipped {name}: {why}")


def cmd_ml_dataset(settings: Settings, args: argparse.Namespace) -> int:
    from pathlib import Path

    from riftwatch.ml.dataset import build

    tiers = [t.strip().upper() for t in args.tiers.split(",")]
    with connect(settings.database_url) as conn:
        report = build(conn, Path(args.out), tiers=tiers, progress=print)
    print(f"{report.games} games ({report.skipped} skipped) -> {args.out}")
    for role, n in report.rows.items():
        print(f"  {role:<8} {n} rows")
    return 0


def cmd_ml_train(settings: Settings, args: argparse.Namespace) -> int:
    from pathlib import Path

    from riftwatch.ml.situations import ROLES
    from riftwatch.ml.train import save, train

    data = Path(args.data)
    roles = [r.strip().upper() for r in args.roles.split(",")] if args.roles else list(ROLES)
    print(f"{'role':<8} {'decision acc':>12} {'best baseline':>13} {'top-2':>6} "
          f"{'objective AUC':>13} {'death AUC':>9}")
    for role in roles:
        path = data / f"{role}.parquet"
        if not path.exists():
            print(f"{role:<8} no dataset at {path} -- run `riftwatch ml dataset` first")
            continue
        trained = train(path)
        save(trained, Path(settings.models_dir))
        d, o = trained.metrics["decision"], trained.metrics["outcomes"]
        best = max(d["baseline_majority_accuracy"], d["baseline_by_minute_accuracy"])
        def auc(name: str) -> str:
            value = o.get(name, {}).get("auc")
            return "n/a" if value is None else f"{value:.3f}"

        print(f"{role:<8} {d['accuracy']:>12.1%} {best:>13.1%} {d['top2_accuracy']:>6.1%} "
              f"{auc('team_objective'):>13} {auc('player_died'):>9}")
    print(f"models saved to {settings.models_dir} "
          f"({trained.metrics['games']} games, tested on {trained.metrics['test_games']} unseen)")
    return 0


DATASET_FILE = "winprob_dataset_v7.npz"     # the games read for the win-probability model, saved


def _winprob_dataset(settings: Settings, args: argparse.Namespace):
    """Every stored game's states and the item and champion catalog, read from the database or
    (with --reuse) from the copy saved last time."""
    import joblib
    import numpy as np

    from riftwatch.web.gamedata import shared
    from riftwatch.winprob import model as wp

    # v5: Baron and Elder buffs counted by holder (and the Elder read at all), match ids kept;
    # v6: momentum inputs; v7: every take's before and after states (for wp5's paired networks)
    cache = Path(settings.models_dir).parent / DATASET_FILE
    catalog_file = cache.with_suffix(".catalog.joblib")
    limit = getattr(args, "limit", None)
    if args.reuse and cache.exists() and catalog_file.exists() and not limit:
        print(f"reusing the games read last time ({cache})")
        with np.load(cache) as f:
            data = {k: f[k] for k in f.files}
        catalog = joblib.load(catalog_file)
    else:
        with connect(settings.database_url) as conn:
            print("reading items and champions...")
            catalog = wp.build_catalog(conn, shared())
            print(f"  {len(catalog.items):,} finished items, {len(catalog.champions):,} champions")
            print("reading games...")
            data = wp.load_dataset(conn, catalog, limit=limit)
        if not limit:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, **data)
            joblib.dump(catalog, catalog_file)
    print(f"{len(set(data['games'].tolist())):,} games, {len(data['y']):,} minute snapshots (both sides)")
    return data, catalog


def cmd_winprob_cv(settings: Settings, args: argparse.Namespace) -> int:
    """Grouped cross-validation: every game tested once. Compares versions, input sets for the
    richer network and ways of calibrating, and saves the results next to the model."""
    import json

    import numpy as np

    from riftwatch.winprob import model as wp

    data, catalog = _winprob_dataset(settings, args)
    by_name = {name: (name, feats, ident) for name, feats, ident in wp.VARIANTS}
    # The richer network on other inputs first (so the first named is what the rest are measured
    # against), then the versions as they're trained.
    variants = [(f"state_plus:{key}", wp.INPUT_SETS[key], False) for key in (args.inputs.split(",") if args.inputs else [])]
    variants += [by_name[n] for n in args.only.split(",")]
    calibrations = {k: {**wp.CALIBRATIONS, **wp.GROUP_CALIBRATIONS}[k] for k in args.calibration.split(",")}
    groups = {}
    mids = data.get("match_ids")
    if mids is not None and "phase_region" in calibrations:
        groups["phase_region"] = np.char.partition(mids.astype(str), "_")[:, 0][data["games"]]
    if mids is not None and "phase_rank" in calibrations:
        with connect(settings.database_url) as conn:
            tier = dict(conn.execute("SELECT match_id, tier_bucket FROM match_samples WHERE match_id = ANY(%s)",
                                     (mids.tolist(),)).fetchall())
        groups["phase_rank"] = np.asarray([tier.get(m, "UNKNOWN") for m in mids.tolist()])[data["games"]]
    for name in list(calibrations):
        if name in wp.GROUP_CALIBRATIONS and name not in groups:
            print(f"skipping {name}: the saved games have no match ids (read them again without --reuse)")
            del calibrations[name]
    print(f"{args.folds}-fold cross-validation of {', '.join(v[0] for v in variants)}; "
          f"calibrated by {', '.join(calibrations)}")
    out = wp.cross_validate(data, catalog, variants, folds=args.folds, calibrations=calibrations, groups=groups)
    path = Path(settings.models_dir) / wp.DIRNAME / wp.CV_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{'version':<26} {'calibration':<13} {'log loss':>8} {'AUC':>6} {'ECE':>7} {'ECE 30+':>8}  vs first")
    for r in out["results"]:
        vs = r.get("vs_first")
        vs_text = f"{vs['improvement']:+.4f} ({vs['low']:+.4f} to {vs['high']:+.4f})" if vs else ""
        print(f"{r['version']:<26} {r['calibration']:<13} {r['log_loss']:>8.4f} {r['auc']:>6.3f} {r['ece']:>7.4f} "
              f"{r['ece_by_minute'].get('30-', float('nan')):>8.4f}  {vs_text}")
    print(f"on {out['games']:,} games, each tested once; saved to {path}")
    return 0


def cmd_winprob_sanity(settings: Settings, args: argparse.Namespace) -> int:
    """How often a kill, structure or objective lowers the taker's chance, on test games."""
    import json

    import numpy as np

    from riftwatch.winprob import model as wp
    from riftwatch.winprob import sanity

    model = wp.load(settings.models_dir)
    if model is None:
        print("no win-probability model yet: run `riftwatch winprob train` first")
        return 1
    cache = Path(settings.models_dir).parent / DATASET_FILE
    if not cache.exists():
        print(f"no saved games at {cache}: run `riftwatch winprob train` first")
        return 1
    with np.load(cache) as f:
        games, mids = f["games"], f["match_ids"]
    _, _, test_m = wp._split(games)                       # the games the model was tested on
    test = mids[np.unique(games[test_m])].tolist()[: args.games]
    with connect(settings.database_url) as conn:
        result = sanity.check(model, sanity.load_games(conn, test))
    print(f"{'kind':<11} {'events':>8} {'wrong way':>10} {'by >1 pt':>9} {'mean':>7} {'worst':>7}")
    for kind, r in result.items():
        print(f"{kind:<11} {r['events']:>8,} {r['wrong_way']:>10.1%} {r['wrong_by_1pt']:>9.2%} {r['mean']:>+7.2f} "
              f"{r['worst']:>+7.1f}")
    out = Path(settings.models_dir) / wp.DIRNAME / sanity.FILE
    out.write_text(json.dumps({"games": len(test), "kinds": result}, indent=2), encoding="utf-8")
    print(f"on {len(test):,} test games; saved to {out}")
    return 0


def cmd_winprob_train(settings: Settings, args: argparse.Namespace) -> int:
    """Train the win-probability network that Swing is built on: three versions (game state;
    + items and composition; + champions) on the same games, keeping the best."""
    from riftwatch.winprob import model as wp

    data, catalog = _winprob_dataset(settings, args)
    layers = tuple(int(n) for n in args.layers.split(",")) if args.layers else wp.LAYERS
    variants = [v for v in wp.VARIANTS if not args.only or v[0] in args.only.split(",")]
    trained, metrics = wp.train(data, catalog, layers=layers, variants=variants)
    out = wp.save(trained, metrics, settings.models_dir)
    print(f"{'':<12} {'log loss':>9} {'brier':>7} {'AUC':>6} {'calib. err':>10}")
    for v in metrics["variants"]:
        mark = " <- kept" if v["name"] == metrics["chosen"] else ""
        print(f"{v['name']:<12} {v['log_loss']:>9.4f} {v['brier']:>7.4f} {v['auc']:>6.3f} {v['ece']:>10.4f}{mark}")
    b = metrics["baseline"]
    print(f"{'baseline':<12} {b['log_loss']:>9.4f} {b['brier']:>7.4f} {b['auc']:>6.3f} {b['ece']:>10.4f}  (gold lead and minute only)")
    for span, v in metrics["auc_by_minute"].items():
        print(f"  minutes {span:<6} AUC network {v['network']:.3f}  baseline {v['baseline']:.3f}  ({v['rows']:,} rows)")
    print(f"saved to {out} (tested on {metrics['test_games']:,} games it never saw)")
    return 0


def cmd_winprob_backfill(settings: Settings, args: argparse.Namespace) -> int:
    """Work out Swing for every stored game that doesn't have it yet (pages also do it on
    first view, so this only makes champion-wide numbers complete)."""
    from riftwatch.web.gamedata import shared
    from riftwatch.winprob import model as wp
    from riftwatch.winprob import swing

    model = wp.load(settings.models_dir)
    if model is None:
        print("no win-probability model yet: run `riftwatch winprob train` first")
        return 1
    gd = shared()
    with connect(settings.database_url, timeout_s=30) as conn:     # shards start together
        todo = [r[0] for r in conn.execute(
            """SELECT t.match_id FROM match_timelines t JOIN matches m USING (match_id)
                LEFT JOIN match_swing s ON s.match_id = t.match_id AND s.version = %s
               WHERE s.match_id IS NULL AND m.queue_id IN (420, 440) ORDER BY t.match_id""",
            (swing.version(model),))]
        if args.shard:
            # Several processes at once, each on its own share of the games: the Swing
            # arithmetic is plain Python, so separate processes use separate CPU cores.
            import hashlib

            index, count = (int(x) for x in args.shard.split("/"))
            todo = [m for m in todo if int(hashlib.md5(m.encode()).hexdigest(), 16) % count == index]
        if args.limit:
            todo = todo[: args.limit]
    print(f"{len(todo):,} games to work out")
    from concurrent.futures import ThreadPoolExecutor

    def chunk(ids: list[str]) -> int:
        # Each worker has its own connection: reading timelines waits on Postgres, so four
        # at once keep the (single-threaded) Swing arithmetic busy. Several shards starting
        # together can make a connection wait past its timeout, so try a few times.
        import time as clock

        for attempt in range(5):
            try:
                conn = connect(settings.database_url, timeout_s=20)
                break
            except Exception:
                if attempt == 4:
                    raise
                clock.sleep(3 * (attempt + 1))
        with conn:
            return len(swing.for_matches(conn, model, ids, lambda c: gd.champion(c).name))

    done = 0
    chunks = [todo[i:i + 50] for i in range(0, len(todo), 50)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n, got in enumerate(pool.map(chunk, chunks), 1):
            done += got
            if n % 10 == 0 or n == len(chunks):
                print(f"  {min(50 * n, len(todo)):,} / {len(todo):,}", flush=True)
    print(f"{done:,} games now have Swing")
    if not args.limit and not args.shard:
        _winprob_tables(settings, model)
    return 0


def _winprob_tables(settings: Settings, model) -> None:
    from riftwatch.winprob import choices, swing, trades

    with connect(settings.database_url) as conn:
        print("typical swing of each kind of moment...")
        swing.build_norms(conn, model, settings.models_dir)
        print("what each choice did beyond the game state...")
        choices.build(conn, model, settings.models_dir)
        print("what each kind of play gained against the farm it cost...")
        trades.build(conn, model, settings.models_dir)


def cmd_winprob_validate(settings: Settings, args: argparse.Namespace) -> int:
    """Check Swing is a real measure of a player: reliability, prediction, robustness."""
    import joblib

    from riftwatch.winprob import model as wp
    from riftwatch.winprob import validate

    model = wp.load(settings.models_dir)
    if model is None:
        print("no win-probability model yet: run `riftwatch winprob train` first")
        return 1
    backup = Path(settings.models_dir) / "winprob_wp1_backup" / wp.MODEL_FILE
    other = joblib.load(backup) if backup.exists() else None
    with connect(settings.database_url) as conn:
        validate.build(conn, model, settings.models_dir, other_model=other)
    return 0


def cmd_winprob_choices(settings: Settings, args: argparse.Namespace) -> int:
    """Rebuild the choice values and moment norms from the stored Swing."""
    from riftwatch.winprob import model as wp

    model = wp.load(settings.models_dir)
    if model is None:
        print("no win-probability model yet: run `riftwatch winprob train` first")
        return 1
    _winprob_tables(settings, model)
    return 0


def cmd_refresh(settings: Settings, args: argparse.Namespace) -> int:
    from riftwatch.baselines import refresh as rf
    from riftwatch.riot.ddragon import DataDragon

    patch = args.patch or rf.live_patch(DataDragon())
    regions = [r.strip() for r in args.regions.split(",") if r.strip()]
    api = None if args.dry_run else _api(settings)
    with connect(settings.database_url) as conn:
        report = rf.refresh(
            conn, current_patch=patch, target=args.target, dry_run=args.dry_run,
            crawl_fn=(rf.crawler(api, regions, connect, settings.database_url)
                      if api else lambda tiers, players: 0),
            extract_fn=lambda: feature_store.extract_pending(conn, progress=print),
        )
    print(f"patch {report.patch}: crawled games per bucket")
    for bucket in rf.BUCKET_TIERS:
        after = report.after.get(bucket, 0)
        added = after - report.before.get(bucket, 0)
        print(f"  {bucket:<12} {after:>6}" + (f"  (+{added})" if added else ""))
    if api is not None:
        print(f"  {_client_stats(api)}")
    return 0


def cmd_record(settings: Settings, args: argparse.Namespace) -> int:
    if args.import_only:
        _import_recordings(settings)
        return 0
    from riftwatch.live.recorder import Recorder

    Recorder().run(interval=args.interval)
    return 0


def cmd_backfill(settings: Settings, args: argparse.Namespace) -> int:
    riot_id = parse_riot_id(args.riot_id)
    since = datetime.fromisoformat(args.since).replace(tzinfo=UTC) if args.since else None
    api = _api(settings)
    queues = [None] if args.all_queues else list(parse_queues(args.queues))
    with connect(settings.database_url) as conn:
        for queue in queues:
            if queue is not None:
                print(f"{QUEUE_NAMES[queue]}:")
            # One resumable job per queue: Riot filters match ids by one queue at a time.
            result = Ingestor(conn, api).backfill(
                riot_id, _platform(settings, args), queue=queue, start_time=since,
                with_timeline=not args.no_timelines, progress=print,
            )
            state = "complete" if result.finished else "paused (rerun the same command to resume)"
            print(f"  backfill job {result.job_id} {state}: {result.ids_seen} match ids, "
                  f"{result.fetched} downloaded, {result.cached} already cached")
    print(f"  this run: {_client_stats(api)}")
    return 0


def cmd_cache(settings: Settings, _args: argparse.Namespace) -> int:
    with connect(settings.database_url) as conn:
        stats = repo.cache_stats(conn)
    print(f"matches    {stats['matches']}  (timelines {stats['timelines']})")
    print(f"players    {stats['players_seen']} seen across cached games")
    print(f"disk       {stats['raw_bytes'] / 1e6:.1f} MB of raw Riot JSON")
    for kind, c in sorted(stats["counters"].items()):
        total = c["hits"] + c["misses"]
        rate = f"{100 * c['hits'] / total:.0f}%" if total else "-"
        print(f"{kind:<10} {c['hits']} cache hits / {c['misses']} downloads  (hit rate {rate}, "
              f"{c['hits']} API calls saved)")
    return 0


def cmd_features(settings: Settings, args: argparse.Namespace) -> int:
    with connect(settings.database_url) as conn:
        if args.rebuild:
            conn.execute("UPDATE participant_game_summary SET extractor_version = 0")
        done, failures = feature_store.extract_pending(conn, args.limit, progress=print)
    print(f"extracted features for {done} match(es)")
    for match_id, error in failures:
        print(f"  skipped {match_id}: {error}")
    return 0 if not failures else 1


def cmd_crawl(settings: Settings, args: argparse.Namespace) -> int:
    api = _api(settings)
    if args.high_elo:
        tiers = baseline_crawl.HIGH_ELO_TIERS
    elif args.tiers:
        tiers = [t.strip().upper() for t in args.tiers.split(",")]
    else:
        tiers = baseline_crawl.DEFAULT_TIERS
    regions = ([r.strip() for r in args.regions.split(",") if r.strip()] if args.regions
               else [_platform(settings, args)])
    reports = baseline_crawl.crawl_regions(
        settings.database_url, api, regions, connect=connect, progress=print, tiers=tiers,
        players_per_division=args.players, matches_per_player=args.matches,
        max_age_days=args.days,
    )
    with connect(settings.database_url) as conn:
        feature_store.extract_pending(conn)
        counts = baseline_crawl.sample_counts(conn)
        apex = baseline_crawl.high_elo_counts(conn)
    for r in reports:
        state = f"stopped: {r.error}" if r.error else "done"
        print(f"{r.platform}: sampled {r.players} players, {r.matches_new} games downloaded, "
              f"{r.matches_cached} already cached ({state})")
    print(f"  {_client_stats(api)}")
    print("crawled games per tier bucket (all crawls so far):")
    for bucket in baseline_build.TIER_ORDER:
        if bucket in counts:
            print(f"  {bucket:<12} {counts[bucket]}")
    if apex:
        print("games found through each apex tier:")
        for tier in baseline_crawl.HIGH_ELO_TIERS:
            if tier in apex:
                print(f"  {tier:<12} {apex[tier]}")
    if any((r.error or "").startswith("RiotAuthError:") for r in reports):
        print("Riot rejected the key. Save a valid RIOT_API_KEY in .env before resuming.")
        return 3
    return 0 if not any(r.error for r in reports) else 1


def cmd_baselines(settings: Settings, args: argparse.Namespace) -> int:
    with connect(settings.database_url) as conn:
        feature_store.extract_pending(conn)
        report = baseline_build.build(conn, patch_count=args.patches, min_n=args.min_n)
        coverage = conn.execute(
            """
            SELECT tier_bucket, role, max(n) FROM baselines
             WHERE champion_id = 0 AND minute IS NULL GROUP BY tier_bucket, role
            """
        ).fetchall()
    if not report.games:
        print("no crawled games yet -- run `riftwatch crawl` first "
              "(your own synced games are left out so you aren't compared against yourself)")
        return 1
    print(f"built {report.rows} baseline rows from {report.games} games "
          f"(patches {report.patch_window})")
    table: dict[str, dict[str, int]] = {}
    for bucket, role, n in coverage:
        table.setdefault(bucket, {})[role] = n
    roles = ("TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY")
    print(f"  {'players per group':<14}" + "".join(f"{r[:6]:>8}" for r in roles))
    for bucket in baseline_build.TIER_ORDER:
        if bucket in table:
            print(f"  {bucket:<14}" + "".join(f"{table[bucket].get(r, 0):>8}" for r in roles))
    return 0


def _advisor(settings: Settings):
    """The high-elo advisor, if models have been trained (riftwatch ml train)."""
    from pathlib import Path

    directory = Path(settings.models_dir)
    if not any(directory.glob("*.joblib")):
        return None
    from riftwatch.ml.advisor import Advisor

    return Advisor(directory)


def _brain(settings: Settings):
    """The current laning brain trained on the video library, if one has been trained."""
    try:
        from riftwatch.brain import registry

        return registry.load(settings.models_dir)
    except ImportError:
        return None


def cmd_coach(settings: Settings, args: argparse.Namespace) -> int:
    riot_id = parse_riot_id(args.riot_id)
    coach = None
    if not args.offline and settings.anthropic_api_key:
        coach = Coach(settings.coach_model, api_key=settings.anthropic_api_key,
                      effort=settings.coach_effort, thinking=settings.coach_thinking)
    from riftwatch.coach import swing_evidence
    from riftwatch.winprob import model as winprob

    swing_evidence.use(winprob.load(settings.models_dir), settings.models_dir)   # Swing as evidence
    with connect(settings.database_url) as conn:
        account = repo.find_account(conn, riot_id.game_name, riot_id.tag_line)
        if account is None or args.sync:
            api = _api(settings)
            Ingestor(conn, api).sync(riot_id, _platform(settings, args), count=args.games,
                                     queues=parse_queues(args.queues))
            feature_store.extract_pending(conn)
            account = repo.find_account(conn, riot_id.game_name, riot_id.tag_line)
        puuid = account["puuid"]
        if args.match or args.last:
            match_id = args.match or (repo.player_match_ids(
                conn, puuid, queue_id=parse_queues(args.queues), limit=1) or [None])[0]
            if match_id is None:
                raise ReportError("no cached games for this player -- run sync first")
            result = game_report(conn, puuid, match_id, coach=coach, tier=args.tier,
                                 refresh=args.refresh, advisor=_advisor(settings),
                                 brain=_brain(settings))
        else:
            result = recent_report(conn, puuid, games=args.games, coach=coach, tier=args.tier,
                                   refresh=args.refresh, queue_id=parse_queues(args.queues))
    print(render(result, show_evidence=args.evidence))
    if args.html:
        from pathlib import Path

        from riftwatch.report.html import game_html, recent_html

        page = game_html(result) if result.scope == "game" else recent_html(result)
        Path(args.html).write_text(page, encoding="utf-8")
        print(f"\nHTML report written to {args.html}")
    return 0


def cmd_watchdog(settings: Settings, args: argparse.Namespace) -> int:
    from riftwatch.watchdog import win32
    from riftwatch.watchdog.core import parse_hotkey

    if not win32.IS_WINDOWS:
        print("error: the watchdog only runs on Windows", file=sys.stderr)
        return 2
    if args.status:
        from riftwatch.watchdog.run import observe

        obs, windows = observe(0.0)
        if not obs.running:
            print("League game is not running")
        else:
            print(f"League game running (pid {sorted({w.pid for w in windows})}): "
                  f"foreground={obs.foreground} fullscreen={obs.fullscreen} "
                  f"responding={obs.responding}")
        return 0
    from pathlib import Path

    from riftwatch.watchdog.run import run

    spec = parse_hotkey(args.hotkey or settings.kill_hotkey)
    log_file = Path(args.log) if args.log else None
    if args.record:
        import threading

        from riftwatch.live.recorder import Recorder

        stop = threading.Event()
        threading.Thread(target=Recorder().run, kwargs={"should_stop": stop.is_set},
                         daemon=True, name="recorder").start()
    run(spec, auto_kill_after=args.auto_kill_after, hang_threshold=args.hang_seconds,
        log_file=log_file)
    return 0


def cmd_scout(settings: Settings, args: argparse.Namespace) -> int:
    from riftwatch.report.terminal import scout_text
    from riftwatch.riot.ddragon import ChampionNames, DataDragon
    from riftwatch.scout import scout

    api = _api(settings)
    with connect(settings.database_url) as conn:
        report = scout(conn, api, parse_riot_id(args.riot_id), _platform(settings, args),
                       games=args.games, names=ChampionNames(DataDragon()), progress=print)
    print()
    print(scout_text(report))
    print()
    print(f"  {_client_stats(api)}")
    return 0


def cmd_champions(settings: Settings, args: argparse.Namespace) -> int:
    from riftwatch.coach.pipeline import champion_pool
    from riftwatch.report.terminal import pool_text

    riot_id = parse_riot_id(args.riot_id)
    with connect(settings.database_url) as conn:
        account = repo.find_account(conn, riot_id.game_name, riot_id.tag_line)
        if account is None:
            raise ReportError(f"{riot_id} isn't synced yet -- run `riftwatch sync` first")
        report = champion_pool(conn, account["puuid"], games=args.games, tier=args.tier,
                               queue_id=parse_queues(args.queues))
    print(pool_text(report))
    return 0


def cmd_progress(settings: Settings, args: argparse.Namespace) -> int:
    from riftwatch.coach.pipeline import progress_report
    from riftwatch.report.terminal import progress_text

    riot_id = parse_riot_id(args.riot_id)
    with connect(settings.database_url) as conn:
        account = repo.find_account(conn, riot_id.game_name, riot_id.tag_line)
        if account is None:
            raise ReportError(f"{riot_id} isn't synced yet -- run `riftwatch sync` first")
        report = progress_report(conn, account["puuid"], weeks=args.weeks, tier=args.tier,
                                 queue_id=parse_queues(args.queues))
    print(progress_text(report))
    return 0


def cmd_sessions(settings: Settings, args: argparse.Namespace) -> int:
    from riftwatch.coach.pipeline import sessions_report
    from riftwatch.report.terminal import sessions_text

    riot_id = parse_riot_id(args.riot_id)
    with connect(settings.database_url) as conn:
        account = repo.find_account(conn, riot_id.game_name, riot_id.tag_line)
        if account is None:
            raise ReportError(f"{riot_id} isn't synced yet -- run `riftwatch sync` first")
        report = sessions_report(conn, account["puuid"], games=args.games, tier=args.tier,
                                 queue_id=parse_queues(args.queues))
    print(sessions_text(report))
    return 0


def cmd_vision(settings: Settings, args: argparse.Namespace) -> int:
    import json
    from pathlib import Path

    try:
        import cv2
    except ImportError:
        print("error: video analysis needs the cv extras: pip install -e \".[cv]\"",
              file=sys.stderr)
        return 2
    from riftwatch.vision import healthbars, video

    if args.check_panel:
        from riftwatch.vision import spectator

        result = spectator.check(args.video, progress=print)
        s = result.summary()
        print(f"{s['seconds']} seconds; followed champion's bar read in "
              f"{100 * s['coverage']:.0f}% of the seconds the HUD panel showed health")
        print(f"  overhead bar vs HUD panel: median error {s['error_median']}, mean "
              f"{s['error_mean']}, 90th percentile {s['error_p90']} health points")
        return 0

    if args.lane:
        from riftwatch.vision import clock, lane

        if args.game_offset is None:
            found = clock.video_offset(args.video)
            if found is None or found[1] < 0.5:
                raise ValueError("couldn't read the game clock in this video; pass --game-offset "
                                 "(game time at the video's 0:00, in seconds)")
            args.game_offset = round(found[0], 1)
            print(f"game clock: game time = video time {args.game_offset:+.1f} s "
                  f"({100 * found[1]:.0f}% of clock readings agree)")
        until = lane.LANE_END_S if args.until is None else args.until * 60
        rows = video.scan(args.video, fps=4, extra=lane.frame_extra, progress=print,
                          end_s=max(0.0, until - args.game_offset))
        report = lane.trades(lane.samples(rows, game_offset=args.game_offset), until=until)
        s = report.summary()
        print(f"Laning until {until // 60:.0f}:00 game time: {s['trades']} trades "
              f"({s['won']} won, {s['lost']} lost, {s['even']} even), "
              f"{s['skirmishes']} skirmishes with another enemy close")
        if s["trades"]:
            print(f"  net per trade {s['net_per_trade']:+.1f} health points; you started "
                  f"{s['you_started']} and won {s['won_when_you_started']} of those")
        print(f"  within trading range of your opponent {100 * s['in_range_share']:.0f}% of "
              "the time they were on screen")
        for label, key in (("bigger wave", "with_minion_advantage"),
                           ("smaller wave", "with_minion_disadvantage"),
                           ("ultimate ready", "with_ultimate_ready"),
                           ("ultimate on cooldown", "with_ultimate_down")):
            tally = s[key]
            if tally["trades"]:
                print(f"  with the {label}: {tally['trades']} trades, "
                      f"{tally['won']} won, {tally['lost']} lost")
        if s["died_after"] or s["back_after"] or s["opponent_left_low"]:
            print(f"  after trades: died {s['died_after']}, back to base within 45 s "
                  f"{s['back_after']}, opponent left the lane low {s['opponent_left_low']}")
        for t in report.trades:
            m, sec = divmod(int(t.start), 60)
            edge = "" if t.minion_edge is None else f"  minions {t.minion_edge:+d}"
            state = "".join([
                "" if t.level is None else f"  lvl {t.level}",
                "" if t.mana is None else f"  mana {100 * t.mana:.0f}%",
                "" if t.ready is None or not t.level or t.level < 6
                else f"  R {'up' if t.ready >> lane.SLOTS.index('R') & 1 else 'down'}"])
            after = "".join(["  died" if t.died else "",
                             "" if t.back_after_s is None else f"  back {t.back_after_s:.0f}s",
                             "  they left low" if t.opponent_left_low else ""])
            print(f"  {m:>2}:{sec:02d}  you -{100 * t.me_lost:3.0f}  them -{100 * t.opponent_lost:3.0f}"
                  f"  {t.result:<5} started by {t.started_by}{edge}{state}{after}"
                  f"{'  (skirmish)' if t.skirmish else ''}")
        return 0

    if args.frame is not None:
        # One frame with every detected bar boxed: for checking and tuning the detector.
        cap = cv2.VideoCapture(args.video)
        cap.set(cv2.CAP_PROP_POS_MSEC, args.frame * 1000)
        ok, img = cap.read()
        cap.release()
        if not ok:
            raise ValueError(f"no frame at {args.frame}s in {args.video}")
        bars = healthbars.find_bars(img)
        out = Path(args.out) / f"frame-{args.frame:g}s.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), healthbars.draw(img, bars))
        for b in bars:
            print(f"  {b.team:<6} at ({b.x}, {b.y})  {100 * b.fraction:5.1f}%  "
                  f"({b.fill}/{b.total} px, {b.height} px tall)")
        print(f"{len(bars)} bar(s); annotated frame: {out}")
        return 0

    samples = None
    if args.recording:
        from riftwatch.live.recorder import read

        _head, samples, _events = read(Path(args.recording))
    scanned = list(video.frames(args.video, fps=args.fps, progress=print))
    report = video.analyse(scanned, samples)
    out = Path(args.out) / (Path(args.video).stem + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.to_json()), encoding="utf-8")
    seen = sum(1 for s in report.seconds if s.enemies)
    print(f"{len(scanned)} frames read; enemy bars seen in {seen} of {len(report.seconds)} seconds")
    a = report.alignment
    if a is None:
        print("  not aligned" + ("" if samples else " (pass --recording to line up game time)"))
    else:
        print(f"  aligned: game time = video time {a.offset:+d} s ({a.overlap} s of overlap)")
        error = "n/a" if report.own_error is None else f"{report.own_error:.1f} health %"
        print(f"  your own bar vs the recorder: read in {100 * report.own_coverage:.0f}% of "
              f"alive seconds, average error {error}")
    print(f"  per-second results: {out}")
    return 0


def cmd_videos(settings: Settings, args: argparse.Namespace) -> int:
    from pathlib import Path

    from riftwatch.vision import library

    with connect(settings.database_url) as conn:
        if args.videos_command == "add":
            added, known = library.add(
                conn, [Path(p) for p in args.paths], view=args.view, match_id=args.match,
                overrides={"champion": args.champion, "opponent": args.opponent,
                           "role": args.role and args.role.upper(), "tier": args.tier and args.tier.upper()})
            print(f"{added} video(s) added, {known} already in the library")
        elif args.videos_command == "process":
            done, failed = library.process(conn, limit=args.limit, progress=print)
            print(f"{done} video(s) processed, {len(failed)} failed")
            for path, error in failed:
                print(f"  {Path(path).name}: {error}")
        elif args.videos_command == "ingest":
            added, known = library.add(conn, [Path(p) for p in args.paths], view=args.view)
            print(f"{added} new video(s), {known} already known; reading the ones not yet "
                  "archived (about 6 minutes per 30-minute 720p game)...")
            done, failed = library.process(conn, progress=print)
            for path, error in failed:
                print(f"  FAILED {Path(path).name}: {error}")
            if not args.no_train:
                from riftwatch.brain import registry
                from riftwatch.brain.train import train

                try:
                    brain = train(conn, progress=None)
                    version = registry.save(brain, Path(settings.models_dir))
                    usable = sorted({u.head for u in brain.units.values() if u.usable})
                    print(f"brain {version} trained on {brain.data['games']} games "
                          f"({brain.data['situations']} situations); usable: {', '.join(usable)}")
                except ValueError as exc:
                    print(f"brain not trained: {exc}")
            _print_archive(conn, [Path(p) for p in args.paths])
        elif args.videos_command == "archived":
            _print_archive(conn, None)
        elif args.videos_command == "list":
            for row in conn.execute(
                    """SELECT id, status, view, champion, opponent, role, tier, patch,
                              game_offset_s, (SELECT count(*) FROM video_trades t WHERE t.video_id = v.id),
                              title, error FROM videos v ORDER BY id"""):
                (vid, status, view, champ, opp, role, tier, patch, offset, trades, title, error) = row
                who = f"{champ or '?'} vs {opp or '?'} {role or ''} {tier or ''} {patch or ''}".strip()
                extra = (f"offset {offset:+.1f}s, {trades} trades" if status == "done"
                         else (error or ""))
                print(f"  {vid:>4} {status:<7} {view:<9} {who:<45} {extra}")
        elif args.videos_command == "stats":
            st = library.stats(conn, role=args.role and args.role.upper(), champion=args.champion,
                               tier=args.tier and args.tier.upper())
            print(f"{st.group}: {st.videos} video(s), {st.lane_minutes:.0f} minutes of laning")
            if st.trades:
                print(f"  {st.trades} trades ({st.trades_per_10_min:.1f} per 10 minutes); "
                      f"won {st.won}, lost {st.lost}; net {st.net_per_trade:+.1f} health points "
                      f"per trade; the player started {100 * st.started_share:.0f}%")
                for label, (won, n) in (("bigger wave", st.won_with_edge),
                                        ("smaller wave", st.won_without_edge),
                                        ("ultimate ready", st.won_ultimate_ready),
                                        ("ultimate on cooldown", st.won_ultimate_down)):
                    if n:
                        print(f"  with the {label}: won {won} of {n}")
                if st.died_after or st.back_after:
                    print(f"  followed by a death within 10 s: {st.died_after}; by going back "
                          f"to base within 45 s: {st.back_after}")
    return 0


def _unit_score(u: dict) -> str:
    m = u["metrics"]
    if u["skipped"]:
        return f"skipped: {u['skipped']}"
    if "log_loss" in m:
        score = (f"log loss {m['log_loss']:.4f} vs {m['base_log_loss']:.4f} base"
                 + (f", AUC {m['auc']:.3f}" if "auc" in m else "") + f", ECE {m['ece']:.3f}")
    else:
        score = (f"RMSE {100 * m['rmse']:.1f} vs {100 * m['base_rmse']:.1f} base (health points), "
                 f"R2 {m['r2']:+.3f}")
    return (f"{u['family']:<6} {score}; better in {m['folds_better']}/{m['folds']} folds"
            f" -> {'USABLE' if u['usable'] else 'not usable'}")


def _chosen(card: dict, u: dict) -> str:
    """Marks the variant used for replays: the one with the lower held-out loss."""
    if u["skipped"]:
        return ""
    pair = [x for x in card["units"] if x["head"] == u["head"] and x["segment"] == "all"
            and not x["skipped"]]
    loss = lambda x: x["metrics"].get("log_loss", x["metrics"].get("rmse"))  # noqa: E731
    return "  <- used for replays" if len(pair) > 1 and min(pair, key=loss) is u else ""


def _print_brain(card: dict, detail: bool) -> None:
    d = card["data"]
    roles = ", ".join(f"{r.lower()} {n}" for r, n in d.get("roles", {}).items())
    print(f"brain {card['version']} (trained {card['created']}, {d.get('seconds')} s): "
          f"{d['games']} games, {d['situations']} situations ({roles}); analyser v{d['analyzer_version']}")
    if card.get("excluded"):
        print(f"  {len(card['excluded'])} video(s) left out (see: riftwatch brain check)")
    for u in card["units"]:
        if u["segment"] != "all":
            if detail and not u["skipped"]:
                vs = u["metrics"].get("loss_vs_pooled", {})
                print(f"    {u['head']}/{u['variant']}/{u['segment'].lower():<8} {_unit_score(u)}"
                      + (f"; own model {'beats' if u['metrics'].get('beats_pooled') else 'loses to'}"
                         f" pooled ({vs.get('role')} vs {vs.get('pooled')})" if vs else ""))
            continue
        print(f"  {u['head'] + '/' + u['variant']:<20} {_unit_score(u)}"
              + _chosen(card, u))
        if not detail or u["skipped"]:
            continue
        m = u["metrics"]
        cands = ", ".join(f"{c['family']} {c['loss']:.4f}" for c in m.get("candidates", []))
        print(f"      candidates (held-out loss): {cands}")
        roles = m.get("by_role", {})
        if roles:
            print("      by role: " + ", ".join(
                f"{r.lower()} {v['loss']:.4f} vs {v['base_loss']:.4f}"
                + (f" AUC {v['auc']:.2f}" if "auc" in v else "") for r, v in roles.items()))
        imp = [(g, v) for g, v in m.get("importance", {}).items() if v["share"] > 0][:5]
        if imp:
            print("      what matters: " + ", ".join(f"{g} {100 * v['share']:.0f}%" for g, v in imp))
    if detail and card.get("learning_curve"):
        lc = card["learning_curve"]
        pts = "; ".join(f"{p['train_games']:g} games -> {p['loss']:.4f} (base {p['base_loss']:.4f})"
                        for p in lc["points"])
        print(f"  learning curve ({lc['head']}): {pts}")
        print("  more videos " + ("are still helping" if lc["still_improving"]
                                  else "aren't helping much any more"))
    if card.get("patterns"):
        print("  learned:")
        for p in card["patterns"][: None if detail else 5]:
            nat = p.get("natural")
            raw = (f" [raw data: {nat['a']:.3f} over {nat['n_a']} vs {nat['b']:.3f} over "
                   f"{nat['n_b']}]" if detail and nat else "")
            print(f"    - {p['text']} (models agree {p['models_agree']}){raw}")


def _print_archive(conn, under: list | None) -> None:
    """Which video files are fully archived, so safe to delete."""
    from pathlib import Path

    from riftwatch.vision import library

    rows = library.archive_state(conn)
    if under is not None:
        roots = [p.resolve() for p in under]
        rows = [r for r in rows if any(Path(r[1]).resolve().is_relative_to(root)
                                       or Path(r[1]).resolve() == root for root in roots)]
    safe = [r for r in rows if r[2] and r[3]]
    for vid, path, on_disk, ok, why in rows:
        state = ("SAFE TO DELETE" if ok else "keep") if on_disk else ("deleted" if ok else
                                                                      "deleted (not archived)")
        print(f"  {vid:>4} {state:<22} {Path(path).name[:60]:<60} {why}")
    freed = sum(Path(r[1]).stat().st_size for r in safe)
    print(f"{len(safe)} file(s) safe to delete ({freed / 1e9:.1f} GB): everything the model "
          "needs from them is in the database")


def cmd_brain(settings: Settings, args: argparse.Namespace) -> int:
    from pathlib import Path

    from riftwatch.brain import registry

    models = Path(settings.models_dir)
    if args.brain_command == "list":
        cards = registry.versions(models)
        if not cards:
            print("no brain trained yet: riftwatch brain train")
        for c in cards:
            usable = sorted({u["head"] for u in c["units"] if u["usable"] and u["segment"] == "all"})
            print(f"{'*' if c['current'] else ' '} {c['version']}  {c['data']['games']} games, "
                  f"{c['data']['situations']} situations; usable: {', '.join(usable) or 'none'}")
        return 0
    if args.brain_command == "use":
        registry.use(models, args.version)
        print(f"now using brain {args.version}")
        return 0
    if args.brain_command == "needs":
        from riftwatch.brain.train import needs

        version = registry.current(models)
        cards = [c for c in registry.versions(models) if c["version"] == version]
        if not cards:
            print("no brain trained yet: riftwatch brain train")
            return 0
        print(f"what brain {version} needs most:")
        for line in needs(cards[0]):
            print(f"  - {line}")
        return 0
    if args.brain_command in ("status", "explain"):
        version = getattr(args, "version", None) or registry.current(models)
        cards = [c for c in registry.versions(models) if c["version"] == version]
        if not cards:
            print("no brain trained yet: riftwatch brain train")
            return 0
        _print_brain(cards[0], detail=args.brain_command == "explain")
        return 0

    with connect(settings.database_url) as conn:
        if args.brain_command == "check":
            from riftwatch.brain.data import check

            checks = check(conn, args.view)
            for c in checks:
                state = "ok  " if c.ok else "SKIP"
                print(f"  {state} {c.video_id:>4} {c.title[:50]:<50} {c.lane_minutes:4.1f} min, "
                      f"own bar read {100 * c.coverage:3.0f}%, {c.trades} trades")
                for msg in c.problems + c.warnings:
                    print(f"         - {msg}")
            print(f"{sum(c.ok for c in checks)} of {len(checks)} video(s) usable for training")
        elif args.brain_command == "dataset":
            from riftwatch.brain.data import LABELS, load

            df = load(conn, view=args.view, min_tier=args.min_tier)
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(out) if out.suffix == ".parquet" else df.to_csv(out, index=False)
            print(f"{len(df)} situations from {df['video_id'].nunique() if len(df) else 0} "
                  f"video(s) -> {out}")
            for label in LABELS:
                if len(df) and df[label].notna().any():
                    print(f"  {label:<10} known in {int(df[label].notna().sum()):>7}, "
                          f"mean {df[label].mean():.4f}")
        elif args.brain_command == "train":
            from riftwatch.brain.train import TrainConfig, train

            cfg = TrainConfig.quick() if args.quick else TrainConfig()
            for name in ("folds", "bags", "min_tier", "seed"):
                if getattr(args, name) is not None:
                    setattr(cfg, name, getattr(args, name))
            if args.no_search:
                cfg.search = False
            if args.trees_only:
                cfg.families = ("trees",)
            brain = train(conn, cfg, progress=print)
            version = registry.save(brain, models, promote=not args.no_promote)
            print(f"saved brain {version}" + ("" if args.no_promote else " (now current)"))
            _print_brain(brain.card() | {"version": version}, detail=False)
        elif args.brain_command == "review":
            from riftwatch.brain.review import clock, review

            brain = registry.load(models)
            if brain is None:
                raise ValueError("no brain trained yet: riftwatch brain train")
            rv = review(conn, brain, args.video_id)
            if rv is None:
                raise ValueError(f"video {args.video_id} has no laning situations")
            print(f"video {rv.video_id} ({(rv.role or 'role unknown').lower()}), judged by brain "
                  f"{rv.brain_version} ({rv.variant} features); {rv.situations} situations")
            print(rv.summary_text() or "the trade head isn't usable yet: no comparison")
            for m in rv.moments:
                print(f"  [{m.polarity}] {clock(m.t)} {m.kind}: {m.text}")
    return 0


def cmd_eval_coach(settings: Settings, args: argparse.Namespace) -> int:
    import json
    from pathlib import Path

    from riftwatch.coach import evaluate as ev

    if args.offline:
        coach = ev.OfflineCoach()
    else:
        if not settings.anthropic_api_key:
            raise ConfigError("ANTHROPIC_API_KEY is not set (or pass --offline)")
        if settings.coach_model != ev.EVAL_MODEL and not args.any_model:
            raise ConfigError(f"the coach is set to {settings.coach_model}, not {ev.EVAL_MODEL}; "
                              "pass --any-model to evaluate it anyway")
        coach = Coach(settings.coach_model, api_key=settings.anthropic_api_key,
                      effort=settings.coach_effort, thinking=settings.coach_thinking)
    print(f"coach: {coach.label}")
    with connect(settings.database_url) as conn:
        games = ev.sample_games(conn, args.games, seed=args.seed)
        report = ev.evaluate(conn, coach, games, advisor=_advisor(settings), progress=print)
    summary = report.summary()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"coach-{datetime.now(UTC):%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps(report.to_json(), indent=2), encoding="utf-8")
    print()
    for k, v in summary.items():
        print(f"  {k:<26} {v}")
    print(f"\nfull results: {path}")
    return 0


def cmd_serve(settings: Settings, args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print("error: the web server needs the web extras: pip install -e \".[web]\"",
              file=sys.stderr)
        return 2
    # A factory string, so uvicorn can start several worker processes; each builds the app
    # from the same environment (.env is already loaded). Jobs, rate limits and the baseline
    # cache's staleness check all go through Postgres, so the workers stay consistent.
    uvicorn.run("riftwatch.web.app:create_app", factory=True, host=args.host, port=args.port,
                workers=args.workers, log_level="info")
    return 0


def _add_region(p: argparse.ArgumentParser) -> None:
    p.add_argument("--region", "-r", help="na, euw, eune, kr, ... (default: RIFTWATCH_DEFAULT_REGION)")


def _add_queues(p: argparse.ArgumentParser) -> None:
    p.add_argument("--queues", default="solo,flex,draft",
                   help="modes: solo, flex, draft, comma-separated (default all three)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="riftwatch", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="check configuration and database").set_defaults(
        func=cmd_doctor
    )

    p = sub.add_parser("lookup", help="resolve a Riot ID and show its current rank")
    p.add_argument("riot_id", help="Name#TAG")
    _add_region(p)
    p.set_defaults(func=cmd_lookup)

    p = sub.add_parser("sync", help="download a player's newest games into the cache")
    p.add_argument("riot_id", help="Name#TAG")
    _add_region(p)
    p.add_argument("--count", "-n", type=int, default=20, help="newest N games (max 100)")
    _add_queues(p)
    p.add_argument("--all-queues", action="store_true", help="every mode, not just draft and ranked")
    p.add_argument("--no-timelines", action="store_true", help="skip per-minute timelines")
    p.set_defaults(func=cmd_sync)

    p = sub.add_parser("backfill", help="download a player's whole match history (resumable)")
    p.add_argument("riot_id", help="Name#TAG")
    _add_region(p)
    p.add_argument("--since", help="oldest game date, YYYY-MM-DD")
    _add_queues(p)
    p.add_argument("--all-queues", action="store_true", help="every mode, not just draft and ranked")
    p.add_argument("--no-timelines", action="store_true")
    p.set_defaults(func=cmd_backfill)

    sub.add_parser("cache", help="cache size and hit rate").set_defaults(func=cmd_cache)

    p = sub.add_parser("crawl", help="sample ladder games from each tier for baselines")
    _add_region(p)
    p.add_argument("--regions", help="crawl several regions at once, e.g. na,euw,kr")
    p.add_argument("--tiers", help="comma list, e.g. GOLD,PLATINUM (default: Challenger, Grandmaster and Iron..Master)")
    p.add_argument("--high-elo", action="store_true", help="Challenger, Grandmaster and Master")
    p.add_argument("--players", type=int, default=2, help="players per division (default 2)")
    p.add_argument("--matches", type=int, default=5, help="ranked games per player (default 5)")
    p.add_argument("--days", type=float, default=baseline_crawl.DEFAULT_MAX_AGE_DAYS,
                   help="only games from the last N days (default 14)")
    p.set_defaults(func=cmd_crawl)

    p = sub.add_parser("baselines", help="rebuild rank-matched baselines from crawled games")
    p.add_argument("--patches", type=int, default=3, help="newest N patches (default 3)")
    p.add_argument("--min-n", type=int, default=20, help="min players per group (default 20)")
    p.set_defaults(func=cmd_baselines)

    p = sub.add_parser("coach", help="coaching for a player's recent games or one game")
    p.add_argument("riot_id", help="Name#TAG")
    _add_region(p)
    which = p.add_mutually_exclusive_group()
    which.add_argument("--match", help="coach one game by match id")
    which.add_argument("--last", action="store_true", help="coach the most recent game")
    p.add_argument("--games", type=int, default=20, help="recent games to analyse (default 20)")
    p.add_argument("--tier", help="compare against this tier instead of the player's rank")
    _add_queues(p)
    p.add_argument("--sync", action="store_true", help="download new games first")
    p.add_argument("--offline", action="store_true", help="template coach, no LLM call")
    p.add_argument("--refresh", action="store_true", help="ignore the cached coaching")
    p.add_argument("--evidence", action="store_true", help="also print every evidence item")
    p.add_argument("--html", metavar="FILE", help="also write a self-contained HTML report")
    p.set_defaults(func=cmd_coach)

    p = sub.add_parser("watchdog", help="kill switch for League's black-screen hang (Windows)")
    p.add_argument("--hotkey", help="e.g. ctrl+alt+k (default: RIFTWATCH_KILL_HOTKEY or ctrl+alt+k)")
    p.add_argument("--hang-seconds", type=float, default=5.0,
                   help="unresponsive this long while fullscreen = hang (default 5)")
    p.add_argument("--auto-kill-after", type=float, metavar="SECONDS",
                   help="kill a confirmed hang automatically after this long (off by default)")
    p.add_argument("--log", help="append triggers to this file")
    p.add_argument("--status", action="store_true", help="show what the watchdog sees, then exit")
    p.add_argument("--record", action="store_true",
                   help="also record each game second by second for post-game analysis")
    p.set_defaults(func=cmd_watchdog)

    p = sub.add_parser("refresh", help="top up crawled games on the current patch and rebuild baselines")
    p.add_argument("--regions", default="na,euw,kr", help="regions to crawl (default na,euw,kr)")
    p.add_argument("--target", type=int, default=300, help="crawled games per rank bucket (default 300)")
    p.add_argument("--patch", help="patch to fill (default: the live patch from Data Dragon)")
    p.add_argument("--dry-run", action="store_true", help="only report what would be crawled")
    p.set_defaults(func=cmd_refresh)

    ml = sub.add_parser("ml", help="high-elo models: build the dataset, train").add_subparsers(
        dest="ml_command", required=True)
    p = ml.add_parser("dataset", help="build per-role training tables from crawled games")
    p.add_argument("--tiers", default="CHALLENGER,GRANDMASTER",
                   help="ladder tiers whose games to use (default CHALLENGER,GRANDMASTER)")
    p.add_argument("--out", default="out/ml/data", help="where to write the tables")
    p.set_defaults(func=cmd_ml_dataset)
    p = ml.add_parser("train", help="train and evaluate the models for each role")
    p.add_argument("--data", default="out/ml/data", help="tables from `ml dataset`")
    p.add_argument("--roles", help="comma list, e.g. JUNGLE,MIDDLE (default: all five)")
    p.set_defaults(func=cmd_ml_train)

    wpcmd = sub.add_parser("winprob", help="the win-probability network behind Swing").add_subparsers(
        dest="winprob_command", required=True)
    p = wpcmd.add_parser("train", help="train and evaluate it on every stored game with a timeline")
    p.add_argument("--limit", type=int, help="only this many games (a quick trial)")
    p.add_argument("--reuse", action="store_true", help="reuse the games read last time instead of the database")
    p.add_argument("--layers", help="hidden layer sizes, e.g. 128,64 (default 64,32)")
    p.add_argument("--only", help="train only these versions, e.g. state,items (default all three)")
    p.set_defaults(func=cmd_winprob_train)
    p = wpcmd.add_parser("cv", help="cross-validate versions, inputs and calibrations (every game tested once)")
    p.add_argument("--reuse", action="store_true", help="reuse the games read last time instead of the database")
    p.add_argument("--folds", type=int, default=5, help="folds (default 5)")
    p.add_argument("--only", default="state_plus,stacked_plus", help="versions (default state_plus,stacked_plus)")
    p.add_argument("--inputs", help="also the richer network on these input sets, e.g. rich,plus_tower_tiers")
    p.add_argument("--calibration", default="platt,beta,phase",
                   help="ways of calibrating: platt, beta, phase, phase_rank, phase_region (default platt,beta,phase)")
    p.set_defaults(func=cmd_winprob_cv)
    p = wpcmd.add_parser("sanity", help="how often a take lowers the taker's chance, on the model's test games")
    p.add_argument("--games", type=int, default=1000, help="test games to read (default 1000)")
    p.set_defaults(func=cmd_winprob_sanity)
    p = wpcmd.add_parser("backfill", help="work out Swing for every stored game that doesn't have it")
    p.add_argument("--limit", type=int, help="only this many games")
    p.add_argument("--shard", help="i/n: only this process's share of the games, to run n processes at once "
                                   "(then run `winprob choices` once they're all done)")
    p.set_defaults(func=cmd_winprob_backfill)
    p = wpcmd.add_parser("validate", help="check Swing repeats, predicts and doesn't hinge on arbitrary choices")
    p.set_defaults(func=cmd_winprob_validate)
    p = wpcmd.add_parser("choices", help="rebuild what each item, skill, rune and spell choice did beyond the game state")
    p.set_defaults(func=cmd_winprob_choices)

    p = sub.add_parser("record", help="record games second by second from the game client")
    p.add_argument("--interval", type=float, default=1.0, help="seconds between samples")
    p.add_argument("--import", dest="import_only", action="store_true",
                   help="import and link recordings instead of recording")
    p.set_defaults(func=cmd_record)

    p = sub.add_parser("scout", help="rank, champion experience and form of everyone in a live game")
    p.add_argument("riot_id", help="Name#TAG of a player in the game")
    _add_region(p)
    p.add_argument("--games", type=int, default=10, help="recent ranked games per player (max 100)")
    p.set_defaults(func=cmd_scout)

    p = sub.add_parser("champions", help="how a player performs on each champion they play")
    p.add_argument("riot_id", help="Name#TAG")
    p.add_argument("--games", type=int, default=100, help="newest N games (default 100)")
    p.add_argument("--tier", help="compare against this tier instead of the player's rank")
    _add_queues(p)
    p.set_defaults(func=cmd_champions)

    p = sub.add_parser("progress", help="a player's games week by week, against one fixed yardstick")
    p.add_argument("riot_id", help="Name#TAG")
    p.add_argument("--weeks", type=int, default=12, help="how far back (default 12)")
    p.add_argument("--tier", help="compare against this tier instead of the player's rank")
    _add_queues(p)
    p.set_defaults(func=cmd_progress)

    p = sub.add_parser("sessions", help="does play change late in a session or after losses")
    p.add_argument("riot_id", help="Name#TAG")
    p.add_argument("--games", type=int, default=200, help="newest N games (default 200)")
    p.add_argument("--tier", help="compare against this tier instead of the player's rank")
    _add_queues(p)
    p.set_defaults(func=cmd_sessions)

    p = sub.add_parser("vision", help="read health bars from a recorded game video (after the game)")
    p.add_argument("video", help="video file of a finished game")
    p.add_argument("--recording", help="the live recording of the same game, to line up game "
                                       "time and check accuracy against your own health")
    p.add_argument("--fps", type=float, default=2.0, help="frames read per second (default 2)")
    p.add_argument("--frame", type=float, help="just one frame at this many seconds: saves it "
                                               "with detected bars boxed, for checking")
    p.add_argument("--lane", action="store_true",
                   help="trades with your lane opponent and spacing, from the laning phase")
    p.add_argument("--game-offset", type=float,
                   help="game time at the video's 0:00, in seconds (default: read off the game clock)")
    p.add_argument("--until", type=float, help="end of laning in game minutes (default 14)")
    p.add_argument("--check-panel", action="store_true",
                   help="replay/spectator footage: measure the reader against the HUD panel's "
                        "health for the followed champion")
    p.add_argument("--out", default="out/vision", help="where results go")
    p.set_defaults(func=cmd_vision)

    videos = sub.add_parser("videos", help="the gameplay video library: add, process, learn from")
    vsub = videos.add_subparsers(dest="videos_command", required=True)
    p = vsub.add_parser("add", help="register video files or folders")
    p.add_argument("paths", nargs="+")
    p.add_argument("--view", choices=["spectator", "player"], default="spectator",
                   help="spectator: replays (the default); player: your own games")
    p.add_argument("--match", help="the Riot match id (your own games)")
    p.add_argument("--champion", help="the followed champion, if not in the file name")
    p.add_argument("--opponent")
    p.add_argument("--role")
    p.add_argument("--tier")
    p.set_defaults(func=cmd_videos)
    p = vsub.add_parser("process", help="read clocks and analyse laning for new or outdated videos")
    p.add_argument("--limit", type=int)
    p.set_defaults(func=cmd_videos)
    p = vsub.add_parser("ingest", help="add, read every frame into the archive, analyse, retrain, "
                                       "and say which files are safe to delete")
    p.add_argument("paths", nargs="+")
    p.add_argument("--view", choices=["spectator", "player"], default="spectator")
    p.add_argument("--no-train", action="store_true")
    p.set_defaults(func=cmd_videos)
    vsub.add_parser("archived", help="which video files are fully archived (safe to delete)"
                    ).set_defaults(func=cmd_videos)
    vsub.add_parser("list", help="every video and its state").set_defaults(func=cmd_videos)
    p = vsub.add_parser("stats", help="how the library's players trade in lane")
    p.add_argument("--role")
    p.add_argument("--champion")
    p.add_argument("--tier")
    p.set_defaults(func=cmd_videos)

    brain = sub.add_parser("brain", help="the laning brain: learn from the video library, judge videos")
    bsub = brain.add_subparsers(dest="brain_command", required=True)
    p = bsub.add_parser("check", help="which videos are fit to train on, and why not")
    p.add_argument("--view", default="spectator")
    p.set_defaults(func=cmd_brain)
    p = bsub.add_parser("dataset", help="export the situations with features and labels")
    p.add_argument("--out", default="out/ml/data/brain_situations.parquet")
    p.add_argument("--view", default="spectator")
    p.add_argument("--min-tier")
    p.set_defaults(func=cmd_brain)
    p = bsub.add_parser("train", help="train, cross-validate and save a new brain")
    p.add_argument("--quick", action="store_true", help="few folds and bags, no search")
    p.add_argument("--folds", type=int)
    p.add_argument("--bags", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--min-tier", help="only videos at or above this tier")
    p.add_argument("--no-search", action="store_true", help="first setting of each model family only")
    p.add_argument("--trees-only", action="store_true", help="skip the neural network")
    p.add_argument("--no-promote", action="store_true", help="save it without making it current")
    p.set_defaults(func=cmd_brain)
    bsub.add_parser("list", help="every saved brain").set_defaults(func=cmd_brain)
    p = bsub.add_parser("status", help="the current brain's heads and scores")
    p.set_defaults(func=cmd_brain)
    p = bsub.add_parser("explain", help="scores, model comparison, importance, learning curve, patterns")
    p.add_argument("version", nargs="?")
    p.set_defaults(func=cmd_brain)
    bsub.add_parser("needs", help="which videos to add next").set_defaults(func=cmd_brain)
    p = bsub.add_parser("use", help="make a saved brain current")
    p.add_argument("version")
    p.set_defaults(func=cmd_brain)
    p = bsub.add_parser("review", help="judge one processed video's laning")
    p.add_argument("video_id", type=int)
    p.set_defaults(func=cmd_brain)

    p = sub.add_parser("eval-coach", help="measure the coach's grounding, faithfulness and cost on sampled games")
    p.add_argument("--games", type=int, default=20, help="games to sample (default 20)")
    p.add_argument("--seed", type=int, default=1, help="sample seed; same seed, same games")
    p.add_argument("--offline", action="store_true", help="evaluate the template coach (free)")
    p.add_argument("--any-model", action="store_true",
                   help="allow a coach model other than claude-sonnet-5-5")
    p.add_argument("--out", default="out/eval", help="where to write the full results")
    p.set_defaults(func=cmd_eval_coach)

    p = sub.add_parser("serve", help="run the web API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--workers", type=int, default=1, help="server processes (default 1)")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("features", help="extract per-minute features from cached timelines")
    p.add_argument("--limit", type=int, help="at most N matches this run")
    p.add_argument("--rebuild", action="store_true", help="re-extract every match")
    p.set_defaults(func=cmd_features)

    db = sub.add_parser("db", help="database management").add_subparsers(
        dest="db_command", required=True
    )
    db.add_parser("migrate", help="apply pending migrations").set_defaults(func=cmd_db_migrate)
    db.add_parser("status", help="list migrations and whether each is applied").set_defaults(
        func=cmd_db_status
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    # Riot IDs can be in any script; a redirected Windows console is cp1252, so print what
    # it can rather than crash.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    load_dotenv()
    # Scheduled tasks start in another folder (Task Scheduler uses System32), so also read the
    # project's own .env; values already set (including from the line above) win.
    from pathlib import Path

    project_env = Path(__file__).resolve().parents[2] / ".env"
    if project_env.exists():
        load_dotenv(project_env)
    args = build_parser().parse_args(argv)
    try:
        return args.func(Settings.from_env(), args)
    except (ConfigError, NotFound, RiotApiError, ReportError, CoachError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except psycopg.OperationalError as exc:
        print(f"error: database unreachable ({str(exc).splitlines()[0]}); "
              "start it with: docker compose up -d db", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
