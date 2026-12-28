"""RiftWatch web API.

    uvicorn riftwatch.web.app:app

Request handlers only ever read Postgres (pooled connections, indexed feature tables, cached
coaching). Anything slow -- downloading from Riot, generating coaching -- is either a
background job or an explicit POST, so opening a page never waits on Riot or the LLM.
"""

from __future__ import annotations

import json
from time import perf_counter
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from psycopg_pool import ConnectionPool
from starlette.datastructures import MutableHeaders
from starlette.middleware.gzip import GZipMiddleware

import riftwatch.db.connection  # noqa: F401  (installs the orjson jsonb codecs)
from riftwatch import __version__
from riftwatch.coach.llm import Coach, CoachError
from riftwatch.coach.pipeline import (
    ReportError,
    champion_pool,
    game_report,
    progress_report,
    sessions_report,
    recent_report,
    stream_coaching,
)
from riftwatch.config import ConfigError, Settings
from riftwatch.db import repo
from riftwatch.features import store as feature_store
from riftwatch.ingest import Ingestor, NotFound
from riftwatch.report.html import game_html
from riftwatch.riot.api import QUEUE_NAMES, SUPPORTED_QUEUES, RiotApi
from riftwatch.riot.client import RiotApiError, RiotClient
from riftwatch.riot.routing import RiotId, UnknownRegion, platform_for
from riftwatch.web import limits, serialize, site
from riftwatch.web.jobs import JobQueue

from riftwatch.web.inline import SCRIPT_HASHES

SECURITY_HEADERS = (
    ("x-content-type-options", "nosniff"),
    ("x-frame-options", "DENY"),
    ("referrer-policy", "same-origin"),
    ("permissions-policy", "camera=(), microphone=(), geolocation=(), payment=(), usb=()"),
    ("cross-origin-opener-policy", "same-origin"),
    # Ignored over plain http (local use); once the site is behind https, browsers stick to it.
    ("strict-transport-security", "max-age=31536000"),
)
# What pages may load: scripts only from this site, plus the few fixed inline scripts by hash
# (web/inline.py), so injected markup can't run a script of its own; images from Riot's Data Dragon and CommunityDragon, fonts from
# Google, and requests only back to this site, so injected markup can't pull in a script from
# elsewhere or send anything off-site. The interactive API docs load Swagger UI from a CDN, so
# they go without it.
CONTENT_SECURITY_POLICY = (
    f"default-src 'self'; script-src 'self' {SCRIPT_HASHES}; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src 'self' https://fonts.gstatic.com; "
    "img-src 'self' data: https://ddragon.leagueoflegends.com https://raw.communitydragon.org; "
    "connect-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
)
CSP_EXEMPT = ("/api/docs", "/api/openapi.json")


def check_database(pool):
    """Return a bounded readiness failure without disclosing connection details."""
    from psycopg import Error
    from psycopg_pool import PoolClosed, PoolTimeout
    try:
        with pool.connection(timeout=2) as conn, conn.transaction():
            conn.execute("SET LOCAL statement_timeout = '1500ms'")
            conn.execute("SELECT 1")
    except (Error, PoolClosed, PoolTimeout) as exc:
        raise HTTPException(503, "Database unavailable", headers={"Retry-After":"5"}) from exc


def _workspace_status(state):
    """Record only a development server lifecycle event. No account or network data."""
    from datetime import datetime, timezone
    from pathlib import Path
    project = Path(__file__).resolve().parents[3]
    if not (project.parent / "Workspace-RiftWatch.cmd").is_file():
        return
    target = project / "out" / "workspace-status.json"
    try:
        target.parent.mkdir(exist_ok=True)
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(state=state, utc=datetime.now(timezone.utc).isoformat())),
                        encoding="utf8")
        temp.replace(target)
    except OSError:
        pass


class SecurityHeaders:
    """Plain ASGI middleware (not BaseHTTPMiddleware), so streamed coaching passes through
    untouched."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        if scope.get("method") in UNSAFE_METHODS and _cross_site(scope):
            # Another site's page making its visitors' browsers start coaching, scouting or
            # updates would spend the server's AI budget and Riot quota under each visitor's
            # own limits. Browsers say where a request comes from; scripts and curl send
            # neither header and aren't affected.
            response = JSONResponse({"error": "cross-site requests aren't accepted"}, status_code=403)
            return await response(scope, receive, send)

        started = perf_counter()

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.append("server-timing", f"app;dur={(perf_counter()-started)*1000:.1f}")
                for name, value in SECURITY_HEADERS:
                    headers.setdefault(name, value)
                if not scope.get("path", "").startswith(CSP_EXEMPT):
                    headers.setdefault("content-security-policy", CONTENT_SECURITY_POLICY)
            await send(message)

        await self.app(scope, receive, send_with_headers)


UNSAFE_METHODS = ("POST", "PUT", "PATCH", "DELETE")


def _cross_site(scope) -> bool:
    """Whether the browser says this request came from another site: Sec-Fetch-Site says
    cross-site, or the Origin's host isn't this one."""
    from urllib.parse import urlsplit

    headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
    if headers.get("sec-fetch-site") == "cross-site":
        return True
    origin = headers.get("origin")
    if origin is None:
        return False
    # A proxy may pass the public host on in X-Forwarded-Host; a cross-site page can't set that
    # header without a CORS preflight, which this site never grants.
    hosts = {headers.get("host", "").lower(), headers.get("x-forwarded-host", "").split(",")[0].strip().lower()}
    return urlsplit(origin).netloc.lower() not in hosts - {""}


def parse_path_riot_id(text: str) -> RiotId:
    """URL form ``Name-TAG`` (as op.gg uses); the tag is after the last hyphen."""
    name, sep, tag = text.rpartition("-")
    if not sep or not name.strip() or not tag.strip():
        raise HTTPException(400, f"expected Name-TAG in the URL, got {text!r}")
    return RiotId(name.strip(), tag.strip())


class Services:
    """Everything a request handler needs, shared across requests."""

    def __init__(self, settings: Settings, pool: ConnectionPool, api: RiotApi | None,
                 coach: Coach | None, jobs: JobQueue) -> None:
        self.settings, self.pool, self.api, self.coach, self.jobs = settings, pool, api, coach, jobs

    def require_api(self) -> RiotApi:
        if self.api is None:
            raise HTTPException(503, "Riot API key not configured on the server")
        return self.api


def create_app(
    settings: Settings | None = None,
    *,
    api: RiotApi | None = None,
    coach: Coach | None = None,
    pool: ConnectionPool | None = None,
    jobs: JobQueue | None = None,
    gamedata=None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    if api is None and settings.riot_api_key:
        # One client for the whole server: every user's requests share one rate limiter,
        # which is what keeps the key under Riot's limits.
        api = RiotApi(RiotClient(settings.riot_api_key))
    if coach is None and settings.anthropic_api_key:
        coach = Coach(settings.coach_model, api_key=settings.anthropic_api_key,
                      effort=settings.coach_effort, thinking=settings.coach_thinking)
    from pathlib import Path

    advisor = None
    if any(Path(settings.models_dir).glob("*.joblib")):
        from riftwatch.ml.advisor import Advisor

        advisor = Advisor(Path(settings.models_dir))
    from riftwatch.winprob import model as winprob

    win_model = winprob.load(settings.models_dir)         # None until `riftwatch winprob train`
    from riftwatch.coach import swing_evidence

    swing_evidence.use(win_model, settings.models_dir)    # Swing as coaching evidence
    brain = None
    if (Path(settings.models_dir) / "brain" / "CURRENT").exists():
        from riftwatch.brain import registry

        brain = registry.load(settings.models_dir)
    owns_pool = pool is None
    pool = pool or ConnectionPool(
        settings.database_url, min_size=1, max_size=8, open=False,
        kwargs={"autocommit": True, "connect_timeout": 5},
    )
    services = Services(settings, pool, api, coach, jobs or JobQueue(pool))
    rate_limits = limits.parse_limits(settings.rate_limits)

    def sync_job(params: dict[str, Any], progress) -> dict[str, Any]:
        """Runs in whichever server process claims the job, so it rebuilds what it needs
        from its parameters. A player looked up under the wrong region isn't synced there:
        the result says where they play, and the page goes there."""
        riot = services.require_api()
        rid = RiotId(params["game_name"], params["tag_line"])
        account = riot.account_by_riot_id(params["platform"], rid)
        if account is None:
            raise NotFound(f"no account {rid} -- check the name, the #TAG and the region")
        actual = riot.active_platform(account["puuid"])
        if actual and actual != params["platform"]:
            from riftwatch.web.site import PLATFORM_REGION
            from riftwatch.web.views import path_id

            region = PLATFORM_REGION.get(actual, actual)
            progress(f"{rid} plays on {region.upper()}")
            name = account.get("gameName") or rid.game_name
            tag = account.get("tagLine") or rid.tag_line
            return {"redirect": f"/players/{region}/{path_id(name, tag)}"}
        with pool.connection() as conn:
            result = Ingestor(conn, riot).sync(rid, params["platform"], count=params["count"],
                                               progress=progress)
            for match_id in result.new_matches:
                game = feature_store.load(conn, match_id)
                if game is not None:
                    feature_store.save(conn, game)
            if win_model is not None and result.new_matches:
                from riftwatch.web.gamedata import shared as shared_gamedata
                from riftwatch.winprob import swing

                gd = gamedata or shared_gamedata()
                swing.for_matches(conn, win_model, list(result.new_matches), lambda c: gd.champion(c).name)
            progress(f"analysed {len(result.new_matches)} new game(s)")
            return {"riot_id": result.riot_id, "new_matches": len(result.new_matches),
                    "already_cached": result.already_cached, "failed": len(result.failed)}

    services.jobs.register("sync", sync_job)

    names = None

    def scout_job(params: dict[str, Any], progress) -> dict[str, Any]:
        nonlocal names
        from riftwatch.riot.ddragon import ChampionNames, DataDragon
        from riftwatch.scout import scout

        names = names or ChampionNames(DataDragon())
        with pool.connection() as conn:
            report = scout(conn, services.require_api(),
                           RiotId(params["game_name"], params["tag_line"]), params["platform"],
                           names=names, progress=progress)
        return report.to_json()

    services.jobs.register("scout", scout_job)

    def warm_baselines() -> None:
        try:
            from riftwatch.baselines import build as baseline_build

            with pool.connection() as conn:
                baseline_build.warm(conn)
        except Exception:   # a cold cache is only slower, never wrong
            pass
        try:
            # Games stored before match-history rows existed (a no-op once they're filled).
            from riftwatch.stats import extract

            with pool.connection() as conn:
                extract.backfill(conn)
        except Exception:
            pass
        try:
            # Rank-and-role percentiles behind the match notes (web.insights).
            from riftwatch.web import insights

            with pool.connection() as conn:
                insights.baselines(conn)
        except Exception:
            pass
        try:
            # Objective win rates read every stored game's JSON (seconds): build them now.
            from riftwatch.stats import games as game_stats

            with pool.connection() as conn:
                game_stats.objectives(conn)
        except Exception:
            pass

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if owns_pool:
            pool.open()
        # In the background: the server answers at once, and the first player page finds the
        # shared baselines already in memory.
        import threading

        threading.Thread(target=warm_baselines, name="warm-baselines", daemon=True).start()
        stop = threading.Event()
        if owns_pool:                          # a real server, not a test with its own pool
            from riftwatch.stats.champions import CACHE_S

            from riftwatch.web.gamedata import REFRESH_SECONDS

            def follow_patches() -> None:
                # Startup loads the manifest immediately. Later checks never block requests.
                while not stop.wait(REFRESH_SECONDS):
                    try:
                        app.state.update_patch()
                    except Exception:
                        import logging
                        logging.getLogger(__name__).exception("Patch check failed")

            threading.Thread(target=follow_patches, name="patch-updates", daemon=True).start()

            def keep_tiers_warm() -> None:
                while not stop.is_set():
                    try:
                        app.state.warm_tiers()
                    except Exception:          # a cold board is only slower
                        pass
                    stop.wait(CACHE_S - 60)

            threading.Thread(target=keep_tiers_warm, name="warm-tiers", daemon=True).start()
        services.jobs.start()
        if owns_pool:
            _workspace_status("Application startup completed")
            from riftwatch.web import collection
            collection.start(settings, api, stop)
            from riftwatch.web.coverage import workspace_check
            threading.Thread(target=workspace_check, args=(pool,), name="workspace-coverage",
                             daemon=True).start()
        yield
        if owns_pool:
            _workspace_status("Application shutting down")
        stop.set()
        services.jobs.shutdown()
        if owns_pool:
            pool.close()

    # Every handler declares its return type, so FastAPI serializes straight to JSON bytes;
    # no custom response class needed.
    app = FastAPI(title="RiftWatch", version=__version__, lifespan=lifespan,
                  docs_url="/api/docs", redoc_url=None, openapi_url="/api/openapi.json")
    app.state.services = services
    # Pages carry their CSS and JavaScript inline; compressed they are a fraction of the size.
    # Starlette never compresses text/event-stream, so streamed coaching still streams.
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    app.add_middleware(SecurityHeaders)

    # -- errors -> HTTP ---------------------------------------------------------------------

    def error(status: int):
        async def handler(_request: Request, exc: Exception) -> JSONResponse:
            return JSONResponse({"error": str(exc)}, status_code=status)
        return handler

    app.add_exception_handler(UnknownRegion, error(400))
    app.add_exception_handler(NotFound, error(404))
    app.add_exception_handler(ReportError, error(404))
    app.add_exception_handler(ConfigError, error(503))
    app.add_exception_handler(RiotApiError, error(502))
    app.add_exception_handler(CoachError, error(502))

    # -- helpers ----------------------------------------------------------------------------

    def visitor(request: Request) -> str:
        # Behind a proxy, uvicorn's --proxy-headers (with FORWARDED_ALLOW_IPS set to the
        # proxy) puts the real client address here.
        return request.client.host if request.client else "anonymous"

    def limit(request: Request, action: str) -> None:
        """429 with Retry-After once a visitor has used up this action for the hour."""
        with pool.connection() as conn:
            retry = limits.hit(conn, f"{action}:{visitor(request)}", rate_limits[action])
        if retry is not None:
            raise HTTPException(429, f"too many {action} requests; try again in "
                                     f"{int(retry // 60) + 1} min",
                                headers={"Retry-After": str(int(retry))})

    def require_coach_budget() -> None:
        with pool.connection() as conn:
            spent = limits.coach_spend_today(conn)
        if spent >= settings.coach_daily_budget_usd:
            raise HTTPException(503, "AI coaching has reached today's budget; "
                                     "it comes back at midnight UTC")

    def account_or_404(conn, region: str, riot_id: str) -> dict[str, Any]:
        platform = platform_for(region)
        rid = parse_path_riot_id(riot_id)
        account = repo.find_account(conn, rid.game_name, rid.tag_line)
        if account is None or account["platform"] != platform:
            raise HTTPException(404, f"{rid} ({platform}) isn't synced yet -- "
                                     f"POST /api/players/{region}/{riot_id}/sync")
        return account

    def match_rows(conn, puuid: str, limit: int, offset: int) -> list[dict[str, Any]]:
        rows = conn.execute(
            """
            SELECT m.match_id, m.game_start, m.duration_s, m.patch, m.queue_id,
                   s.champion_name, s.role, p.win, p.kills, p.deaths, p.assists,
                   (s.metrics->>'cs_per_min')::float, (s.metrics->>'kill_participation')::float
              FROM match_participants p
              JOIN matches m USING (match_id)
              LEFT JOIN participant_game_summary s USING (match_id, participant_id)
             WHERE p.puuid = %s AND m.queue_id = ANY(%s)
             ORDER BY m.game_start DESC
             LIMIT %s OFFSET %s
            """,
            (puuid, list(SUPPORTED_QUEUES), limit, offset),
        ).fetchall()
        return [{
            "match_id": r[0], "game_start": r[1].isoformat(), "duration_s": r[2], "patch": r[3],
            "queue_id": r[4], "mode": QUEUE_NAMES.get(r[4], "Other"), "champion": r[5], "role": r[6], "win": r[7],
            "kills": r[8], "deaths": r[9], "assists": r[10],
            "cs_per_min": round(r[11], 2) if r[11] is not None else None,
            "kill_participation": round(r[12], 3) if r[12] is not None else None,
            "analysed": r[5] is not None,
        } for r in rows]

    # -- routes -----------------------------------------------------------------------------

    @app.get("/api/live", include_in_schema=False)
    async def live() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        check_database(pool)
        return {"ok": True, "version": __version__, "riot_api": api is not None,
                "llm_coach": coach is not None}

    def player_data(conn, account: dict[str, Any]) -> dict[str, Any]:
        puuid = account["puuid"]
        total = conn.execute(
            """SELECT count(*) FROM match_participants p JOIN matches m USING (match_id)
                WHERE p.puuid = %s AND m.queue_id = ANY(%s)""", (puuid, list(SUPPORTED_QUEUES)),
        ).fetchone()[0]
        return {
            "riot_id": f"{account['game_name']}#{account['tag_line']}",
            "platform": account["platform"],
            "rank": serialize.rank_json(repo.latest_rank(conn, puuid)),
            "games_cached": total,
            "recent": match_rows(conn, puuid, 20, 0),
        }

    @app.get("/api/players/{region}/{riot_id}")
    def player(region: str, riot_id: str) -> dict[str, Any]:
        with pool.connection() as conn:
            return player_data(conn, account_or_404(conn, region, riot_id))

    @app.get("/api/players/{region}/{riot_id}/matches")
    def matches(region: str, riot_id: str, limit: int = Query(20, ge=1, le=100),
                offset: int = Query(0, ge=0)) -> dict[str, Any]:
        with pool.connection() as conn:
            account = account_or_404(conn, region, riot_id)
            return {"matches": match_rows(conn, account["puuid"], limit, offset),
                    "limit": limit, "offset": offset}

    @app.post("/api/players/{region}/{riot_id}/sync", status_code=202)
    def sync(request: Request, region: str, riot_id: str,
             count: int = Query(20, ge=1, le=100)) -> dict[str, Any]:
        platform = platform_for(region)
        rid = parse_path_riot_id(riot_id)
        services.require_api()
        limit(request, "sync")
        key = f"sync:{platform}:{rid.game_name.lower()}#{rid.tag_line.lower()}"
        owner = visitor(request)
        job, created = services.jobs.submit(
            key, "sync", {"platform": platform, "game_name": rid.game_name,
                          "tag_line": rid.tag_line, "count": count}, owner=owner)
        return {"job": job.to_json(), "created": created}

    @app.post("/api/scout/{region}/{riot_id}", status_code=202)
    def scout(request: Request, region: str, riot_id: str) -> dict[str, Any]:
        """Scout the player's live game as a background job; the job's result is the report."""
        platform = platform_for(region)
        rid = parse_path_riot_id(riot_id)
        services.require_api()
        limit(request, "scout")
        key = f"scout:{platform}:{rid.game_name.lower()}#{rid.tag_line.lower()}"
        owner = visitor(request)
        job, created = services.jobs.submit(
            key, "scout", {"platform": platform, "game_name": rid.game_name,
                           "tag_line": rid.tag_line}, owner=owner)
        return {"job": job.to_json(), "created": created}

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str) -> dict[str, Any]:
        job = services.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        return job.to_json()

    def review(region: str, riot_id: str, match_id: str, generate: bool) -> dict[str, Any]:
        with pool.connection() as conn:
            account = account_or_404(conn, region, riot_id)
            result = game_report(conn, account["puuid"], match_id, coach=coach,
                                 generate=generate, advisor=advisor,
                                 brain=brain)
            return serialize.game_review(result)

    @app.get("/api/players/{region}/{riot_id}/matches/{match_id}")
    def match_review(region: str, riot_id: str, match_id: str) -> dict[str, Any]:
        """Scores, curves, deaths and evidence. Coaching only if it's already cached;
        ``coach.pending`` says when the LLM coach could be generated with a POST."""
        return review(region, riot_id, match_id, generate=False)

    @app.post("/api/players/{region}/{riot_id}/matches/{match_id}/coach")
    def match_coach(request: Request, region: str, riot_id: str, match_id: str) -> dict[str, Any]:
        if coach is None:
            raise HTTPException(503, "LLM coach not configured on the server")
        limit(request, "coach")
        require_coach_budget()
        return review(region, riot_id, match_id, generate=True)

    @app.post("/api/players/{region}/{riot_id}/matches/{match_id}/coach/stream")
    def match_coach_stream(request: Request, region: str, riot_id: str,
                           match_id: str) -> StreamingResponse:
        """Coaching as server-sent events: each point once it is complete and grounded, then
        the validated final answer. A POST, because generating coaching costs money."""
        if coach is None:
            raise HTTPException(503, "LLM coach not configured on the server")
        limit(request, "coach")
        require_coach_budget()
        with pool.connection() as conn:     # fail fast (404s) before the stream starts
            account = account_or_404(conn, region, riot_id)

        def events():
            try:
                with pool.connection() as conn:
                    result = game_report(conn, account["puuid"], match_id, coach=coach,
                                         generate=False, advisor=advisor,
                                         brain=brain)
                    for event in stream_coaching(conn, result, coach, "this single game"):
                        yield f"data: {json.dumps(event)}\n\n"
            except (CoachError, ReportError) as exc:
                yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store"})

    def recent(region: str, riot_id: str, games: int, generate: bool) -> dict[str, Any]:
        with pool.connection() as conn:
            account = account_or_404(conn, region, riot_id)
            result = recent_report(conn, account["puuid"], games=games, coach=coach,
                                   generate=generate)
            return serialize.recent_review(result)

    @app.get("/api/players/{region}/{riot_id}/champions")
    def champions(region: str, riot_id: str,
                  games: int = Query(100, ge=5, le=300)) -> dict[str, Any]:
        with pool.connection() as conn:
            account = account_or_404(conn, region, riot_id)
            return serialize.pool_json(champion_pool(conn, account["puuid"], games=games))

    @app.get("/api/players/{region}/{riot_id}/progress")
    def progress(region: str, riot_id: str,
                 weeks: int = Query(12, ge=1, le=52)) -> dict[str, Any]:
        with pool.connection() as conn:
            account = account_or_404(conn, region, riot_id)
            return serialize.progress_json(progress_report(conn, account["puuid"], weeks=weeks))

    @app.get("/api/players/{region}/{riot_id}/sessions")
    def sessions(region: str, riot_id: str,
                 games: int = Query(200, ge=20, le=500)) -> dict[str, Any]:
        with pool.connection() as conn:
            account = account_or_404(conn, region, riot_id)
            return serialize.sessions_json(sessions_report(conn, account["puuid"], games=games))

    @app.get("/api/players/{region}/{riot_id}/recent")
    def recent_review(region: str, riot_id: str,
                      games: int = Query(20, ge=5, le=50)) -> dict[str, Any]:
        return recent(region, riot_id, games, generate=False)

    @app.post("/api/players/{region}/{riot_id}/recent/coach")
    def recent_coach(request: Request, region: str, riot_id: str,
                     games: int = Query(20, ge=5, le=50)) -> dict[str, Any]:
        if coach is None:
            raise HTTPException(503, "LLM coach not configured on the server")
        limit(request, "coach")
        require_coach_budget()
        return recent(region, riot_id, games, generate=True)

    @app.post("/api/players/{region}/{riot_id}/recent/coach/stream")
    def recent_coach_stream(request: Request, region: str, riot_id: str,
                            games: int = Query(20, ge=5, le=50)) -> StreamingResponse:
        """Recent-games coaching as server-sent events, like the single-game stream."""
        if coach is None:
            raise HTTPException(503, "LLM coach not configured on the server")
        limit(request, "coach")
        require_coach_budget()
        with pool.connection() as conn:     # fail fast (404s) before the stream starts
            account = account_or_404(conn, region, riot_id)

        def events():
            try:
                with pool.connection() as conn:
                    result = recent_report(conn, account["puuid"], games=games, coach=coach,
                                           generate=False)
                    for event in stream_coaching(conn, result, coach, "their recent games"):
                        yield f"data: {json.dumps(event)}\n\n"
            except (CoachError, ReportError) as exc:
                yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store"})

    @app.get("/players/{region}/{riot_id}/matches/{match_id}", response_class=HTMLResponse)
    def match_page(region: str, riot_id: str, match_id: str) -> HTMLResponse:
        with pool.connection() as conn:
            account = account_or_404(conn, region, riot_id)
            result = game_report(conn, account["puuid"], match_id, coach=coach, generate=False,
                                 advisor=advisor, brain=brain)
        coach_url = (f"/api/players/{region}/{riot_id}/matches/{match_id}/coach/stream"
                     if coach is not None else None)
        links = [("RiftWatch", "/"),
                 (f"{account['game_name']}#{account['tag_line']}", f"/players/{region}/{riot_id}")]
        return HTMLResponse(app.state.site_chrome(game_html(result, coach_url=coach_url, links=links),
                                                  region.lower()))

    def guard(request: Request, action: str) -> None:
        limit(request, action)
        require_coach_budget()

    site.register(app, services, coach=coach, advisor=advisor, brain=brain, gd=gamedata,
                  guard=guard, win_model=win_model)

    return app


def __getattr__(name: str):
    # `uvicorn riftwatch.web.app:app` builds the app on first access, so importing this
    # module (tests, tools) never connects to anything.
    if name == "app":
        from dotenv import load_dotenv

        load_dotenv()
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
