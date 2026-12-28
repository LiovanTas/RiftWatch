"""Read-only check of the local workspace and its collection log."""
import json
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, ProxyHandler, HTTPRedirectHandler


class LocalOnly(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def probe(endpoint):
    start = time.monotonic()
    try:
        with build_opener(ProxyHandler({}), LocalOnly()).open(
                "http://127.0.0.1:8017/api/"+endpoint, timeout=5) as response:
            data = json.loads(response.read(4096))
            state = "ok" if isinstance(data,dict) and data.get("ok") is True else "invalid"
    except HTTPError as err:
        state = f"HTTP {err.code}"
    except (URLError, OSError, ValueError):
        state = "unreachable"
    return state, round((time.monotonic()-start)*1000)


def activity(log, now):
    try:
        age = now-log.stat().st_mtime
    except OSError:
        return "no log"
    if age<0:
        return "clock mismatch"
    return f"{'recent' if age<600 else 'stale'} log, {int(age//60)} minutes since update"


def main():
    ok = True
    for label, endpoint in (("Web process","live"),("Database readiness","health")):
        state, elapsed = probe(endpoint)
        print(label, state, elapsed, "ms")
        ok = ok and state=="ok"
    if __package__:
        from .training_status import collector_summary
    else:
        from training_status import collector_summary
    folder=Path(__file__).resolve().parents[1]/"out"
    log=Path.home()/"riftwatch/out/ranked-collection.log"
    count,state,warning=collector_summary(folder,log,time.time())
    print("Collection",count,state,warning)
    raise SystemExit(0 if ok else 1)


if __name__=="__main__":
    main()
