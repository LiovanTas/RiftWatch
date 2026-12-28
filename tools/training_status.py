"""Local-only training dashboard and snapshots of the five decision models."""
import argparse
from datetime import datetime, timezone
from html import escape
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import webbrowser

from riftwatch.web.model_report import ROLES, installed

OUT = Path("out")
WORKER = OUT / "decision-worker"
BACKUPS = OUT / "decision-backups"


def read(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data,dict) else {}
    except (ValueError,OSError):
        return {}


def snapshot(models):
    files = [models/f"{role}.{ext}" for role in ROLES for ext in ("joblib","metrics.json")]
    if not all(p.is_file() for p in files):
        raise ValueError("A full snapshot needs all five installed model and metric pairs.")
    BACKUPS.mkdir(parents=True,exist_ok=True)
    destination = BACKUPS / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    with tempfile.TemporaryDirectory(dir=BACKUPS) as folder:
        stage = Path(folder)/"models"
        stage.mkdir()
        for p in files:
            shutil.copy2(p,stage/p.name)
        stage.rename(destination)
    return destination


def restore(models, version):
    if not re.fullmatch(r"\d{8}-\d{6}-\d{6}",version):
        raise ValueError("Invalid backup name")
    source = BACKUPS/version
    if len(installed(source)) != len(ROLES):
        raise ValueError("Missing or incomplete snapshot")
    before = snapshot(models)
    print("Pre-restore copy:", before, flush=True)
    with tempfile.TemporaryDirectory(dir=models) as folder:
        stage = Path(folder)
        for p in before.iterdir():
            shutil.copy2(source/p.name,stage/p.name)
        changed = []
        try:
            for p in list(stage.iterdir()):
                os.replace(p, models/p.name)
                changed.append(p.name)
        except OSError:
            for name in changed:
                shutil.copy2(before/name,models/name)
            raise


def collection(log):
    if not log.exists():
        return "No collection log yet", ""
    with log.open("rb") as f:
        f.seek(max(0,log.stat().st_size-512000))
        data = f.read().decode("utf8",errors="ignore")
    hits = re.findall(r"([0-9,]+)/200,000 ranked timelines|([0-9,]+) ranked timelines stored",data)
    count = "".join(hits[-1]) if hits else "Unknown"
    # A successful download supersedes warnings from an earlier credential.
    last_ok=max(data.rfind("Starting RiftWatch collection"), data.rfind(" new games ("))
    tail=data[max(0,last_ok):]
    warning = ""
    if "RiotAuthError" in tail or "Riot key rejected" in tail:
        warning = "Riot rejected the API key. Update .env and restart collection."
    elif "Batch failed" in tail or "Collection paused" in tail:
        warning = "Check the last collection error."
    return count, warning


def coverage(database):
    """Only aggregate data leaves the read-only transaction."""
    import psycopg
    try:
        with psycopg.connect(database, connect_timeout=3) as conn:
            conn.execute("SET TRANSACTION READ ONLY")
            conn.execute("SET LOCAL statement_timeout = '8s'")
            total, size = conn.execute("""
                SELECT count(*), pg_database_size(current_database())
                FROM matches JOIN match_timelines USING(match_id) WHERE queue_id=420
            """).fetchone()
            last = conn.execute("""SELECT patch FROM matches JOIN match_timelines USING(match_id)
                    WHERE queue_id=420 AND patch IS NOT NULL AND game_start IS NOT NULL
                    ORDER BY game_start DESC LIMIT 1""").fetchone()
            if not last:
                return dict(total=total, size=size)
            regions = conn.execute("""SELECT split_part(m.match_id,'_',1), count(*)
                FROM matches m JOIN match_timelines USING(match_id)
                WHERE m.queue_id=420 AND m.patch=%s GROUP BY 1 ORDER BY 2 DESC""",last).fetchall()
            counts = conn.execute("""
                WITH lanes AS (
                    SELECT b.match_id,b.position,
                           min(b.champion_id) AS first_id,max(b.champion_id) AS second_id
                    FROM matches m JOIN match_timelines t USING(match_id)
                    JOIN participant_builds b USING(match_id)
                    WHERE m.queue_id=420 AND m.patch=%s AND NOT b.remake
                      AND b.position IN ('TOP','JUNGLE','MIDDLE','BOTTOM','UTILITY')
                    GROUP BY 1,2 HAVING count(*)=2 AND count(DISTINCT b.team_id)=2
                ), pairs AS (
                    SELECT position,first_id,second_id,count(*) AS n FROM lanes GROUP BY 1,2,3
                ), champs AS (
                    SELECT position,cid,sum(n) AS n FROM pairs
                    CROSS JOIN LATERAL (VALUES (first_id),(second_id)) AS c(cid) GROUP BY 1,2
                )
                SELECT position, count(*), count(*) FILTER (WHERE n>=30),
                  (SELECT count(*) FROM champs c WHERE c.position=p.position),
                  (SELECT count(*) FROM champs c WHERE c.position=p.position AND c.n>=150)
                FROM pairs p GROUP BY 1 ORDER BY 1""",last).fetchall()
            return dict(total=total, size=size, patch=last[0], regions=regions, counts=counts)
    except psycopg.Error:
        return None


def collection_state(log, now):
    if not log.exists():
        return "No collection log yet"
    age=now-log.stat().st_mtime
    if age<0:
        return "Check the system clock"
    if age<600:
        return "Recent log activity"
    return f"No log updates for {int(age//60):,} minutes. Collection may be paused."


def collector_summary(folder, log, now):
    """Prefer a fresh heartbeat. An old authentication error can outlive a recovery."""
    count,warning=collection(log)
    state=collection_state(log,now)
    report=read(folder/"collection-status.json")
    try:
        stamp=datetime.fromisoformat(report["utc"]).timestamp()
    except (KeyError,ValueError,TypeError):
        return count,state,warning
    if type(report.get("total")) is int and report["total"]>=0:
        if not log.exists() or stamp>=log.stat().st_mtime or (
                count.replace(",","").isdigit() and report["total"]>int(count.replace(",",""))):
            count=f"{report['total']:,}"
    if not 0<=now-stamp<=90:
        return count,state,warning
    active=report.get("state")
    if active=="waiting for saved key":
        return count,"Waiting for a saved Riot key","Riot key missing or rejected. Save RIOT_API_KEY in .env. Checks run every 15 seconds."
    if active=="extracting features" and all(type(report.get(k)) is int for k in ("processed","queued")):
        return count,f"Processing timelines ({report['processed']:,}/{report['queued']:,})",""
    if active=="collecting" and type(report.get("added")) is int:
        return count,f"Collecting ranked games (+{report['added']:,} saved this batch)",""
    if active in ("collecting","extracting features","target reached","low disk space","retrying"):
        return count,active.capitalize(),""
    return count,state,warning


def validation_panel(folder):
    draft=read(folder/"draft-holdout.json")
    pilot=read(folder/"action-pilot.json")
    panels=[]
    if draft.get("roles"):
        rows=[]
        for role,r in draft["roles"].items():
            if r.get("eligible") and r.get("base") is not None and r.get("adjusted") is not None:
                rows.append(f"<tr><th>{escape(role)}</th><td>{r['eligible']:,}</td>"
                            f"<td>{r['base']:.5f}</td><td>{r['adjusted']:.5f}</td></tr>")
        if rows:
            panels.append(f"<h2>Draft test on patch {escape(str(draft.get('test','')))}</h2>"
                          "<p>Lower Brier scores mean smaller probability errors. Both columns use the same games.</p>"
                          "<section><table><thead><tr><th>Role</th><th>Games</th><th>Champion alone</th>"
                          "<th>With matchup</th></tr></thead><tbody>"+''.join(rows)+"</tbody></table></section>")
    if pilot.get("status")=="finished":
        rows=[]
        for role,r in pilot["roles"].items():
            name=escape(role)
            if "adjusted" not in r:
                rows.append(f'<tr><th>{name}</th><td colspan="3">Insufficient coverage</td></tr>')
                continue
            a,b=r["baseline"],r["adjusted"]
            rows.append(f"<tr><th>{name}</th><td>{r['games']:,}</td>"
                        f"<td>{a['macro']:.3f} &rarr; {b['macro']:.3f}</td>"
                        f"<td>{a['accuracy']:.1%} &rarr; {b['accuracy']:.1%}</td></tr>")
        panels.append("<h2>Action ranking experiment</h2><p>Baseline to adjusted ranking. Macro F1 gives each "
                      "action equal weight. This pilot does not change the installed model.</p>"
                      "<section><table><thead><tr><th>Role</th><th>Test games</th><th>Macro F1</th>"
                      "<th>Accuracy</th></tr></thead><tbody>"+''.join(rows)+"</tbody></table></section>")
        calibration=[]
        for role,r in pilot["roles"].items():
            c=r.get("calibration")
            if not c:
                continue
            calibration.append(f"<tr><th>{escape(role)}</th><td>{c['temperature']:.2f}</td>"
                               f"<td>{c['raw']:.4f} &rarr; {c['scaled']:.4f}</td>"
                               f"<td>{c['gap_before']:.1%} &rarr; {c['gap_after']:.1%}</td></tr>")
        if calibration:
            panels.append("<h2>Probability calibration</h2><p>Temperature adjusts confidence without changing the top action. "
                          "Lower log loss and smaller confidence gaps are better. Loss gives each game equal weight. "
                          "The gap compares confidence with accuracy across ten bins of decisions.</p>"
                          "<section><table><thead><tr><th>Role</th><th>Temperature</th><th>Log loss</th>"
                          "<th>Confidence gap</th></tr></thead><tbody>"+''.join(calibration)+"</tbody></table></section>")
    policy=[]
    for role in ROLES:
        result=read(folder/f"policy-{role}.json")
        if "signal" not in result:
            continue
        interval=result.get("approximate_interval")
        limits=f"{interval[0]:+.1f} to {interval[1]:+.1f}" if interval else "Unavailable"
        policy.append(f"<tr><th>{escape(role)}</th><td>{result['games']:,}</td>"
                      f"<td>{result['effective_games']:.1f}</td><td>{limits}</td>"
                      f"<td>{escape(result['signal'])}</td></tr>")
    if policy:
        panels.append("<h2>Early decisions in stored matches</h2>"
                      "<p>Estimated change in team gold over three minutes if 10% of choices shifted "
                      "toward the highest estimated return among sufficiently common actions. "
                      "The interval uses a 10% action probability threshold. The final column checks "
                      "whether the direction holds at 5%, 10%, 15% and 20%.</p>"
                      "<section><table><thead><tr><th>Role</th><th>Test games</th><th>Effective games</th>"
                      "<th>Approx. 95% interval (gold)</th><th>Across thresholds</th></tr></thead>"
                      "<tbody>"+''.join(policy)+"</tbody></table></section>"
                      "<p>Effective games reflects how evenly the evidence is spread across matches. "
                      "Below 50, estimates are withheld. Observational results cannot establish "
                      "what a different choice would have caused.</p>")
    return "".join(panels)


def dashboard(models, snapshot=None):
    log = OUT/"ranked-collection.log"
    workspace = Path(__file__).resolve().parents[1]/"out"
    # Only combine a local launcher heartbeat with its corresponding checkout.
    if OUT.resolve() != (Path.home()/"riftwatch/out").resolve():
        workspace = OUT
    count,state,warning=collector_summary(workspace,log,datetime.now(timezone.utc).timestamp())
    stamp = datetime.fromtimestamp(log.stat().st_mtime).strftime("%b %d, %H:%M") if log.exists() else "unknown"
    status = read(WORKER/"status.json")
    version = read(WORKER/"latest.json").get("version","")
    report = read(WORKER/version/"report.json") if re.fullmatch(r"\d{8}-\d{6}",str(version)) else {}
    active = {r["role"]: r for r in installed(models)}
    def safe(x):
        return escape(str(x))
    def pct(x):
        return f"{x*100:.1f}%" if isinstance(x,(float,int)) else "Pending"
    free = shutil.disk_usage(OUT if OUT.exists() else Path.cwd()).free / 1024**3
    stats = f"<p>Project drive free space &middot; {free:.1f} GiB</p>"
    if free < 20:
        stats += "<strong>Low disk space. The collector pauses below 20 GiB.</strong>"
    if snapshot:
        count = f"{snapshot['total']:,}"
        stats += f"<p>Database size &middot; {snapshot['size']/1024**3:.2f} GiB</p>"
        if snapshot.get("patch"):
            stats += f"<h2>Latest stored patch {safe(snapshot['patch'])}</h2>"
            stats += "<p>" + " &middot; ".join(f"{safe(k)} {n:,}" for k,n in snapshot['regions']) + "</p>"
            stats += "<section><table><tr><th>Lane</th><th>Champions with 150+ games</th><th>Pairs with 30+ games</th></tr>"
            for lane,pairs,enough,champs,ready in snapshot["counts"]:
                stats += f"<tr><th>{safe(ROLES.get(lane,lane))}</th><td>{ready}/{champs}</td><td>{enough}/{pairs}</td></tr>"
            stats += "</table></section><p>Observed champions and opposing pairs in ranked solo games with two valid lane opponents. These are coverage thresholds only.</p>"
    else:
        stats += "<p>Database coverage unavailable. Count from the collection log.</p>"
    n = int(count.replace(",","")) if count.replace(",","").isdigit() else None
    if n is not None:
        milestones = [(75000,"role models"),(100000,"rank benchmarks"),(150000,"champion models"),
                      (200000,"full evaluation"),(500000,"matchups and synergy"),(1000000,"patch history")]
        next_goal = next(((goal,name) for goal,name in milestones if n<goal),None)
        if next_goal:
            stats += f"<p>Next review at {next_goal[0]:,} games &middot; {next_goal[1]} &middot; {next_goal[0]-n:,} to go</p>"
    rows, analyses = [], []
    for role,label in ROLES.items():
        r = report.get(role,{})
        decision = read(WORKER/version/f"{role}.metrics.json").get("decision", {}) if report else {}
        if r and not r.get("actions") and decision.get("per_class"):
            r = dict(r, actions=decision["per_class"], macro_f1=decision.get("macro_f1"))
        comparison = r.get("comparison", {})
        verdict = safe(comparison.get("status", "Pending"))
        if comparison.get("interval"):
            lo, hi = comparison["interval"]
            verdict += f" ({comparison['reduction']:+.4f}, 95% interval {lo:+.4f} to {hi:+.4f})"
        if r.get("actions"):
            paired = (f"Against {safe(r.get('previous') or 'first run')} on the same games &middot; {verdict}"
                      if comparison else "This worker version did not evaluate the previous candidate on the same games.")
            cells = "".join(f"<tr><th>{safe(action)}</th><td>{safe(item.get('examples','-'))}</td>"
                            f"<td>{safe(item.get('predictions','-'))}</td><td>{pct(item.get('precision'))}</td>"
                            f"<td>{pct(item.get('recall'))}</td></tr>" for action,item in r["actions"].items())
            analyses.append(f"<details><summary>{label} &middot; Macro F1 {pct(r.get('macro_f1'))}</summary>"
                            f"<p>{paired}</p>"
                            f"<p>By-minute baseline {pct(decision.get('baseline_by_minute_accuracy'))} &middot; "
                            f"Top two accuracy {pct(decision.get('top2_accuracy'))}</p>"
                            f"<section><table><thead><tr><th>Action</th><th>Actual</th><th>Predicted</th>"
                            f"<th>Precision</th><th>Recall</th></tr></thead><tbody>{cells}</tbody></table></section></details>")
        flags = [safe(p["patch"]) for p in r.get("patches",[]) if p.get("status")=="review"]
        drift = ", ".join(flags) or ("No flag" if any(p.get("reference") for p in r.get("patches",[])) else "Need more patches")
        live = active.get(label,{}).get("accuracy")
        rows.append(f"<tr><th>{label}</th><td>{pct(live/100 if live is not None else None)}</td>"
                    f"<td>{pct(r.get('accuracy'))}</td><td>{safe(r.get('test_games','-'))}</td><td>{drift}</td></tr>")
    q = read(WORKER/"quality.json")
    audit = ""
    if q:
        audit = (f"<h2>Last replay check</h2><p>{safe(q.get('checked'))} &middot; "
                 f"{safe(q.get('accepted'))} accepted, {safe(q.get('skipped'))} skipped</p>")
        for key in ("reasons", "regions", "patches"):
            if q.get(key):
                audit += "<p>" + key.title() + " &middot; " + ", ".join(
                    f"{safe(k)} ({safe(v)})" for k, v in q[key].items()) + "</p>"
    detail = " &middot; ".join(f"{k} {safe(status[k])}" for k in ("role","done","total","eligible","new","needed","error") if k in status)
    return f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>RiftWatch training</title><style>
body{{color:#f4f1ed;background:#191819;font:16px/1.5 system-ui;margin:5vh auto;max-width:850px;padding:0 20px}}
b{{font-size:36px}}p{{color:#c8c4bf}}strong{{color:#ffae79}}section{{overflow:auto}}table{{width:100%;border-collapse:collapse}}
td,th{{text-align:right;padding:12px 8px;border-bottom:1px solid #484443}}th:first-child{{text-align:left}}
</style><main><h1>RiftWatch training</h1><p>Local snapshot &middot; {datetime.now():%b %d, %H:%M}. Run the status shortcut again to refresh.</p>
<b>{safe(count)}</b> / 200,000 ranked timelines<p>{safe(state)} &middot; Last log entry {stamp}</p><strong>{warning}</strong>
{stats}{audit}<h2>{safe(status.get("status","Waiting for trainer"))}</h2><p>{detail} &middot; {safe(status.get('updated',''))}</p>
{validation_panel(workspace)}<h2>Decision models</h2><section><table><thead><tr><th>Role</th><th>Installed</th><th>Candidate</th><th>Test games</th><th>Patch alerts</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></section><p>Next-action accuracy. Test games refer to the candidate. Each version has its own test set, so these figures cannot establish which model is better.</p>
<h2>Candidate checks</h2><p>Positive loss reduction favours the new candidate. Each game counts once.
Intervals are approximate. Precision measures how often a prediction was right. Recall measures how many actual instances it caught.</p>
{''.join(analyses) or 'Waiting for a candidate with action counts.'}</main></html>"""


if __name__ == "__main__":
    from dotenv import load_dotenv
    from riftwatch.config import Settings
    load_dotenv(Path.cwd()/".env")
    models = Path(Settings.from_env().models_dir)
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--backup", action="store_true")
    group.add_argument("--restore")
    args = parser.parse_args()
    if args.backup:
        print("Saved", snapshot(models))
    elif args.restore:
        restore(models,args.restore)
        print("Restored. Restart the web server.")
    else:
        OUT.mkdir(exist_ok=True)
        path = OUT/"training-status.html"
        path.write_text(dashboard(models, coverage(Settings.from_env().database_url)),encoding="utf8")
        webbrowser.open(path.resolve().as_uri())
