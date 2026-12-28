# RiftWatch

League of Legends coaching that doesn't make things up.

RiftWatch pulls your match timelines from the Riot API, measures how you played minute by
minute (CS, gold, XP and the gaps to your lane opponent, deaths, vision, objectives), and
compares every measurement with players **at your rank, in your role, on recent patches**.
Only those comparisons go to Claude, and its answer is checked number by number against
them before you see it.

It also ships a Windows watchdog for the game's black-screen hang: one hotkey kills the
frozen game and gives you your desktop back.

```
$ riftwatch coach "Liovan#G2EU" --last

Warwick jungle -- LOSS -- NA1_5649639519 (patch 16.19)

  vs Platinum jungle, same role, patches 16.17-16.19
  farming
   ! CS at 15 min                         72  [....................]   1st  (median 100, n=110)
   ! CS per minute                       4.5  [....................]   1st  (median 6.4, n=110)
  ...
  fighting
   + kill participation                  67%  [##################..]  89th  (median 50%, n=110)

COACH  [claude-sonnet-5-5/adaptive/low]
  1. Farm stayed far below your rank  (work on, farming)
     You had 72 CS at 15 minutes against a median of 100, and your CS per minute was 4.5
     against a median of 6.4. From minute 9 to minute 19 you stayed below the 25th
     percentile, ending at 87 CS.
     -> Between ganks, always go back to clear your camps rather than waiting around.
     evidence E2, E3, E10: ...
```

`--html report.html` writes the same review as a self-contained page with per-minute charts
of you against the comparison group, and `riftwatch serve` runs it as a website.

## Quick start

```bash
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"            # ".[web]" for just the website extras
copy .env.example .env          # add RIOT_API_KEY (and ANTHROPIC_API_KEY for the LLM coach)
docker compose up -d db
riftwatch db migrate
riftwatch doctor
```

Riot **development keys expire every 24 hours**; regenerate one at
<https://developer.riotgames.com> before each session.

Then:

```bash
riftwatch sync "Name#TAG"               # your newest 20 ranked games
riftwatch crawl --tiers GOLD,PLATINUM   # games from the ladder to compare against
riftwatch baselines                     # build the rank-matched comparisons
riftwatch coach "Name#TAG" --last --html last-game.html
```

## Commands

| Command | What it does |
|---|---|
| `lookup Name#TAG` | Resolves a Riot ID and shows its current rank |
| `sync Name#TAG` | Downloads the newest ranked and draft games, stopping at the first one already cached |
| `backfill Name#TAG --since 2026-01-01` | Downloads a whole match history; rerun the same command to resume |
| `crawl --tiers ...` | Samples recent ranked games from each tier's ladder for baselines |
| `baselines` | Rebuilds the per-tier, per-role, per-champion comparison tables |
| `features` | Extracts per-minute features from any cached games that still need it |
| `coach Name#TAG` | Coaching on the last 20 games; `--last` or `--match ID` for one game |
| `progress Name#TAG` | The player's games week by week against one fixed yardstick, with a trend and rank snapshots |
| `sessions Name#TAG` | Whether play changes late in a session or after losses, compared within the same session |
| `champions Name#TAG` | How the player performs on each champion and role over their last 100 games |
| `scout Name#TAG` | Rank, champion experience and recent form of all ten players in a live game |
| `eval-coach` | Runs the coach on a fixed sample of crawled games and measures grounding, faithfulness, cost and latency |
| `cache` | Cache size and hit rate |
| `watchdog` | Arms the black-screen kill switch (Windows); `--record` also records each game |
| `record` | Records games second by second from the game client; `--import` links recordings to matches |
| `winprob train` | Trains six versions of the win-probability model behind Swing, keeps the best on held-out games and compares them with a gold-only baseline; `--reuse` skips re-reading the games |
| `winprob cv` | 5-fold cross-validation grouped by game: versions, input sets and ways of calibrating, every game tested once (`cv.json`) |
| `winprob sanity` | How often the model says a kill, structure or objective lowered the taker's chance, on its test games (`sanity.json`) |
| `winprob backfill` | Works out Swing for every stored game that doesn't have it yet, then the choice values and norms |
| `winprob choices` | Rebuilds what each item, skill, rune and spell choice did beyond the game state, and the moment norms |
| `winprob validate` | Checks Swing repeats, predicts and doesn't hinge on its sharing rules or the model; fits the Swing rating (`validation.json`) |
| `serve` | Runs the website and JSON API on http://127.0.0.1:8000 |
| `doctor`, `db migrate`, `db status` | Setup checks and schema migrations |

`sync`, `backfill` and `coach` take `--queues` to choose modes: `solo`, `flex`, `draft`, comma-separated
(default all three). RiftWatch covers these modes only. Every game is compared with ranked solo/duo players
at the player's rank, since that's where the crawled baselines come from; a player with no solo/duo
rank is placed by their flex rank.

`coach` options: `--html FILE`, `--evidence` (print every fact the coach was given),
`--offline` (template coach, no LLM), `--tier gold` (compare against another tier),
`--refresh` (ignore the cached answer).

## How it works

```
Riot API -> rate limiter -> client -> Postgres cache -> features -> scores vs baselines -> evidence -> Claude -> grounding check -> report
```

**Riot API.** A token-bucket limiter per region and per endpoint learns the real limits from
response headers and adopts Riot's own request count when it's ahead of ours. Each token comes
back one full window after it was spent (a continuously refilling bucket would send ~199
requests in the first 120 s of a 100-per-120 s limit). 429s are waited out using `Retry-After`;
5xx and network errors back off with jitter. Downloads run on 8 threads behind the shared
limiter.

**Cache.** Finished matches never change, so a match or timeline is downloaded once and served
from Postgres forever. Ranks are stored as snapshots.

**Features.** Per player per minute: gold, XP, CS, damage, kills/deaths/assists, real wards
(Riot also logs mushrooms and hundreds of "UNDEFINED" wards for some champions), and the gap
to the lane opponent. Per game: about 40 metrics -- including when you finished your first and
second legendary items and boots, the share of the game you spent dead, and healing and
shielding on teammates -- plus every death with its time, map zone,
killer, helpers and gold state.

**Baselines.** `crawl` samples players from each tier's ladder and keeps only their games from
the last 14 days. Postgres computes n, mean, sd and the 10th-90th percentiles of every metric
per tier x role x champion, and per minute for each curve. Your own games are left out of the
yardstick. Lookups fall back from same champion to same role to the neighbouring tier.
Every stat also shows the Master+ median for the role and champion as a reference for where
high elo sits.

**Champion adjustment.** Few champions have enough games at any one rank for a baseline of
their own (on 16.19, 5-30 per rank below Master). So RiftWatch measures how far each champion
sits from its role in every tier, in standard deviations, pools that across tiers, and shifts
the role baseline at your tier by it. A Platinum Warwick is compared with Platinum junglers
moved to Warwick's slower clear and later first item. Effects within two standard errors of
zero are left out, and small samples are shrunk toward zero. A champion's own baseline takes
over at 200 games at your tier. Tested by predicting each champion's median at a tier from the
other tiers: error fell by a fifth overall, and about half for CS, gold, damage share and item
timings.

**Lane matchups.** Leads over your lane opponent are judged against the matchup. Each champion
gets a lane strength per role and metric: its average lead over whoever it laned against,
pooled over every tier and shrunk toward zero. Your lead is compared with the role baseline
shifted by your strength minus your opponent's, so going even in a lane that usually loses 200
XP by 15 minutes counts as winning it. On held-out games this explained twice as much of the
lead as your champion alone (CS lead at 10 minutes: 13% of the variance against 7%).
Averaging each exact champion pair on top added nothing at this sample size. The coach is
told who you laned against.

**Champion pool.** Each game is reduced to one number, the average "better than N%" across
its coachable stats. Games are then grouped by champion and role, with a standard error, so a
champion is only called stronger or weaker than the player's other picks in that role when
the gap is more than two standard errors and there are at least 5 games. The recent-games
coach gets a line for each champion played three or more times.

**Progress.** Every game of the last 12 weeks is scored against the player's *current* rank,
so weeks are comparable, then averaged per week and per area. A least-squares line through
the per-game numbers is called improving or declining only when its slope is more than two
standard errors from flat. Rank snapshots (one per sync; Riot keeps no LP history) are shown
alongside. Scored games are cached in memory per game, player, rank bucket and baseline
build, so the player page's three history views score each game once.

**Sessions.** Games are grouped into play sessions (an hour's break starts a new one), then
compared *within* a session: a session's fourth-and-later games against its first, and games
right after two or more losses against games right after a win, averaged over the sessions
that have both. Comparing all first games with all late games instead mixes in which days
had long sessions: on the author's games that pooled gap was 7 points, while the
within-session one was 2 ± 2 -- long sessions had simply become more common as form dipped.
A pattern needs 10 such sessions and a gap beyond two standard errors; then the coach gets it
as evidence, framed as an association to build a habit around, not a cause.

**Coach.** Scores become numbered evidence items. Claude (Sonnet 5.5) answers in a fixed JSON
schema, citing evidence ids. The grounding check rejects any number that isn't in the evidence
a point cites; Claude gets one retry with the exact violations, then failing points are
dropped. Finished answers are cached in Postgres, so a repeat view costs nothing.

## Coach evaluation

```bash
riftwatch eval-coach --games 20            # Sonnet 5.5, ~$0.30
riftwatch eval-coach --games 20 --offline  # the template coach, free
```

Samples crawled games round-robin over rank buckets and roles (seeded, so the same seed
gives the same games), builds each game's evidence, calls the coach directly without touching
the coaching cache, and checks the answers. The grounding check already guarantees every
delivered number is in the cited evidence. The eval also measures what it doesn't check: a
weakness point citing evidence marked as a strength, a point filed under a different area
than its evidence, numbers in advice, points that cite only the game summary, and whether
the three most severe weaknesses were addressed. Full per-game results go to `out/eval/`.

Sonnet 5.5 on 20 games across all eight rank buckets and five roles:

| | First run | After the fix below |
|---|---|---|
| First answer passes grounding | 85% | 95% |
| Games needing a retry | 15% | 5% |
| Points dropped | 1 of 96 | 0 of 100 |
| Strength/weakness mix-ups | 0 | 0 |
| Point filed under another area | 1% | 2% |
| Numbers in advice | 0 | 0 |
| Top-3 weaknesses addressed | 85% | 92% |
| Cost per game | $0.0152 | $0.0140 |
| Latency, median / 90th percentile | 8.1 s / 13.6 s | 8.3 s / 11.3 s |

Every first-run grounding failure was the model counting for itself ("6 deaths", "1 solo
death") from deaths listed one by one, a number the evidence never states. Adding one
evidence item with the death totals (early, while ahead, alone, and who got the most kills)
removed them. The one remaining failure cited a real number from the wrong evidence item.

## Measured on real data

All numbers from a Windows laptop with Postgres in Docker, a Riot development key, and the
author's Platinum II NA account.

| | |
|---|---|
| Sync 20 new games (43 requests) | 4.9 s, 0 rate-limited |
| Full-season backfill (515 games) | 20 min, 999 requests, 1 rate-limited and retried |
| Coach one game (Sonnet 5.5) | ~8 s, ~$0.012, 0 grounding retries in 13 calls |
| Coach a game again | 1.2 s, $0 (cached answer) |
| Report for 20 games, from cache | 47 ms |
| Report for one game, from cache | 10 ms |
| Save one game's features | 22 ms |

Things measurement changed along the way:

- A server's first player page took 4.3 s: every champion's baseline set re-read its whole
  role across all eight tiers (~5,000 rows, by a full-table scan) to compute the champion
  adjustment. Now the adjustment is computed once per baseline build and stored, role rows
  are shared and loaded at startup, the remaining reads are indexed and batched for all of a
  page's champions, and the first page takes 640 ms with identical results.
- The in-memory caches behind those numbers were measured too: 32 KB per scored game (up to
  20,000 of them) and 183 KB per baseline set (no limit), over 1.5 GB per server process at
  worst. Slotted score and baseline objects and a shared per-role index brought them to 23 KB
  and 79 KB, and least-recently-used limits (5,000 games, 1,000 sets) cap a process at about
  200 MB. Both caches are locked, since web requests run on several threads.
- `localhost` resolved to IPv6, which Docker Desktop on Windows forwards with a ~50 ms stall on
  mid-sized writes. Using `127.0.0.1` cut saving a game's features from 134 ms to 22 ms.
- Importing the Anthropic SDK took ~3 s; it now loads only when the LLM is actually called.
- Adaptive thinking at low effort beat both higher effort and no thinking on cost and speed.
  The 853-token system prompt clears Sonnet 5.5's 512-token caching minimum and is read from
  cache on every call. There is no per-game cache breakpoint: writing each game's evidence to
  cache only pays off above a ~28% retry rate, and retries measured 0 of 13.

## Website

`riftwatch serve` starts the site on http://localhost:8000: League match history and stats
with RiftWatch's coaching built in.

- **Search** any Riot ID in any region (or ALL, which finds the region itself), or a
  champion by name, from the home page or a command palette on every page (`/` or Ctrl+K). Autocomplete covers every player
  RiftWatch has seen, plus recent searches and favourites. A player RiftWatch hasn't seen yet
  loads on the spot: the page downloads their games from Riot and shows its progress.
- **Player file:** a stat band with ranked solo and flex, the last 20 games' win rate and
  streak, average KDA and most-played champion and role; a form strip of the last 20 results;
  a score-per-game chart; **where you die** (deaths and kills from the last 20 games on the
  minimap, drawn from the player's side, by game phase, with the share of deaths in each area);
  **rank progression** over 7, 30 or 90 days or the season, for
  solo and flex (see *Rank progression* below); **Patterns**, the strengths and problems that
  keep recurring (say, "bottom-20% farm for the rank in 13 of 19 games"); a **Focus** card for
  the most frequent problem, game by game against the rank's typical value with whether it's
  getting better; a **tilt check** (win rate by game number in a session and after two losses
  in a row, with a nudge to stop when the numbers say so); **season badges** (pentakill, comeback kid, hot streak, untouchable and more,
  each saying what earned it); season champion stats and duo partners. The side panel sits on
  the left. Each champion in the player's lists opens **their page on that champion**
  (`/players/<region>/<id>/champions/<champion>`): their season numbers beside other players'
  on the same champion and role at their rank and in Master+ (win rate, KDA, CS per minute
  and at 10 minutes, damage, gold, vision, kill participation, deaths, and when the first and
  second items are finished), their most-finished
  items and keystone beside the Master+ core and keystone, their record in every matchup
  with a Why?, and their recent games on it.
- **Match timeline,** filtered by queue and champion, and grouped by day with each day's record. Each game
  has a 0-10 performance score ring (KDA, kill share, damage, gold, farm and vision against
  the other nine players, with MVP/ACE), champion, spells, runes, KDA, CS, damage, vision,
  control wards, items, multikills, both team comps, and up to two notes on what went well
  and two on what didn't (see *Match insights* below). Expanding a game shows:
  - both teams' full scoreboards with damage, wards, gold, bans and objectives, and each
    team's damage profile (physical, magic and true damage shares, seconds of crowd control)
  - **Insights:** every strength and weakness with its evidence, and the gold, CS and XP lead
    over the lane opponent at 10 and 15 minutes
  - the player's item build by minute, skill order and rune page
  - a team gold graph; hovering shows each minute's exact gold for both teams, the player
    and their lane opponent
  - **Win chance:** blue's chance to win at every moment of the game, from the draft on (see
    *Win probability and Swing*), with the eight moments that moved it most numbered on the
    chart. Every player's **Swing** by team, split into draft, kills, deaths, objectives,
    structures, items and economy, with a running line for each. For the player: their Swing
    against their lane opponent, part by part; a summary of what their deaths cost (and what
    the enemy took while they were down); their biggest plays and costliest moments, each
    with a ± when it's worth 5 points or more (how far the model's ten networks disagree)
    and opening to *why*: the jump split among what changed (a player down, the bounty, the
    dragon), its leverage against a typical moment, and for a death who did the damage and of
    what kind, where, the timer and the gold held. Each finished item with what it did, what
    the model says the champion's other common items would have done at that moment, and
    what players on the champion got from each option at that slot beyond the game state;
    and the same for their first ability maxed, keystone and spells. The scoreboard gets a
    Swing column, each match card a Swing chip
  - **Timeline:** every kill, objective and tower in order, with the player's finished items
    and levels 6, 11 and 16, filterable to what involved them
  - **High Elo Comparison:** the game replayed minute by minute on the minimap (every
    champion, kills, objectives, Dragon and Baron when they're up), with a slider, play button
    and previous/next key moment. For every minute the models cover (2 to the end of the game)
    it shows what the player did beside how often Grandmaster and Challenger players chose
    each option in similar spots (the decision models in `ml/`, see *High-elo models*): your
    move as a solid arrow, the most common high-elo choice as a dashed one. Beside it: the
    game state (team gold lead, dragons, objective timers), the player's level, health,
    unspent gold and CS against their opponent, allies and enemies nearby on the replay, the
    facts of that moment that fit the high-elo choice, what happened that minute and over
    the next two, and how the team's gold lead moved. **Ask the coach** writes a short,
    grounded explanation of a key moment (`web/moments.py`, stored in `moment_notes`)
  - a link to RiftWatch's minute-by-minute analysis and AI coaching, and to the game's own
    shareable page (`/games/<match id>`, from that player's side with `?as=<region>/<id>`).
- **Last session:** the latest run of games (less than an hour apart): record, total Swing, the
  session's best play and costliest moment (linked to the game), and what deaths cost against
  the player's usual. The stat band shows the player's **Swing rating** with its margin, and the
  Champions tab a Swing column (per champion, against everyone on it in the same roles).
- **Where your Swing comes from:** the profile's last 20 games, each part of Swing against
  the average for the player's role, a game-by-game Swing strip, and the costly habits in
  their deaths (losing an objective before respawning, caught by three or more, dying with
  1,500+ gold, deep in enemy territory, long timers) measured per game against their role.
- **Tabs:** Champions (champions to try -- strong in the player's main role, barely played,
  and sharing a class with the champions they win on -- personal records with links to each
  game, their hardest and easiest matchups, and sortable season stats), AI Coach (coaching on recent games, weekly
  progress, sessions, champion pool) and Live game (scouting all ten players in a game in
  progress, with the likely lane opponent marked and a Why? for the player's champion against
  each enemy).
- **Keyboard:** in a match history, <kbd>j</kbd>/<kbd>k</kbd> move between games,
  <kbd>Enter</kbd> opens one, <kbd>g</kbd> goes to its page, <kbd>?</kbd> lists the shortcuts.
  The site has a web app manifest, so it can be installed from the browser.
- **Lobby lookup** (`/multi`): paste champ-select chat or a list of Riot IDs and see everyone
  at once: rank, last 20 games, KDA, main role, form and top champions, with the lobby's
  average rank and recent win rate and who is on a streak.
- **Season recap** (`/players/<region>/<id>/recap`): the season in numbers -- games and hours,
  KDA totals, MVP/ACE count, multikills, most-played and best champion, month-by-month win
  rate, longest streaks, best game, favourite duo, and a weekday-by-time heatmap drawn in the
  visitor's own time zone. Shareable link.
- **Compare** (`/compare`): two players side by side over their last 50 ranked games (win
  rate, KDA, kill participation, farm, damage, gold, vision, deaths), the better side marked,
  the champions they both play with each one's record, and every stored game they played
  together or against each other.
- **Rank benchmarks** (`/benchmarks`): the typical player at every rank in a role (farm,
  damage, vision, kill participation, deaths, control wards). With a Riot ID, the rank each of
  the player's numbers matches and the biggest step to the next rank.
- **Patches** (`/patches`): every champion and item change in `stats/patch_notes.json`, with
  each champion's tier before and after the change is accounted for, and the champions an
  item change hits hardest (by how often they buy it).
- **Stats** (`/stats`): what wins games in stored ranked play -- the win rate after taking
  each objective first, by dragons taken, by gold lead at 15 minutes (and how often 3k-behind
  teams come back), game lengths and side; and every finished item's pick and win rate, the
  champions that build it most, and its recent patch changes. Filter by rank.
- **Matchup pages** (`/matchups/<champion>/<opponent>?role=...`): one lane matchup on its own
  page -- the record overall and in Master+, gold at 10 and 15 and early deaths, the first two
  items and keystones with their records, the saved AI verdict, Master+ games of the matchup
  to study (each opening its game page), and with a Riot ID the player's own games of it.
  Linked from every Why? and from the champion pages' matchup table.
- **Counter picks** (`/counters`): pick the enemy champion and see who has done best against
  it in its lane (win rate adjusted for sample size, gold and CS at 15 minutes), each with a
  Why?. With a Riot ID it adds the player's own record on each pick and their pool in that
  role against the enemy.
- **Tier board** from every stored ranked game: champions laid out in S+ to D rows by role,
  or as a sortable table with win, pick and ban rates and counters; filters by role, rank
  group and patch. It reads recent patch notes (see *Patch notes* below): a **Patch watch**
  strip lists the latest patches' buffs and nerfs and the next patch's preview, changed
  champions carry a badge, and their tier accounts for the change. **Raw** shows the games alone.
- **Champion pages:** runes (with the full most-played page), summoner spells, skill max order
  and level-by-level order, core builds, starting items, boots, later items by slot,
  build paths (each common first item, then which second items followed and how they did),
  **choices that beat the game state** (the 1st, 2nd and 3rd items, first ability maxed,
  keystones and spells whose players won more than the win chance when they chose them, see
  *Choices* below), the champion's average Swing, toughest and best matchups (each with a **Why?**, see *Matchup explanations*), recent patch
  changes, win rate by game length (and by patch once there are two), the best partner
  champions in the paired role (support for an ADC, jungler for a mid or top laner), the
  players RiftWatch has seen play the champion most, and abilities.
- **Ladder:** the top 100 of each region live from Riot with a podium for the top three,
  each player's role and most-played champions from stored games, refreshed every 30 minutes. Without an API key it falls back to the apex players RiftWatch
  has stored.

### Match insights

`web/insights.py` writes the notes. Each one compares the player with something concrete:
the other nine players (most damage, a third of the team's damage, kill participation, most
vision, first blood, multikills), the lane opponent (30+ CS ahead or behind; 800+ gold ahead
or behind at 15 minutes, from the stored per-minute features), and players at their solo rank in their role
over every stored ranked game (farm, vision and damage per minute, deaths per 10 minutes,
control wards). A game won from 2,500+ gold behind at 15 minutes is a comeback, and one lost
from 2,500+ ahead a thrown lead (team gold from the stored per-minute features). A rank
comparison counts only in the top or bottom fifth, and a tier with
fewer than 150 games in the role falls back to all ranks. Notes are ranked by how far they
stand out; the card shows the top two of each kind.

### Laning phase and the turning point

The Insights tab has a **laning phase** card for the first 14 minutes, until plates fall
(`web/laning.py`):
- CS, gold, level and XP at 5, 10 and 14 minutes against the lane opponent, with a one-line
  verdict
- a minute-by-minute strip of farming, away (in a play, out of lane or dead) and in base, by
  the same rules Swing's farm cost uses
- farming pace: CS in the minutes spent farming against a typical player in the role at those
  minutes of a game, so a lane that roamed often isn't marked down for the minutes away
- farm given up for plays before 14:00 (from Swing), plates taken and lost in the lane, and
  K/D/A before 14:00

The Overview tab opens with the game's **turning point** (`swingview.turning_point`), read
from the winner's side of the win-chance curve. It's the last moment that took the winner from
behind to ahead when they never fell behind again after it, called a comeback when they came
back from under 35%. Otherwise (they led all game, or went ahead between fights) it's the
single moment that moved the chance most their way. It names the chance before and after, is
marked on the win-chance chart, and links to the Win chance tab. On the profile, the Swing
panel counts how many of the player's last 20 games they decided (they made the turning-point
play for the side that won) or died in the moment that decided, with links to those games.

In coaching, a lead over the lane opponent counts as **laning** only for a laner in the laning
phase (`coach/evidence.py`). A jungler's "lane opponent" is the enemy jungler, so CS against
them is farming (camps) and gold or XP is economy, and the evidence names them as such. After
minute 15 the same goes for every role.

Coaching gives **one point per area**: findings that say the same thing (CS behind at 20
minutes, CS in the bottom quarter from 18 to 30) are one point, told by the strongest and
backed by the rest. The AI coach is told the same (prompt `p3`), and any same-area points it
still writes are merged after the grounding check. On the page each point is one plain
sentence, without the comparison group's bookkeeping; the other findings behind it fold away,
cut to their first clause.

For jungle games, the Insights tab also has a **jungle card** for the first 14 minutes
(`web/jungle.py`). It shows kills taken part in and deaths in each lane and in the jungle and
river (with when the first came), the first clear (jungle CS at 3:00 and 4:00 against the
enemy jungler), minutes spent in the enemy jungle, and every grub, dragon and herald (whose
it was, and whether the jungler was in it).

The champion page's **win rate by game length and by patch** are bars up or down from an even
50% line (`views.win_rate_chart`). Each has a 95% margin whisker and its number of games;
buckets under 30 games are greyed out, and when most are, the chart says the differences are
mostly luck.

The home page's **Biggest plays** are the six moments that moved a game's chance most in the
1,500 most recent stored solo games, one per game: who made it, on what, the chance before and
after for their team, and whether that team went on to win (`swingview.highlights`, cached ten
minutes).

### Matchup explanations

**Why?** on a matchup opens an explanation written by the coach model from evidence it must
stick to (`stats/matchups.py`): the measured record, the gold, CS and XP lead at 3, 6, 10 and
15 minutes, early deaths and results by game length, for that pair against the champion's
usual numbers; and both kits from Data Dragon (base stats, range, each ability's cooldown,
range and description). It's kept short: an at-a-glance strip (record, gold lead at 10 and
15, early deaths), a one-line verdict, three reasons that tie the kits to how trades go, and
two tips, with the evidence folded away. The coach's grounding check applies (every number
must be in the cited evidence; one retry, then failing points are dropped). Each answer is
stored per pair, role, game version and prompt version (`matchup_notes`), so it's written once. Requests count against a
`matchup` visitor limit and the daily AI budget. Without a working Anthropic key the dialog
shows the evidence on its own.

### Patch notes

`stats/patch_notes.json` lists Summoner's Rift champion changes from Riot's notes for recent
patches and the next patch's preview, each with its source. Most stored games come from one
patch, so a champion changed since then is placed on numbers from before the change.
`stats/patches.py` nudges its tier score: a buff adds 1 win-rate point and a nerf takes one
away, times the share of games played before that patch, and a previewed change counts 60%.
Reworks and mixed changes don't move a champion but are flagged. System changes (items) move
every champion that buys the item: a buff or nerf counts in proportion to how often the
champion bought it (from the timeline's purchases), ignored under 15%, so a Cyclosword nerf
moves a champion who builds it every game and leaves one who rarely does alone. Update the
file when a patch ships (it's read at startup).

### Rank progression

Riot's API only gives a player's current rank, so RiftWatch stores a snapshot each time a
player is updated. The chart plots both on one ladder scale (400 points a tier, 100 a
division, plus LP). Snapshots are exact. Between two, each ranked game moves the line by a
typical 22 LP, corrected so it meets the next snapshot; before the first snapshot of the
season the same estimate runs backwards with nothing to check it, and is drawn dashed. Past
seasons appear only from snapshots stored in them.

The pages are server-rendered Jinja2 templates (`web/templates/`) with one stylesheet and one
script (`web/static/`). There's no build step. Dark and light themes follow the visitor's choice
or their system, and the layout works on a phone. Champion, item, rune and rank images load
from Riot's Data Dragon and CommunityDragon CDNs.

Match history comes from `participant_builds` (`stats/extract.py`): one row per player per
game, holding everything a match card and the champion statistics need. That includes skill
order and purchase order from the timeline. It is filled as games are stored, and backfilled
for older games at startup (9,359 games took 3 minutes). A profile page is a handful of indexed
queries (about 0.1 s), and expanding a game reads its timeline once.

Pages never wait on Riot or the LLM: they read Postgres only. Downloads are background jobs
behind one shared rate limiter, repeat Update presses within a minute reuse the same job, and
coaching is generated only when asked for, then served from cache. Jobs live in Postgres, so
several server processes can share them; workers claim them with `FOR UPDATE SKIP LOCKED`,
take the next one from whoever has the least work running, and retry a job whose worker died.

| Endpoint | Median on real data |
|---|---|
| `GET /api/players/{region}/{Name-TAG}` | 9 ms |
| `GET /api/players/.../matches?limit=100` | 7 ms |
| `GET /api/players/.../matches/{match_id}` (scores, curves, evidence) | 18 ms |
| `GET /api/players/.../recent` (trends over 40 games, champion- and matchup-adjusted) | 150 ms |
| `GET /api/players/.../champions` (champion pool over 100 games) | 83 ms |
| `GET /api/players/.../progress` (12 weeks, ~300 games) | 200 ms |
| Player page's three reports (recent, champion pool, progress), first view after a server starts | 640 ms |
| The same, repeat view | 122 ms |
| `POST /api/players/.../sync` | returns a job; `GET /api/jobs/{id}` for progress |
| `POST /api/scout/{region}/{Name-TAG}` | scouts the player's live game as a job; the result is the report |
| `POST /api/players/.../matches/{match_id}/coach` | generates and caches coaching |
| `POST /api/players/.../matches/{match_id}/coach/stream` | the same, as server-sent events: each point once it passes the grounding check, then the final answer |
| `POST /api/players/.../recent/coach/stream` | recent-games coaching, streamed the same way (the player page uses it) |

Interactive API docs are at `/api/docs`.

## Deploying the website

```bash
docker compose up -d --build       # Postgres and the website on http://localhost:8000
docker compose exec web riftwatch refresh    # fill baselines on the live patch (then daily)
```

The `web` image runs migrations on every start, then serves with `WEB_WORKERS` processes (default
2). Jobs, rate limits and the baseline cache's staleness check all go through Postgres, so
workers -- and several containers -- stay consistent. It reads keys from `.env`; trained
high-elo models are mounted read-only from `out/ml/models`.

What makes it safe to put in public:

- **Visitor limits.** Update, live-game scouting and AI coaching are limited per visitor per hour
  (`RIFTWATCH_RATE_LIMITS`, default `sync=30,scout=60,coach=10,matchup=20,moment=30`), counted in Postgres and
  answered with `429` and `Retry-After`. Behind a reverse proxy, set `FORWARDED_ALLOW_IPS` to
  the proxy's address so the limits see visitors' real addresses.
- **No cross-site requests.** Anything that changes something (Update, scouting, coaching, a
  matchup's Why?, Ask the coach) is refused with `403` when the browser says another site sent
  it (`Sec-Fetch-Site: cross-site`, or an `Origin` that isn't this host or the proxy's
  `X-Forwarded-Host`). Otherwise any page could make its visitors' browsers spend the coaching
  budget and Riot quota, each under that visitor's own limits. Scripts and curl send neither
  header and are unaffected.
- **Coaching budget.** AI coaching stops for the day once that day's coaching has cost
  `RIFTWATCH_COACH_DAILY_BUDGET_USD` (default 5; about 400 games at ~$0.012 each). Cached
  coaching and everything else keep working.
- **Unguessable job ids.** Update and scouting jobs are reached by a random 128-bit token, so
  nobody can step through other visitors' lookups (a scout result lists a whole lobby).
- **One Riot rate limiter** per server process, sized from Riot's own response headers, and
  every page reads Postgres only.
- **Browser hardening.** A content security policy on every page: scripts only from the site
  itself plus its four fixed inline scripts, allowed by SHA-256 hash (`web/inline.py`; no
  `unsafe-inline`, no inline event handlers), requests only back to the site, images only from
  Riot's CDNs, fonts from Google, and no plugins, framing, `<base>` or off-site forms. So even a
  markup injection couldn't run a script, load one, or send data elsewhere; all player names and
  AI text are escaped on the server and in the page script anyway, and a test checks every
  inline script on the rendered pages is covered by a hash. Plus
  `nosniff`, `DENY` framing, `same-origin` referrers, a permissions policy, `same-origin`
  opener isolation and HSTS once served over https. The API docs (`/api/docs`) skip the
  policy, since Swagger UI loads from a CDN.
- **The database stays private.** Postgres is published on `127.0.0.1` only (published on
  every interface it would be reachable from the network, and Docker's published ports bypass
  host firewalls). On a server, set `POSTGRES_PASSWORD` before the first
  `docker compose up` (it's only read when the database is created); the web service builds its
  connection URL from the same variable.
- Riot's required legal notice on every page, and gzip for pages and JSON.

Put it behind a reverse proxy that terminates HTTPS (the compose file's `caddy` service, or the
host's load balancer) and schedule `riftwatch refresh` daily.

### Hosting it at a public link

**A demo link from your own PC (no account or server needed).** With the site running
(`riftwatch serve`), a Cloudflare quick tunnel gives it a public `https://...trycloudflare.com`
address for as long as the command runs:

```bash
winget install --id Cloudflare.cloudflared
cloudflared tunnel --url http://localhost:8000
```

Share the printed address. It changes each time you start the tunnel, and it stops when you
close the command or turn the PC off.

**A permanent site.** Any small Linux server with Docker works (for example a 2-4 GB VPS from
Hetzner, DigitalOcean or Lightsail), with a domain whose DNS points at it. Copy the database
across once, then start everything with HTTPS:

```bash
docker compose exec db pg_dump -U riftwatch -Fc riftwatch > riftwatch.dump    # on this PC
git clone https://github.com/LiovanTas/RiftWatch.git && cd RiftWatch           # on the server
# copy .env, riftwatch.dump and out/ml/models to the server, then:
docker compose up -d db
docker compose exec -T db pg_restore -U riftwatch -d riftwatch --no-owner < riftwatch.dump
SITE_DOMAIN=your-domain.com docker compose --profile https up -d --build
```

Caddy gets and renews the HTTPS certificate on its own. Set `FORWARDED_ALLOW_IPS=*` in `.env`
on the server: the website's port is bound to the server itself, so only Caddy reaches it,
and the visitor limits then see real addresses. Managed hosts (Render, Railway, Fly.io) also
run the Dockerfile as is, with a managed Postgres instead of the `db` service. This database is
several GB with timelines and the video archive, so it needs a paid tier.

**Production key.** A development key expires every 24 hours and is for personal use. A public
site needs a production key: register RiftWatch as a product at https://developer.riotgames.com
with a description of what it does and a URL where Riot can see it working, and keep the legal
notice visible. Riot reviews each application, so allow time for that. Until then, run the site
privately with a development key.

## Black-screen watchdog (Windows)

```bash
riftwatch watchdog                      # kill switch on Ctrl+Alt+K
riftwatch watchdog --hotkey ctrl+shift+f12 --auto-kill-after 20
riftwatch watchdog --status             # what it sees right now
```

It watches the game window with Windows' own "is this window responding" checks, warns when
the game has held the screen without responding for 5 seconds, and kills it on the hotkey (or
automatically, if you ask). It never reads or writes game memory or injects input.

## Keeping baselines current

```bash
riftwatch refresh --dry-run     # crawled games per rank bucket on the live patch
riftwatch refresh               # top up thin buckets and rebuild baselines
```

`refresh` reads the live patch from Data Dragon, crawls recent games for every rank bucket
with fewer than 300 on it (several regions at once, in up to three rounds sized from the yield
of the last -- many low-ladder accounts haven't played in weeks), then re-extracts features and
rebuilds baselines, so comparisons move onto a new patch by themselves. To run it daily on Windows:

```bash
schtasks /Create /SC DAILY /ST 05:00 /TN "RiftWatch refresh" /TR "C:\path\to\riftwatch\.venv\Scripts\riftwatch.exe refresh"
iftwatch\.venv\Scripts
iftwatch.exe refresh"
```

A development key expires every 24 hours, so an unattended refresh needs a production key.

## High-elo models

```bash
riftwatch crawl --high-elo --regions na,euw,kr --players 60 --matches 10
riftwatch ml dataset          # per-role training tables from Grandmaster/Challenger games
riftwatch ml train            # trains and evaluates the models for each role
```

Every Grandmaster and Challenger game is turned into minute-by-minute examples for all five
roles: the *situation* a player was in, the *decision* they made over the next minute, and the
*outcome* over the three minutes after that. Each role has its own decisions -- a jungler ganks,
farms, invades or takes an objective; a mid laner stays, roams top or bot, or pushes; a support
stays with the ADC, roams or goes warding.

Situations only use what the player could know: their own state, the scoreboard, teammates'
positions, objective history, and where the enemy jungler was last *seen* in a fight. Hidden
enemy positions are left out, so the models can't learn to see through fog of war.

Two kinds of gradient-boosted models are trained per role:

- **Decision model:** how often high-elo players chose each option in a situation like this.
- **Outcome models:** what tended to follow each option -- the team taking an objective, the
  player dying, the team's gold swing, and for laners their CS gap.

Evaluation splits by game, never by row, and every model is compared with simple baselines.
The honest picture: predicting the *exact* next move beats the best baseline by only a few
points, since one snapshot a minute doesn't pin it down and good players differ. The outcome
models are the useful part, and they're what the coach leans on.

Every minute from 2 to the end of the game is labelled (to minute 40). Until November 2026
the models covered only minutes 2-15, the laning phase; the situations now include Baron
(whether it's up, who has taken it) for the later game. Measured on games the models never saw
(3,922 Grandmaster/Challenger games, about 186,000 examples per role):

| Role | Decision accuracy | Best simple baseline | Top-2 | Objective within 3 min (AUC) | Player dies within 3 min (AUC) |
|---|---|---|---|---|---|
| Top | 57.1% | 52.9% | 75.2% | 0.77 | 0.63 |
| Jungle | 48.4% | 41.6% | 65.2% | 0.79 | 0.64 |
| Mid | 47.4% | 41.5% | 65.4% | 0.77 | 0.63 |
| ADC | 59.3% | 55.0% | 77.0% | 0.78 | 0.63 |
| Support | 39.1% | 35.6% | 63.9% | 0.78 | 0.63 |

Raw accuracy is lower than the laning-only models had (mid and late game choices vary more),
but the gain over the best baseline is larger: 3.5 to 6.8 points, against 2 to 5 before.
Each model records the minutes it was trained on, and the advisor never asks it about later
ones. The laning-only models are kept in `out/ml/models/laning_2026-10-05/`.

The coach uses them through the **advisor**: for each minute of your game it compares your move
with the options high-elo players actually chose in similar spots. A *key moment* is when your
choice was uncommon and a common alternative was followed by clearly better outcomes. The
review shows those moments, and the coach explains them as "in similar Grandmaster/Challenger
situations, most players..." -- never "you should have".

## Win probability and Swing

```bash
riftwatch winprob train       # reads every stored game, trains six versions, keeps the best
riftwatch winprob train --reuse   # the same from the games read last time (seconds, not minutes)
riftwatch winprob cv --reuse  # 5-fold cross-validation: versions, input sets, ways of calibrating
riftwatch winprob sanity      # how often a kill, structure or objective lowers the taker's chance
riftwatch winprob backfill    # Swing for every stored game, then the choice values and norms
riftwatch winprob choices     # rebuild only the choice values and norms
```

**Swing** is RiftWatch's own impact metric: how many percentage points of win chance a
player added for their team. A model reads the state of a game at any moment and gives each
team's chance to win; every change in that chance, from the draft to the end, is shared out
among the players responsible, and every moment says *why* it moved the chance as much as it
did.

### The win-probability model

The state (`winprob/state.py`) is rebuilt from the timeline at any second:

- **game state** (29 inputs): the minute; gold, XP, CS and level gaps (interpolated between
  minute frames); kills; towers; inhibitors currently down; dragons and soul; Baron and Elder
  taken and how many players still hold the buff (only those alive at the kill get one, and a
  death ends it); heralds, voidgrubs and Atakhan; and how many players on each side are alive,
  from respawn timers
- **items** (24): each team's finished items so far, from the timeline's purchases, counted by
  what they give (Data Dragon tags): armor, magic resist, health, attack damage, ability power,
  crit, attack speed, armor and magic penetration, lifesteal and omnivamp, anti-heal
- **composition** (14): each team's champions by class and the share of its damage that's
  magic (from what those champions deal in stored games)
- **champions**: which ten champions are playing
- **the richer game state** (36 more; the richer network reads 63 inputs in all): minutes
  until the next dragon, Elder and Baron;
  towers lost by tier (outer, inner, base, nexus) and
  turret plates; how many players on each side have reached levels 6, 11 and 16; gold held
  but not spent; how many minutes the dead are still out; whether dragon, Elder and Baron are
  up right now (spawn and respawn times measured from stored games: dragon at 5:00 and 5:00
  after each kill, Baron at 20:00 and 6:00 after, Elder 6:00 after a soul); and each lane's
  gold and XP gap against the player in the same position, so a fed carry isn't read as a
  fed support with the same team totals. Wards each team placed and cleared (the last 3
  minutes, control wards the last 5) are read too but left out of the network, and so is
  Atakhan, gone since the 2026 season: see "What the model can't learn" below
- **momentum** (4, from wp4): how far the gold and XP gaps moved in the last 2 minutes, and
  the kill score and towers in the last 3. Only the logistic layer reads them, and only late:
  their weight grows from nothing at minute 20 to full at 30 (see "Momentum" below)

The timeline files the Elder as a dragon with an `ELDER_DRAGON` subtype, which the state read
as a sixth ordinary dragon until wp3: no model before it ever saw an Elder buff.

Six versions are trained on the same games (`winprob/model.py`), each network stopped on
held-out training *games* (scikit-learn's own early stopping holds out random rows from the
same games, which hides the problem below), with its weight penalty chosen the same way:

1. a neural network (scikit-learn MLP, 64 and 32 units) on the game state
2. **state plus**: ten of those networks on the richer state, averaged. The first trains on
   every training game and the other nine each on a resample of them (whole games drawn with
   replacement; five networks from different random starts until wp4). The average smooths the
   chance between nearby states, and how far the ten disagree is the ± on a moment (below)
3. the network with the richer state, items and composition as inputs
4. the same with one input per champion per side (an embedding in its first layer)
5. **stacked**: the game-state network with a regularised logistic layer on top for items,
   item-against-team matchups (armor against physical damage, magic resist against magic,
   penetration against resistances, anti-heal against lifesteal), classes and how they scale
   with the minute, and each champion's own strength and scaling
6. **stacked plus**: the same logistic layer on top of state plus, with late momentum

Inputs that stay the same all game let a network recognise each game by its line-up and
memorise who won: versions 3 and 4 stop after a single epoch and do worse on new games than
the stacked versions. A linear layer can't memorise games, so it keeps only what holds across them.
Calibration is Platt scaling (a logistic curve on the log-odds) whose slope and offset change
with the minute, piecewise linearly with bends at 2, 5, 10, 20 and 30 (`PhasePlatt`; at 10,
20 and 30 until wp4, see "The opening minutes" below), and it falls back to one curve if the
slope isn't positive at every minute. Each calibrator keeps the bends it was fitted with, so
an older saved model still reads its own. It's not isotonic: isotonic is
a staircase, and a small change in the state (a finished item) that lands on a flat step moves
the chance by exactly nothing, which Swing can't afford. The version kept is the best on every
game none of them trained on, each half calibrated on the other half.

Measured on 3,528 games none of them trained on (wp4: 23,518 ranked games, 1,356,164 moments
seen from both sides; the last column is each version's log loss improvement over the
game-state network on all 7,056 held-out games, with a 95% interval from resampling games):

| Version | Log loss | Brier | AUC | Calibration error | vs the game-state network |
|---|---|---|---|---|---|
| Game-state network | 0.5130 | 0.1734 | 0.818 | 0.0047 | |
| State plus | 0.5088 | 0.1720 | 0.821 | 0.0032 | +0.0038 (+0.0021 to +0.0056) |
| Richer state, items and composition in the network | 0.5081 | 0.1717 | 0.822 | 0.0032 | +0.0035 (+0.0008 to +0.0062) |
| + champions in the network | 0.5145 | 0.1743 | 0.816 | 0.0041 | -0.0023 (-0.0076 to +0.0031) |
| Stacked | 0.5025 | 0.1695 | 0.827 | 0.0038 | +0.0094 (+0.0062 to +0.0129) |
| **Stacked plus (used)** | **0.4995** | **0.1685** | **0.829** | **0.0040** | **+0.0122 (+0.0087 to +0.0159)** |
| Gold lead and minute only | 0.5311 | 0.1801 | 0.804 | 0.0080 | |

Stacked plus beats stacked by +0.0028 (+0.0012 to +0.0045) on the same held-out games, so
the richer state, the ten networks and momentum together are clearly outside noise. It's
better than the gold lead at every stage of a game:

| Minutes | 0-10 | 10-15 | 15-20 | 20-25 | 25-30 | 30+ |
|---|---|---|---|---|---|---|
| AUC, stacked plus | 0.687 | 0.810 | 0.862 | 0.898 | 0.916 | 0.907 |
| AUC, gold only | 0.672 | 0.786 | 0.840 | 0.877 | 0.895 | 0.855 |

wp3 scored 0.5047 on its own split (3,480 test games of 23,199), so the two aren't directly
comparable; the cross-validation below is. The calibration error on one split is noisy: calibrated
on the test games and scored on the calibration games instead, the same model's is 0.0044,
and over both halves (each calibrated on the other) 0.0018, against 0.0029 with wp3's three
bends on the same network.

The champion terms can be penalised harder than the rest (their columns scaled down before
the layer's L2 penalty, the scale and penalty chosen together on validation games). Earlier
runs chose a tenth, since at full weight the champions overfit the draft; wp3 chose full
weight and wp4 three tenths. The stacked version's edge over the game-state network grew with
the data (+0.0098 on 9,156 games, +0.0070 on 13,425, +0.0119 on 17,182, +0.0103 on 18,928,
+0.0106 on 23,199, +0.0094 on 23,518, the last four clearly outside noise), and it reads the
draft only a little (AUC 0.540 in the first two minutes for stacked plus, against 0.525 for
the game-state network), which is what the draft share of Swing rests on. Numbers aren't
comparable between runs: the test games differ, and each crawl changed the mix of ranks. The
crawl before wp3 added 4,271 games from every rank (373 Bronze to 855 Diamond). The
cross-validation below tests every game once, so it's the comparison to trust.

**Cross-validation.** One test split of 3,480 games is noisy, so `riftwatch winprob cv`
splits the games into five groups and trains each version five times, each time tested on
the group it didn't see: every game is tested once, by models that never saw it. Within each
run, 15% of the training games calibrate. Intervals come from resampling games.

wp4 on all 23,518 games, both calibrated by the minute with five bends ("after 30" is the
calibration error on moments after 30 minutes):

| Version | Log loss | Brier | AUC | Calibration error | First 10 minutes | After 30 | vs state plus |
|---|---|---|---|---|---|---|---|
| State plus (ten networks) | 0.5077 | 0.1715 | 0.822 | 0.0025 | 0.0055 | 0.0050 | |
| **Stacked plus (used)** | **0.4987** | **0.1682** | **0.829** | **0.0030** | **0.0056** | **0.0069** | **+0.0089 (+0.0070 to +0.0108)** |

wp3 scored 0.4993 on 319 fewer games (below), so wp4 is about 0.0006 better (roughly, since
the game sets differ a little). Measured beforehand, momentum was worth +0.0003 and the early
bends +0.00005; the resampled networks weren't measured alone. Its calibration error is lower
overall (0.30 points against 0.40) and in the first ten minutes (0.56 against 0.8), and a
little higher after 30 minutes (0.69 against 0.57), under a point everywhere. State plus alone
barely changed with ten resampled networks instead of five (0.5077 against 0.5080): what they
add is the ± on each moment, and probably the fewer takes that go the wrong way, not a better
score.

wp3 on all 23,199 games:

| Version | Calibration | Log loss | Brier | AUC | Calibration error | After 30 | vs the game-state network |
|---|---|---|---|---|---|---|---|
| Game-state network | Platt | 0.5127 | 0.1732 | 0.819 | 0.0008 | 0.0068 | |
| Game-state network | by the minute | 0.5127 | 0.1732 | 0.819 | 0.0013 | 0.0052 | +0.0000 (-0.0000 to +0.0001) |
| State plus | Platt | 0.5079 | 0.1716 | 0.822 | 0.0019 | 0.0050 | +0.0048 (+0.0040 to +0.0059) |
| State plus | by the minute | 0.5080 | 0.1717 | 0.822 | 0.0021 | 0.0037 | +0.0047 (+0.0038 to +0.0057) |
| Stacked plus | Platt | 0.4992 | 0.1684 | 0.829 | 0.0034 | 0.0122 | +0.0135 (+0.0114 to +0.0158) |
| **Stacked plus (used)** | **by the minute** | **0.4993** | **0.1684** | **0.829** | **0.0040** | **0.0057** | **+0.0134 (+0.0113 to +0.0157)** |

Over every game, stacked plus beats the game-state network by 0.0134, with an interval half
as wide as the single split's. Calibrating it by the minute halves the error after 30 minutes
(1.2 points to 0.6), where one curve for the whole game was furthest off. That costs 0.0001
of log loss and a slightly larger error in the first ten minutes (0.7 points to 0.8).

An earlier run on 19,333 games settled the inputs and the calibration (the last column is
against the first row):

| Version | Calibration | Log loss | Calibration error | After 30 | vs the first row |
|---|---|---|---|---|---|
| Richer network, wards and Atakhan in | Platt | 0.5053 | 0.0022 | 0.0065 | |
| Richer network, wards and Atakhan out (used) | Platt | 0.5055 | 0.0022 | 0.0083 | -0.0002 (-0.0005 to +0.0001) |
| The same, towers counted by tier only | Platt | 0.5056 | 0.0026 | 0.0072 | -0.0003 (-0.0005 to -0.0000) |
| Stacked plus | Platt | 0.4965 | 0.0033 | 0.0104 | +0.0088 (+0.0069 to +0.0107) |
| Stacked plus | beta | 0.4965 | 0.0033 | 0.0104 | +0.0088 (+0.0069 to +0.0107) |
| **Stacked plus** | **by the minute (used)** | **0.4965** | **0.0037** | **0.0053** | **+0.0088 (+0.0069 to +0.0107)** |
| Stacked plus | by the minute and rank | 0.4971 | 0.0028 | 0.0044 | +0.0082 (+0.0062 to +0.0101) |
| Stacked plus | by the minute and region | 0.4965 | 0.0036 | 0.0051 | +0.0088 (+0.0069 to +0.0106) |

Leaving wards and Atakhan out costs nothing measurable (see "What the model can't learn"
below), and counting towers only by tier doesn't help. Calibrating by the minute halved the
error after 30 minutes there too, at no cost in log loss. Beta calibration (Kull et al., 2017)
is the same as Platt here. A curve for each rank fits each rank better but new games worse
(0.0006 to 0.0008 log loss lost, for every network), so it isn't used, and a curve for each
region changes nothing. The calibration error left by rank, for stacked plus by the minute, is
under a point in every rank but Iron (1.5) and Emerald (1.3), with about 1,000 to 7,900 games
a rank in that run.

**Does every take move the chance the right way?** Swing credits a kill, structure or
objective with the change it made in the taker's chance, so a take that lowers it shows a play
that helped as one that hurt. `riftwatch winprob sanity` counts how often that happens, by kind
of event, on 1,000 games the model never trained on (`sanity.json`; points of win chance):

| Event | Events | Wrong way | By more than a point | Average gain | Worst |
|---|---|---|---|---|---|
| Kill | 61,539 | 0.0% | 0.00% | +4.23 | 0.0 |
| Tower | 11,739 | 8.7% | 0.09% | +0.84 | -2.0 |
| Inhibitor | 1,684 | 0.0% | 0.00% | +1.61 | 0.0 |
| Dragon | 3,892 | 0.4% | 0.10% | +4.46 | -4.1 |
| Elder | 69 | 11.6% | 0.00% | +9.29 | -0.7 |
| Baron | 1,055 | 9.9% | 0.38% | +3.21 | -1.5 |
| Herald | 847 | 0.8% | 0.24% | +1.57 | -3.1 |
| Voidgrubs | 2,982 | 3.4% | 0.00% | +1.17 | -0.3 |

Before wp3 (Swing stored for 19,000 games, mostly ones that model trained on), a Baron went
the wrong way 9.9% of the time (3.3% by more than a point, the worst -6.6), a tower 27%, and
all 8 Atakhans, by 20 points on average, while an Elder counted as a sixth dragon. wp3 read
the Elder (worth about 9 points) and stopped Atakhan moving the chance, but towers still went
the wrong way a quarter of the time (25.6%, 1.45% by more than a point) and Barons 8.2% (2.77%
by more than a point). wp4 cut towers to 8.7% (0.09% by more than a point) and Barons by
more than a point to 0.38%, the worst Baron now costing 1.5 points. Which of wp4's changes
did it wasn't tested one by one; averaging ten networks instead of five is the likely one,
since a tower is worth little on its own (under a point on average) and small errors in one
network were enough to flip its sign. A Baron still goes the wrong way about 1 time in 10,
almost always by a fraction of a point. Across eight wp3 trainings from different random
starts that rate ran from 0.7% to 8.2%, so what's left is the network not learning it
reliably rather than a wrong input. A network that can't lower a team's chance for taking
something (monotonic constraints) would fix it, and is the next thing to try.

**What the model can't learn.** Two things the state reads are left out of the network:

- **Wards.** At one frame a minute, ward counts say little that gold, kills and objectives
  don't already: adding them moved the test log loss from 0.4977 to 0.4976, and leaving them
  out costs 0.0002 in cross-validation (-0.0005 to +0.0001), inside noise. Worse, the network
  fitted their noise. In the model before wp3, three more wards lowered a team's chance 17.5%
  of the time and one more control ward 30%, and Swing shared those moves out as if they were
  real.
- **Atakhan** is gone from the game since the 2026 season. The stored timelines hold 8
  Atakhan kills, all from patch 15.24 games (the last patch of 2025) still in the crawl, and
  none from any 2026 patch. Learning from 8 games, the model had every one of those takes
  lowering the taker's chance, by 20 points on average. Left out, it can't do that again.

What the logistic layer learned (in the version used; current weights on `/swing`) reads
like the game: armor is worth more the more of the enemy's damage is physical (+0.12
log-odds an armor item against an all-physical team) and magic resist the more of it is magic
(+0.11), anti-heal is worth less than an average item on its own (-0.13) but pays against
lifesteal (+0.05 per enemy lifesteal item), crit items are the best damage items (+0.05),
marksmen start behind (-0.11) and scale (+0.08 for every 30 minutes), supports start ahead and
grow (+0.08, +0.09) while tanks, fighters and assassins fall off (-0.05, -0.04, -0.08). These
are associations on top of the game state (defensive items are often bought by the team
that's behind), listed on `/swing` with the momentum weights.

**Momentum.** The network reads where a game stands, not which way it's moving. Two more
inputs were measured before building either, as a small logistic regression on top of wp3's
own output, in 5-fold cross-validation over its 6,960 held-out games (every game scored by
weights fitted on the other four fifths):

- **a fading pre-game input:** each team's players' Swing ratings from their *earlier* games,
  as in the pre-game prediction below (57% of games have a rated player), alone and fading
  over 10 and 20 minutes. It gained +0.0001 (-0.0005 to +0.0007): once a game is under way
  its state says what the ratings would, so it's left out
- **momentum:** how far the gold and XP gaps moved in the last 2 minutes, and the kill score
  and towers in the last 3 (typically 1,600 gold, 2,200 XP, 2.8 kills and 1.3 towers either
  way), with weights that change with the minute. It gained +0.0003 (+0.0002 to +0.0004)
  overall, none of it before 20 minutes and +0.0023 after 30, when one fight decides more.
  Starting it at 25 minutes gained a little less (+0.0002)

So wp4's logistic layer reads momentum from minute 20, at full weight from 30. Its weights are
small: gold gained in the last 2 minutes is worth +0.10 log-odds per 1,000 on top of the gold
lead itself, and the others are about zero (XP -0.03, kills -0.02, towers -0.02).

**The opening minutes.** The last item tried was champion embeddings: a vector for each
champion learned from drafts alone, so champions that work together or counter each other
could show (a factorization machine, on 25,916 drafts with 173 champions, its size and
penalties chosen on validation drafts). It lost to one strength number per champion and side
(held-out log loss 0.6936 against 0.6927, worse by 0.0009, 0.0003 to 0.0015), and neither
does much: drafts alone have an AUC of 0.52, and knowing only that blue wins 49.2% scores
0.6933. Solo-queue drafts don't hold synergies strong enough to learn from 26,000 games, so
the champions stay single terms in the logistic layer.

The same test showed a real problem. At minute 1 wp3 scored 0.6957, worse than a coin flip
(0.6931): it was too sure about the draft, and putting a draft model on top only helped by
shrinking wp3's own log-odds to a sixth. One calibration line from minute 0 to 10 couldn't
be right at both ends. Two more bends, at 2 and 5 minutes, fix it at no cost later (on wp3's
output: 0.6957 to 0.6916 in the first two minutes, the whole game +0.00005, -0.00015 to
+0.00028), and wp4 scores 0.6911 there. The draft part of Swing rests on that chance, and it
shrank to an honest size: over 3,000 stored games, a team's draft part was 5.5 points at the
median (13.0 at the 90th percentile, 31.7 at most) under wp3 and is 2.7 under wp4 (6.8, 13.8).

**How sure the model is about a moment.** The ten networks of state plus learn from different
resamples of the games, so where they disagree the data doesn't pin the answer down. Every
moment's jump is worked out by each network (each calibrated and put through the logistic
layer alike), and the standard deviation across the ten is its spread, shown on the match
page as ± beside every moment worth 5 points or more. Over 3,000 stored games (points of win
chance):

| Moments | Count | Spread, median | 90th percentile | Worth 5+ points | Their swing, median | Their spread, median | 90th percentile |
|---|---|---|---|---|---|---|---|
| Kills | 177,709 | 1.0 | 2.0 | 70,198 | 6.4 | 1.5 | 2.3 |
| Objectives | 25,323 | 1.1 | 3.2 | 5,577 | 6.9 | 2.5 | 4.5 |
| Structures | 37,918 | 0.6 | 1.4 | 1,239 | 6.2 | 2.0 | 3.0 |
| Items | 80,230 | 0.0 | 0.1 | | | | |

A typical 6-point kill is give or take 1.5 points. Objectives are the least certain (±2.5 for
a big one): there are fewer to learn from and each changes more. Items barely register, since
they move the chance through the logistic layer all ten share. The spread is only the
networks' disagreement, so it leaves out what all ten get wrong together: it says which
moments to read loosely, not a full margin of error.

### The decomposition and sharing it out

The full method, with definitions, proofs and the validation numbers read live from the
model, is on the site at **`/swing/method`**. In short (`winprob/swing.py`):

Take every whole minute and every kill, objective, structure and finished item. Each event
makes a jump in blue's chance (the state just after it minus just before it), and whatever
moved within a minute that no event explains is drift (gold, XP and pressure between fights).
A telescoping sum splits the result exactly:

    Y - 1/2 = (p0 - 1/2) + sum of event jumps + sum of drift + (Y - pT)
              draft        events                economy         last step

Each term goes to blue with its sign and to red with the opposite one, and is shared among a
team's five players by weights that add up to one, so **a winning team's Swing is always +50
and a losing team's -50** (exact; tested to 1e-9 under every set of rules). If the model's
chances are right they form a martingale, so every term after the draft averages zero given
what came before: Swing credits only what wasn't already expected, the property that makes
win probability added work in baseball.

Swing is computed in two steps. `evaluate` asks the model about every moment once and keeps
the facts sharing needs (stored with each game). `share` applies the rules, so other rules
can be tried on every stored game without the model. The rules, measured where the data
allows:

- **draft:** shared by each team
- **kills:** half by damage dealt to the victim (Riot's `victimDamageReceived`), half equally
  among the players credited (crowd control, shields and heals aren't in the damage record);
  the player who died takes the loss
- **objectives:** half to the players who took part, half to the team, shared by the wards
  each player placed and cleared in the two minutes before the take (evenly when nobody
  warded); a loss lands half on players dead at that moment
- **structures:** half to the players who took part, half to the team, and a loss the same way
- **items:** the buyer
- **drift:** half evenly, half by how far each player out-earned their lane opponent that
  minute (a loss: by how far each fell behind theirs). Measuring against the same role means
  a support isn't judged against a carry's income
- **last step:** evenly

Until November 2026 kills were split half to the killer and half to the assisters, and drift
by gold earned (losses evenly). `riftwatch winprob validate` compares those fixed shares with
the measured ones on every stored game (section 6.3 of the method page).

**Vision.** A support's warding doesn't move the model's chance, so before sw8 it earned them
no Swing directly. Putting wards back into the model doesn't fix that. On top of everything wp3
reads, a fixed value for each ward placed, control ward and ward cleared made the test log loss
slightly worse (0.5047 to 0.5050; the 95% interval runs from no change to 0.0006 worse), and the
values flipped sign with the stage of the
game (a ward worth +0.5 points before 15 minutes and -0.5 from 15 to 25). Crediting them anyway
would have made up about 12 points a game for supports, against 4 to 5 for the other roles.
Vision's effect shows up in what it leads to: the pick, the objective, the gold. Riot's ward
events also have no map position, so a deep ward and one in a team's own jungle look the same.
So since sw8, vision is credited through the objectives it sets up: the team's half of an
objective goes to whoever placed and cleared wards in the two minutes before it, instead of
evenly. Every team still sums to exactly ±50.

On 268,600 player-games (sw9, on wp4), a support's average Swing is -2.7 a game against -4.1
sharing evenly, and the jungler's, the usual taker, +5.6 against +6.0 (the laners' are about
0.3 lower each). A player-game moves by 0.76 points on average (correlation 0.9983 with
sharing evenly). Swing repeats and predicts as well either way (reliability 0.49, and +0.071
against +0.070), so the rule is a fairer split, not a better measure of skill. When sw8 brought
it in on wp3 the numbers were much the same (supports -4.2 to -3.0, junglers +6.3 to +6.0).
Supports still average below zero: peel, crowd control and shields aren't in Riot's records,
so they show only through the kills they're credited with.

**Why a moment cost what it did.** Each jump is split exactly among what changed (a player
down, the bounty gold, the kill score, the dragon, an item's armor) by Shapley values: the
model is asked about every combination of those changes, and each one gets its average
effect over every order they could be added in. A death also records who did the damage and
of what kind (from the kill's `victimDamageReceived`), where on the map, the death timer, the
gold the player was holding, how many teammates were already dead, and what the enemy took
before they respawned. A moment's **leverage** is its swing against the typical moment of its
kind in the same ten minutes of a game (`norms.json`). For each finished item the model is
also asked about the champion's other common items at that same moment.

### Is Swing a real measure? Validation and the rating

`riftwatch winprob validate` (`winprob/validate.py`, results in `validation.json` and on
`/swing/method`) checks what a statistic about players should do. Every stat is measured
against its role's average first, so none looks stable just because players keep to a role.
On 268,600 player-games (1,128 players with 20+ games):

| Stat | Reliability (split-half, Spearman-Brown) | Predicts later win rate (r) |
|---|---|---|
| **Swing** | 0.49 | +0.071 |
| RiftWatch score (KDA, kill share, damage, gold, farm, vision) | 0.50 | +0.088 |
| KDA | 0.49 | +0.023 |
| Kill participation | 0.58 | +0.041 |
| Damage per minute | 0.70 | +0.083 |
| Gold per minute | 0.74 | +0.057 |
| Win rate | 0.03 | -0.006 |

(Swing on wp4. On wp3, with 36,400 fewer player-games, it was 0.50 and +0.072, and on the
model before that 0.51 and +0.092. The other stats moved by similar amounts as games were
added (the score from +0.123 to +0.095 to +0.088, damage from +0.093 to +0.101 to +0.083), so
this is the sample changing, not the model. The intervals on these correlations are about
±0.06.)

- **Prediction against its ceiling.** A later half's win rate is mostly luck: no stat could
  correlate with it beyond 0.28 (the square root of its reliability). With past win rate
  known, past Swing still adds a partial correlation of +0.085 (95% CI 0.03 to 0.14).
- **The sharing rules.** Every stored game was shared again under rule sets fixed in advance:
  the old fixed shares (reliability 0.49, prediction 0.066), damage-shared kills only (0.48,
  0.063), lane-relative economy only (0.50, 0.073), both (0.49, 0.070) and both with
  objectives shared by vision (0.49, 0.071, used). The
  differences are well inside each other's intervals: the rules matter little. Moving each
  remaining choice far either side (a quarter or three quarters instead of half) moves a
  player-game's Swing by 0.3 to 1.3 points on average (correlation 0.9973 to 0.9997 with the
  rules used). The farm charge moves points between a player's own parts, so it leaves every
  total, and these checks, as they were.
- **The model.** The same games scored with the first network instead: correlation 0.914
  on 200 games.

Swing repeats as well as KDA and the site's own score, and predicts about as well as gold,
though not as well as damage or the composite score: like win probability added in baseball, it
credits context (the same kill is worth more at 35 minutes with Baron up), which is what makes
it explain a game and also what makes it noisier as a skill measure.

**The Swing rating** is a player's level from many games. With x = Swing minus the role
average in one game, x = theta + noise, Var(theta) = tau^2, Var(noise) = sigma^2: the best
estimate from n games is the average times n tau^2 / (n tau^2 + sigma^2), with a margin of
sqrt(tau^2 sigma^2 / (n tau^2 + sigma^2)). tau^2 is the covariance of players' averages over two
halves of their games (the noise in each is independent), sigma^2 the average spread of a
player's own games: tau = 3.47, sigma = 18.3, so a rating is pulled towards average as if 28
average games were added (3.45, 17.9 and 27 on wp3). A test checks the estimators on simulated players with known levels.
It's on the profile ("Swing rating +x +- y"), and `/swing` has a **Swing ladder** of the players
RiftWatch has seen with 10+ games, by rating in their main role.

### Choices: items, skills, runes, spells

`winprob/choices.py` compares each choice with the win chance the model gave the player's team
when it was made: each of the first three finished items when it was finished, the first
ability maxed at 3 minutes, keystone and summoner spells at the start. A raw win rate by item
mostly measures who was already winning (teams that are ahead buy differently); the result
minus that chance takes the game state out. Averages are pulled towards zero by empirical
Bayes (the spread of true values is estimated from how much the averages vary beyond what
their sample sizes explain), items are measured against the enemy team too (mostly magic,
mostly physical, two or more tanks), and a split-half check says how much is signal:

Over 1,437,188 choices in about 26,900 games:

| Choice | True spread | Split-half reliability | Choices in both halves |
|---|---|---|---|
| Items | ±0.9 pts | 0.08 | 1680 |
| First ability maxed | ±0.4 pts | 0.10 | 250 |
| Keystone | ±2.3 pts | 0.06 | 435 |
| Summoner spells | ±1.4 pts | 0.15 | 486 |

The honest result: with the game state taken out, which item, keystone or spell a player picks
on a champion barely changes the result beyond chance at this sample size (a split-half
reliability of 0 is noise, 1 fully repeatable). In an earlier run, Aurelion Sol players who finished Rylai's
second won 58% where the game state gave 50% (+7.4 over 312 games), but sampling noise there
is about ±3 points and true differences between items were around ±1.6 then, so it was pulled to +2.5.
The item signal that does hold up comes from pooling every champion: the logistic layer's
armor-against-physical and anti-heal-against-lifesteal terms above, which is what the Win
chance tab's per-item read uses. The pages show these numbers with their uncertainty and
reliability rather than ranking noise.

They're associations with the game state taken out, not proof a choice causes a win. They
show on champion pages ("Choices that beat the game state") and beside each of a player's
items and choices in the Win chance tab.

### Habits

`winprob/habits.py` sorts a player's deaths into costly kinds (an objective lost before they
respawned, caught by three or more, holding 1,500+ gold, deep in enemy territory, long
timers) and measures what each costs per game, beside the same figure for every stored player
in their role. The profile's **Where your Swing comes from** panel shows each part of Swing
against the role average and the habits that cost the player most beyond what's typical.

### Farm given up for plays

A laner who roams or a jungler who ganks stops farming. `winprob/farm.py` measures how much,
for laners and junglers (not supports), from the timeline's minute frames:

- **Farming minutes:** alive throughout, in their own area at both minute frames, and in no
  kill, death, objective or structure. Until 14:00 (when plates fall) the area is their lane,
  or the jungle and river for a jungler; after that it's anywhere but a base. Backs count as
  neither farming nor away.
- **Pace:** their CS over their farming minutes against the role's typical CS for those
  minutes of a game (from stored games), pulled towards typical by three minutes' worth.
- **Window:** the run of minutes away around their plays (up to two either side), plus up to
  two farming minutes after it to count farm they caught up on.
- **CS given up:** pace × typical minus what they took, never below zero. It's turned into
  gold and XP with measured values per CS (by role and stage), then valued by the model at the
  end of the window.

The model already expects what a typical play costs: a kill or a death moves the chance by
what such plays usually lead to. So Swing charges each play only the farm it cost **beyond a
typical window like it** (same role, same stage, with or without a death), and credits plays
that cost less, such as a roam after shoving the wave. The charge comes out of the player's
economy part, where the extra lost farm would otherwise show minutes later. Totals don't
change: every team still sums to exactly ±50.

The typical is weighted by what a CS was worth at the end of each window, by the model
(`farm.json`, from 2,931 games). The charge is about worth-per-CS × (CS − typical), so this
weighting makes it average zero over stored games, as an expected cost should. A plain mean
didn't: windows late in decided games, with long death timers and little a CS can change,
pulled the typical up and credited the average death 0.3 points. Weighted, the typical window
gives up 2 to 6 CS alive and 7 to 18 dead, depending on role and stage, and the average charge
per play by kind is close to zero, except where it shouldn't be:

| Average charge per play (points) | Roams and ganks | Other fights | Objectives | Towers | Deaths |
|---|---|---|---|---|---|
| Top | +0.12 | +0.02 | +0.06 | 0.00 | -0.06 |
| Jungle | +0.04 | +0.03 | -0.01 | +0.02 | -0.10 |
| Mid | +0.20 | +0.01 | +0.10 | +0.01 | -0.11 |
| Bot | +0.09 | +0.01 | +0.05 | +0.01 | -0.07 |

A laner's roam costs more farm than a typical play (+0.09 to +0.20 a roam): a jungler's gank
doesn't, since camps wait. Each moment on the match page says what it cost whom ("this play cost about 12 CS of farm (260 gold, 790 XP; 9:00-12:00), worth 1.1
points of win chance; a typical play like it costs 3 CS…"). The profile's **Were your plays
worth the farm?** table (`winprob/trades.py`) adds this up by kind of play: roams and ganks,
other fights, objectives, towers and deaths. It shows what each kind gained, the extra farm it
cost and the net, against the same for players in the role.

Fixed along the way: a Rift Herald that expires is recorded by Riot as killed by team 300
(neutral). Swing gave it to neither team, so about 1 game in 12 summed to ±48 instead of ±50,
and the game state counted it as an enemy herald for both sides. Both are fixed.

### Storage

A game's Swing is worked out once and stored in `match_swing` (the curve and moments) and
`player_swing` (one row per player, by part), tagged with the model it came from, so a
retrained model recomputes it. Synced games get it straight away. Migrations 018 and 019.

## Live recording (Windows)

```bash
riftwatch watchdog --record     # kill switch and recorder together while you play
riftwatch record                # or just the recorder
```

While a match runs, the game client serves its own state on your PC through Riot's Live Client
Data API. The recorder reads it once a second -- your health, mana, gold and abilities, every
player's score, items and respawn timers, and the event feed -- and writes each game to a local
file. `sync` imports new recordings and links them to their matches; the match review then
gains a health chart and the coach gets facts like "before 14:00 you lost a fifth of your health
in a short window 4 times; 2 were followed by a recall within a minute".

It shows your side of trades only: the client exposes your health, not your opponents', and no
positions. Everything is for after the game; nothing gives advice during a match, which Riot's
policy doesn't allow.

## Health bars from video (in progress)

```bash
pip install -e ".[cv]"
riftwatch vision game.mp4 --recording <recording file>   # whole game
riftwatch vision game.mp4 --frame 600                       # one frame, bars boxed, for checking
riftwatch vision replay.mp4 --check-panel                   # measure it on replay footage
riftwatch vision game.mp4 --lane                           # trades and spacing in lane
```

The live recorder only sees your own health. To see both sides of a trade, `vision` reads
every champion's health bar from a video of the finished game -- after the game, from the
file, never from the running client. A bar is a short run of one team colour (green you,
blue allies, red enemies) inside a black outline that continues as a dark run of missing
health; health is fill / (fill + dark). Where health ends is found by brightness, not
colour, because video compression blurs colour at that edge.

The video's timeline is lined up with game time by sliding your own bar's health curve
along the recorder's until they match. That also makes your own bar an accuracy check: the
detector against the recorder's exact numbers.

**Measured on real footage.** Replay videos show the followed champion's health on the HUD
panel, a second reading of the same health. On a 32-minute 720p Grandmaster replay
(`--check-panel`, one frame a second), the followed champion's overhead bar was read in 70%
of the seconds the panel showed health, with a median error of 0 health points, a mean of 1.3
and 90% within 1.9. (The panel is read by its green, not its brightness: the numbers printed
on it are white, and an earlier brightness reading ran on through them -- it made the bar
reader look twice as wrong as it was.) The misses are mostly recalls (the recall bar covers the health bar),
deaths and fights where bars overlap. The whole 32 minutes takes 54 seconds: the video is
split into segments read in parallel, and each frame's search costs 36 ms. Tuning on that footage found what synthetic frames
couldn't: the outline above a bar is dim brown rather than black, a thicker line marks every
1000 health, at full health the dark scenery beyond a bar looks like missing health (so bar
width is a constant, not measured), and compression drains colour from a bar's edge rows (so
height is measured by brightness). Turret, monster and minion bars and spell effects are
told apart by the level box every champion bar has on its left (dark, with the level in
white): in spot-checked frames that removed every false bar and kept every real one. Still to
do: bars aren't yet tied to champions, and replays need the game clock read off the screen to
line up with the match.

**Laning: trades and spacing.** `--lane` follows your champion and its lane opponent (the
nearest enemy bar, tracked from moment to moment so a passing jungler doesn't take its place)
four times a second through the laning phase. A trade is a stretch within trading range where
either of you loses health, ending after two quiet seconds; bars that flicker out under spell
effects don't cut a fight in two. Each trade records what each side lost, who was hit first,
the result (5 health points either way is even) and whether another enemy was close (a
skirmish). On the Irelia replay it found 16 trades before 14:00 -- 5 won, 6 lost, 5 even --
and the largest, checked frame by frame, matched: at 2:00 Irelia lost 73 health points to the
opponent's 80; at 10:06 she lost 49 to 24.

**Game clock.** Game time is read off the replay's clock: each character is cut out, scaled to
a fixed size and matched against digit shapes learned from video whose time was known (and
shipped with the package, one set per channel font). A video in an unfamiliar font adapts
by itself. A loose majority vote gives a first offset, the video's own digits are learned
with it, and a strict re-read has to agree. Learned from one video of a second channel, the
new font read the other 19 with every offset right (checked by eye on three). A colon is told from a "1" by shape, not width. On the held-out
half of the training replay it read 821 of 960 seconds right, 2 wrong and 137 not at all
(something bright over the clock); for a whole video only the offset matters, and the value
most readings agree on was right to the half-second frame. 41 readings take 3.5 s.

**Minions.** Minion bars are champion bars in miniature -- no level box, no 1000-health line,
about 41 x 3 px at 720p -- and a thin bar just under a champion's is its mana bar, not a
minion. Each laning moment counts your minions and theirs near you, and each trade records
the wave edge it started with.

**HUD panel.** Replays show the followed champion's panel at the bottom left. From it each
moment records mana, the level, and which of Q, W, E, R and the two summoner spells are ready.
A slot on cooldown is drawn dark with white seconds over it; how bright "ready" is depends on
the icon, so each slot is judged against its own bright level over the video. Levels are
counted from experience-bar resets (a reset has to hold for a second reading, so one misread
frame isn't a level-up). On the training replay all 54 slots checked by eye across 9 frames
were right, and every level-up checked against the screen landed on its frame. When the
panel's bars all vanish for at least 9 seconds the champion is dead. The shortest death
timer is about 10 seconds, and shorter blanks are misreads; on the second channel's replays
they had doubled the apparent death rate.

**Minimap.** The minimap draws the camera's view as a white rectangle, and replays keep the
camera on the followed champion, so its centre is that champion's place on the map, every
frame, without identifying an icon. Edges broken by icons are joined, and a rectangle cut off
by the map's border is placed from the edge that shows. A line pixel is plain white, or
clearly brighter than the pixels just across the line. Some channels draw the rectangle
dimmer, and top lane is pale terrain. The position was found in 90% of frames on the first
replay and in 92–95% on a second channel's (74% in one top game). From it: how deep into the lane the champion stands (-1 at their own
base, +1 at the enemy's) and whether they're in base.

**After each trade.** With those, every trade records the state it started in (level, mana,
which abilities were ready, depth) and what followed: a death within 10 seconds, a trip back
to base within 45 (a recall it forced), or the opponent leaving the lane low. Your own
recordings have the in-game HUD, not the replay's, so for them only minions are read.

## Learning from gameplay videos

```bash
riftwatch videos ingest "D:/replays"           # everything below in one go, then: which files are safe to delete
riftwatch videos add "D:/replays"              # register a folder (or files); safe to repeat
riftwatch videos process                       # read new videos into the archive, analyse every video
riftwatch videos archived                      # which files are fully archived: safe to delete
riftwatch videos list
riftwatch videos stats --role top              # how the library's players trade
riftwatch videos add mygame.mp4 --view player --match NA1_5653891812   # your own game
```

Videos are registered once (by a fingerprint of the file, so a moved file is the same video)
with champion, opponent, role, region, tier and patch read from names like "IRELIA vs
RENEKTON (TOP) NA Grandmaster 26.1" or "(Pro) Yunara ADC vs Zeri - KR Grandmaster Patch
26.20".

**You don't keep the videos.** Processing a video reads it once, over the whole game, and
stores everything in Postgres (`vision/archive.py`).

- **Readings.** Every reader's output four times a second: every champion and minion health
  bar, the followed champion's panel, the minimap camera, the clock, and all ten champions'
  health, resource, ultimate and summoner spells from the side columns. That's about 600 KB
  for a 28-minute game.
- **Snapshots.** Small JPEG crops of what no reader understands yet: the minimap every 2
  seconds, and the scoreboard and top bar every 10 seconds (CS, KDA, items, gold, kills,
  towers). That's about 16 MB a game.

Every later step rebuilds from the archive: trades, situations, features and the brain. So
improving the analysis or the model never needs the video again, and an analysis change
re-runs on deleted videos from their archive. `videos archived` (and the end of
`videos ingest`) checks each archive covers the whole video and says which files are safe to
delete. A 28-minute 720p game reads in about 6 minutes.

## The laning brain

```bash
riftwatch brain check                  # which videos are fit to learn from, and why not
riftwatch brain train                  # cross-validate, select, calibrate, bag, explain, save
riftwatch brain status                 # the current brain: every head's held-out score
riftwatch brain explain                # model comparison, importance, learning curve, patterns
riftwatch brain review 12              # judge one processed video's laning
riftwatch brain list                   # every saved brain; brain use <version> to switch back
riftwatch brain dataset                # the situations with features and labels, for your own analysis
```

The brain is what RiftWatch learns from high-elo replays (`src/riftwatch/brain/`). Every
moment a player stands within trading range of their lane opponent, outside a trade, is a
*situation* -- about 150 per game on the training replay. Each one carries 40 features in 14
groups: both health bars and the gap, spacing (distance, closing in or apart, seconds in
range), the wave, other enemies close by, momentum (who lost health in the last 3 and 10
seconds), history (seconds since the last trade, how it went, the game's trades so far), and
from replays mana, which abilities and summoner spells are ready, the level and seconds since
the last level-up, and lane depth; plus role and champion. Only the past goes into a
situation's features.

From replays, the side columns add team awareness (`brain/team.py`). The followed champion
is found among the ten by matching its panel health against each side bar. Each moment then
gets the lane opponent's health even off screen, whether their ultimate and summoner spells
are up, both junglers' health, how many champions are dead on each side, and the team health
difference.

Seven heads answer questions about a situation:

| Head | Question |
|---|---|
| `trade` | does a high-elo player start a trade within the next second? (the policy) |
| `traded_on` | does their opponent start one on them? (the threat) |
| `trade_won`, `trade_net` | for trades started from here: won or not, net health |
| `swing_10s` | how the health difference moves over the next 10 seconds |
| `died_15s`, `back_45s` | dying within 15 s; back in base within 45 s |

Training (`brain train`) works like this:

- **Held-out games.** Every head is judged by grouped cross-validation: each game's
  situations are predicted by models that never saw that game, and every game weighs the same.
- **Model selection.** Gradient-boosted trees at three settings, a neural network (a
  two-layer perceptron), and a blend of the best of each compete on held-out loss for each
  head. Averaging two kinds of model cancels some of each one's mistakes. The card records
  every candidate's score.
- **Weighting.** Every game weighs the same, adjusted for recency: a game 10 patches old
  counts half, because the game changes. Higher tiers count a little more.
- **Conformal intervals.** Number-valued heads report the range their held-out errors stayed
  within 80% and 90% of the time.
- **`brain needs`** says what to add next: roles with too few games, roles where every game
  is one champion, and heads short of examples, with roughly how many games they need.
- **Usable or not.** A head is usable only if it beats the base rate by at least 1% and does so
  in most folds. The coach never quotes a head that isn't usable.
- **Calibration and bagging.** Probabilities are calibrated (Platt scaling). Candidates are
  compared, and heads judged, after cross-fitted calibration: each fold is calibrated on the
  others only. The final model is an ensemble over games resampled with replacement, whose
  spread is the brain's uncertainty.
- **Two variants.** Full features are used for replays. Basic features (no HUD panel or
  minimap) are used to judge your own recordings.
- **Role models.** A role gets its own model once it has 10 games, and keeps it only if it beats
  the pooled model on that role's games.
- **What it learned.** Feature-group permutation importance, a learning curve (is more video
  still helping?), and patterns in plain words. Patterns are controlled comparisons, e.g.
  "high-elo players start trades 2.1x as often with the ultimate ready as with it on cooldown,
  other things equal". A pattern is kept only if every bagged model agrees, its feature group
  improves held-out predictions in most folds, and the raw data doesn't point the other way.

Every trained brain is kept under `out/ml/models/brain/<version>/` with a model card
(`card.json`). The newest becomes current, and `brain use` switches back. Training refuses
with fewer than five games.

On a synthetic library of 8 games with planted habits, the brain recovered every habit and
nothing else. The planted habits: trade when ahead on health, with the ultimate up, or with
the bigger wave, and win more of the trades started ahead or with the ultimate up. It found
3.1x, 2.1x and 1.7x as many trades, and 74% vs 58% and 72% vs 60% of trades won. It marked the
heads with no planted signal (threat, trade net, health swing) as unusable. A pattern from a
feature with no real effect ("another enemy close by", 1.3x) was caught by the held-out
importance gate. The full training took 100 seconds on a 16-core PC: 5 folds, 5 candidates,
5 bags, 14 head/variant pairs, run side by side in worker processes.

**First real training (21 high-elo replays: 5 each of top, jungle, mid and ADC, plus one
more top game).** It yielded 5,805 situations. A situation is any moment the two laners are
near each other: both on screen, within 0.65 of the screen height. That is wide enough to
cover a ranged champion's spacing; the close trading range alone gave a third as many and
left ADCs and mages almost out. Training took about 4 minutes. Held-out scores on games the
brain never saw:

| Head | AUC (top / jungle / mid / ADC) | Usable |
|---|---|---|
| `trade` | 0.72 (0.74 / 0.68 / 0.73 / 0.71) | yes |
| `traded_on` | 0.69 (0.67 / 0.64 / 0.74 / 0.69) | yes |
| `back_45s` | 0.71 (0.68 / 0.66 / 0.74 / 0.76) | yes |
| `died_15s` | 0.54 | no |
| `swing_10s` | R² 0.00 | no |
| `trade_won`, `trade_net` | | skipped: about 25 trades with a readable moment before them |

What drives the trade decision is spacing (46%), the trade history (28%) and mana (16%). Two
patterns passed every check. Opponents start trades on high-elo players 2.9x as often at
close range as at the edge of range, and the players start them 2.1x as often. The learning
curve is still falling at 17 training games, so more videos will help.

`brain review` and the coach judge one of your processed game videos. They compare how many
trades high-elo players would have started in the spots you stood in with how many you did,
and find key moments, each with the reasons behind the brain's view:

- trades high-elo players would have taken that you didn't
- trades you started from spots they rarely trade from, which went badly
- trades the opponent started after seconds the brain rated as dangerous
- trades you started and died right after

When your video is linked to its match, the coach's review of that game gets these as evidence
next to your trades from the video and the library's stats.

Trees and a small network suit a library of tens of games. A sequence model (a transformer
over the raw four-a-second readings) becomes worth adding with a few hundred.

## Draft assistant

`/draft` (`web/draft.py`, linked as **Draft** in the header) ranks champions for your role during
champ select. Riot's public API doesn't show champ select, so you type the bans and picks as
they happen (RiftWatch never reads the game client); results update as you type and the draft
survives a reload. With your Riot ID it also uses your pool and playstyle.

Each candidate (banned and picked champions left out) gets an expected win chance built by
adding effects in log-odds, each measured from stored ranked games and pulled towards "no
effect" when the games are few:

1. **strength:** the champion's win rate in the role at your rank (all ranks under 2,000 games)
2. **lane:** its record against the enemy laner, relative to its own overall rate so strength
   isn't counted twice (the enemy's role is taken from what you enter, or guessed)
3. **with your team, against theirs:** per-pick records, pulled hard to zero and capped
4. **team composition:** what it does to your damage mix and frontline, from how real teams
   have done (teams under 25% magic damage won 43.7%, balanced ones 50-51%; 0, 1 and 2 tanks
   49.4%, 50.4% and 51.3%), scaled by how much of the comp is known. The draft predicts little
   in solo queue (an AUC of about 0.52 from the draft alone, 0.54 for the win-probability
   model in the first two minutes), and the page says so
5. **comfort:** the measured experience curve (49.7% on a first game, 52.5% from the tenth)
   plus your Swing on the champion against everyone else's on it
6. **playstyle:** your record on the champion's class against your own average

Picking the best of about 90 candidates rewards lucky small samples, so shrinkage is strong and
a champion needs 30 games in the role to be ranked: top picks land around 58-64%, not 70%.
Each suggestion shows its breakdown in points with the records behind it ("40-25 against
Ahri", "188 games on it; Swing +5.1 a game vs +1.4 typical"), alongside what the teams need
("the enemy is 71% magic damage so far: magic resist will matter"), your pool and the worst
matchups to avoid. `GET /api/draft/suggest` returns the same as JSON.

## Swing in the AI coach

When the win-probability model is loaded, coaching gets Swing evidence
(`coach/swing_evidence.py`), under the same grounding check as everything else:

- **one game:** the player's Swing by part and rank in the game, and their costliest moments and
  biggest plays: the team's chance before and after, the player's share, the Shapley split of
  the jump, its leverage, and for a death the damage sources, timer, gold held and what the
  enemy took before they respawned
- **recent games:** the Swing rating with its margin, each part against the role average, and
  the costliest death habits against the role's typical cost per game

Without the model, coaching is exactly as before. The prompt version is part of the cache key,
so cached coaching was regenerated.

## Your plan

The profile overview has a **Your plan** panel (`web/plan.py`) that picks one thing to work on.
The candidates are the five costly death habits and the five parts of Swing, all measured the
same way: points of win chance lost per game. Over the last 20 games, each game is compared
with the typical player in that game's own role, so switching roles stays fair. The focus is
the candidate costing the most beyond typical.

- **Target:** the role's typical level when the gap is 2 points or less, otherwise halfway
  there; for a habit also as deaths per game (using the player's own cost per death)
- **Chart:** cost per game in blocks of 5 games against typical and the target
- **Trend:** the last 10 games against the 20 before, with a rough 95% margin: "getting
  better", "getting worse" or "no clear change yet" (nothing under 20 games)
- **Examples:** the three recent moments where it cost most, linked to their games, and a tip

Other candidates above typical are linked (`?plan=<key>`). The panel stays hidden until the
player has 5 games with stored Swing from the current model.

## Pre-game prediction

The live-game tab and the multi-search lobby show each team's chance before the game
(`web/pregame.py`). Three parts are added in log-odds:

1. **draft:** the win-probability model at minute 0 for the two line-ups
2. **players:** each player's Swing rating (empirical Bayes, against their role). A rating is
   points of win chance added per game, so a rating gap of D is about 0.04 × D in log-odds
   near 50%. Unknown players count as average, with the spread of true ratings as their margin
3. **comfort:** the experience curve on the champion against the overall rate, halved because
   the rating already holds part of it

Backtest (`python -m riftwatch.web.pregame`, saved to `out/ml/models/winprob/pregame.json`):
every stored game is predicted from ratings built only from each player's *earlier* games.
On 14,555 games with at least one known player (3.7 a game on average):

| Prediction | Log loss | AUC | Leans 5+ points: says / right |
|---|---|---|---|
| Coin flip | 0.6931 | 0.500 | |
| Players' ratings, raw | 0.6919 | 0.532 | |
| Players and draft, raw | 0.6892 | 0.550 | 57.5% / 54.3% |
| **Calibrated (used)** | **0.6895** | **0.548** | **57.7% / 56.3%** |

Added raw, the parts are overconfident where it matters: when the prediction leaned 5 points
or more it said 57.5% and was right 54.3% of the time. So the backtest also fits how much each
part is really worth by logistic regression (the ratings, the draft and blue side), and scores
that on the half of the games it wasn't fitted on (each half in turn). The ratings turn out to
be worth 0.69 of the raw slope and the draft 0.89, and blue side is worth nothing to speak of
(-0.01 log-odds). Calibrated, it says 57.7% and is right 56.3%, on 3,804 games. Under wp3 the
draft was worth only 0.49 of its raw log-odds and raw scored 0.6924, worse than the ratings
alone: the model's opening chance was too sure of itself, which wp4's early calibration fixed
(see "The opening minutes"). Raw and calibrated now score about the same overall (0.6892 and
0.6895), and calibrated stays because it's honest where it leans. The live and lobby
predictions use the fitted weights (`fit` in `pregame.json`). The page shows the backtest and
says that most of a solo-queue game is still decided in the game. Matchmaking is built to make games close to a
coin flip before they start, so a small edge is about what you'd expect.

## Live-game scouting

```bash
riftwatch scout "Name#TAG" -r na
```

Looks up the game a player is in right now (spectator-v5) and shows, for all ten players:
solo/duo rank and season win rate, their last 10 ranked games (record, average K/D/A, main
role), how many ranked games they have on the champion they picked, and their mastery points
on it, plus short notes like "new to Qiyana", "plays mostly Swain" or "lost last 3". On the
website it's the **Live game** link on a player page.

Recent games are downloaded once into the same match cache everything else uses, without
timelines. The first scout of a lobby takes about a hundred requests. Scouting it again
mid-game, or the next game with the same duo, takes about thirty.

It only shows public facts available before the game starts, like the loading-screen tools
players already use. It never reads the game client and doesn't give advice during the game.

## Configuration

`.env` (see `.env.example`):

| Variable | Default |
|---|---|
| `RIOT_API_KEY` | required for anything that calls Riot |
| `RIFTWATCH_DATABASE_URL` | `postgresql://riftwatch:riftwatch@127.0.0.1:5432/riftwatch` |
| `RIFTWATCH_DEFAULT_REGION` | `na` |
| `ANTHROPIC_API_KEY` | optional; without it `coach` uses the offline template coach |
| `RIFTWATCH_COACH_MODEL` | `claude-sonnet-5-5` |
| `RIFTWATCH_COACH_EFFORT` / `RIFTWATCH_COACH_THINKING` | `low` / `adaptive` |
| `RIFTWATCH_KILL_HOTKEY` | `ctrl+alt+k` |

## Tests

```bash
pytest
```

Database tests need a disposable Postgres (they wipe it) and are skipped unless
`RIFTWATCH_TEST_DATABASE_URL` is set; CI always runs them. Watchdog tests that use real
windows run on Windows only.

To look at pages without opening a browser, `tools/screenshots.py` shoots them in headless
Chromium at desktop and phone width and reports console errors, failed requests and anything
that makes a page scroll sideways:

```bash
pip install -e ".[shots]"
python -m playwright install chromium
python tools/screenshots.py / /champions /players/na/Name-TAG --theme both
```

Without `--url` it starts the site from the checkout on a free port; the PNGs land in `out/shots/`.

Commits are checked by `.githooks/pre-commit`, which refuses a commit whose author or
committer doesn't match the repo's `user.email`. Enable it once per clone with
`git config core.hooksPath .githooks`.

## Legal

RiftWatch isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot
Games or anyone officially involved in producing or managing Riot Games properties. Riot
Games, and all associated properties are trademarks or registered trademarks of Riot Games,
Inc.

### Public search and match review

Set `SITE_DOMAIN` to the bare production hostname (without a scheme or path) in the
environment used by the web server or Docker Compose. Recreate the web service after
changing this setting. Confirm that HTTPS works and that `/robots.txt` points to
`/sitemap.xml` on the intended host before submitting the sitemap in Search Console.
Without a valid hostname the service omits canonical URLs and returns 404 for the sitemap.
The sitemap lists reference pages and champion pages. Player and match pages carry
a noindex directive. These indexing preferences do not restrict access to the pages.

The example at `/lol-match-review` uses an illustrative series with a 23 percentage
point change at 24:00. On a real game, open Win chance and use the slider, arrow
keys or turning point button to inspect the estimate at a particular time.

### Compare Swing candidates

Run `python tools/compare_swing.py out/ml/winprob_dataset_v7.npz` with the project
environment and a trusted local catalog beside the dataset. This is a reduced
experiment with two networks per ensemble, a fixed penalty and 7,500 games by
default. It compares both state and stacked candidates with and without objective
constraints. It never replaces the deployed model. Use calibration games for
selection. Keep the test split for reporting and use fresh games to validate
any follow-up changes. Each objective can produce two team perspectives.

To collect ranked timelines, run `python tools/collect_ranked.py` from the project
root with the database running. The target is 200,000 ranked timelines across
patches. Create `out/stop-collection` for a stop after the current batch. Remove
the marker before resuming. Do not start another copy while a job is active.

The December 22, 2026 v7 pilot used 1,125 test games out of 7,500 and 48,230
objective perspectives. The constrained stacked candidate scored 0.29% backwards
compared with 24.61% for the unconstrained stacked candidate. Both rounded to
0.5062 log loss. Expected calibration error rose from 0.0116 to 0.0125.
These are pilot measurements. The deployed wp4 artifact was not evaluated or
replaced by this run.

### Match honours and wp6

Match history and the scoreboard use the same ten participant rows. MVP and ACE
go to the highest performance score on the winning and losing teams. Ties use
the lower participant ID, including in season recaps. Remakes and incomplete
scoreboards receive no honours. Select a contribution tag for the underlying
numbers. A player can show up to two in the priority order below.

| Tag | Requirement |
| --- | --- |
| Untouchable | Zero deaths and at least eight kills plus assists |
| Vision leader | Team-high vision, at least 15 total and 1.5 per minute |
| Damage carry | Team-high damage to champions and at least 30% of team damage |
| Playmaker | Team-high assists, at least ten |
| Finisher | Team-high kills, at least ten |
| Always there | At least 75% kill participation in a team with ten or more kills |
| Farm leader | Team-high CS, at least 8 per minute over ten or more minutes |

Tied leaders can share contribution tags. Players without a qualifying tag or
honour see their score rank within their team. These are descriptive rules,
independent of the win probability network.

New wp6 training runs compare phase Platt scaling against two monotone splines
when the calibration split has at least 1,000 games. Two-fold cross-fitting by
game selects the lowest log loss for each network. SmoothSpline uses four times
the regularization of the first spline. Each spline uses positive
slopes, a penalty toward the original log odds, and a penalty on differences
between neighbouring game phases. Smaller datasets use the previous curve.
Existing artifacts retain their original calibration until explicitly retrained.

Reproduce the reduced experiment in a separate directory with
`python tools/evaluate_calibration.py out/ml/winprob_dataset_v7.npz --candidate-dir out/wp6-pilot`.
Use the same frozen v7 file to reproduce the split. The script excludes the
7,500 games from the prior pilot, trains two 32/16-unit networks on 13,537 games,
and uses 2,901 each for calibration and testing. All curves see identical raw
predictions. Phase Platt, spline and SmoothSpline respectively scored 0.504598,
0.504426 and 0.504407 test log loss. Calibration error at minute 30 and later
was 0.02196, 0.01918 and 0.01755. The paired game bootstrap interval for
the change between splines includes zero. SharedSpline is an offline comparison only. These are small offline differences. Compare the
full model on newly collected games before replacing the deployed artifact.

In Win chance, select a key play or tap a numbered chart marker. The controls
show the change in Blue's chances and let you compare the play with the state
one minute earlier. The public /lol-match-review example uses illustrative data.
