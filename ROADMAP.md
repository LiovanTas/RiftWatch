# RiftWatch roadmap

## Active development order (2026-12-23)

Use the user-supplied nine phases in order. Continue to the next available task
without waiting for confirmation. Apply verified changes automatically where
the workspace permits. Keep collection independent. No scraping. Do not promote
research models based on an offline result alone.

1. Validate data quality and reliability. Next evaluate regional and rank coverage.
2. Extend RiftScore and evidence-backed honours. Validate role weights and phase scores.
3. Evaluate sequence models on later patches. Keep calibration separate from action thresholds.
4. Improve profiles, mobile navigation and accessibility. Preserve filters across visits.
5. Connect recurring habits, weekly skills and practice goals with the decision review.
6. Label inferred movement explicitly. Extend recorded event and teamfight breakdowns.
7. Rank champion pools with shrinkage and check draft recommendations against holdouts.
8. Track coverage and latency. Add deployment health checks, backups and public guides.
9. Evaluate offline policies and align authorized local footage with match timelines.

## Working checkpoint (2026-12-27, base 5803bf5)

The development server reads the shared workspace. The installed checkout and
its long-running training worker are separate. Performance and Progress use
stored solo matches by role, draft-adjusted phase contributions where covered,
five-game review links, and explicit sample gates. Death review uses the last
snapshot before each event. The offline pre-action risk pilot shifts the stored
outcome label one minute forward to align it with the current snapshot.
Champion practice and draft pool evidence are role-specific. Compare two picks
including personal picks. Direct matchup records are descriptive only.
The 16.24 holdout showed higher Brier loss in every role when the lane term
was included. Under 30 games is marked as a limited sample. Performance compares minute-15 gold with
role baselines at 150+ games per champion, independently of RiftScore.
Run tools/lane_validation.py on the role parquet directory for grouped five-fold
validation. Of 3,589 paired games per role, 565 to 1,347 qualified. Jungle MAE
fell from 1,180.8 to 1,129.5 gold. The snapshot files lack chronological order.
tools/collection_coverage.py checks seed yields against completed database
deltas. Seed tier is not the participant rank. The ten reconciled batches
through 66,600 yielded 3,184 games across KR, EUW and NA.
Dec 27 passed 100,000 ranked timelines toward 200,000. After a rejection,
web/collection.py retries once per fresh .env save. The replacement key worked.
The collector report keeps the last verified total during downtime and clears
obsolete key warnings after successful downloads. Champion board and table
support same-role comparisons, Wilson intervals, sample filters and shared links
(champions.html, tier.js, site.css). 204 regression checks passed, 60 skipped.
Chromium fixtures passed at 360 and 1440 px.
Profile map filters now recalculate zone shares for the selected phase and
event type, with a density view and distinct game counts (mapview.py, site.js,
site.css, profile.html, test_map_filters.py). Live HTTP checks timed out.
Teamfight review now shows credited K/D/A, kill order and both teams' shutdown
gold. Only complete ten-player snapshots within 65 seconds of the fight boundaries
support the map-wide lead comparison. The 23 focused tests passed including
Chromium at 360 and 1440 px (mapview.py, site.js, site.css, test_fight_review.py).
Phase 7, champion items 1-10 (stats/champions.py, web/site.py, champion,
tier and matchup templates, tier.js, site.css). Regional filters, purchase-based
build pairs, opponent first items, six-rune combinations, three-level openings,
minute-15 matchup coverage, counters, duos, a difficulty proxy and one-trick
cohorts are in the workspace. Recommendations require 20 games and use 40
prior games. The experience gap compares player averages in sampled histories.
It is descriptive only. Regression run 219 passed, 60 skipped, including guide,
region and replay fixtures. Workspace startup confirmed. Live HTTP timed out.
Phase 7 items 11 and 12 now show median legendary item
timings, matched damage windows and linked patch records with Wilson ranges
(stats/champions.py, web/site.py, champion.html, _power_chart.html, _patch_history.html,
site.css, test_champion_power.py). 35 focused tests passed, 41 skipped. Live HTTP
timed out. The comparisons are descriptive. Phase 7 item 13 records only match, champion,
observation time and mastery band from existing solo scouting responses in
out/scouted-mastery.sqlite3 (scout.py, stats/mastery.py, stats/champions.py,
web/templates/_mastery.html). No historical backfill. Rates require 20 games
per band and a reading at least one minute before game end. Next verify real
scouted matches as they arrive.
Dec 27, base 5803bf5. Phase 7 items 14-15 and draft items 1-8 now include
practice suggestions, a three-pick role pool, team strengths and gaps, damage
mix, engage and disengage clues, frontline, CC, duration splits, pairings and
counter records (web/draft_lab.py, web/draft.py, web/site.py, draft.html,
draft.js, site.css and tests/test_draft_lab.py). Loaded 60,000 observations
and 173 spell kits. These descriptive indicators stay outside model scoring.
Draft suite and regressions 94 passed, 43 skipped. Browser fixtures covered
360 and 1440 px. Verified a live mid draft with Ornn and Xerath in the in-app
browser.

2026-12-27 draft and design checkpoint
- draft_lab, pregame, draft and draft.js show side-averaged minute-zero estimates
  for complete covered lineups, conditional fight plans and personal pool fit.
  Estimates stay separate from rankings. Installed model recognized 173 champions.
- Header, footer, match rows and site CSS/JS update branding, type, spacing,
  both themes, cards, focus/touch explanations and portrait/item fallbacks.
- 79 passed, 43 skipped. Browser fixtures at 360 and 1440 px included both
  partial and full drafts. Direct localhost check timed out after startup.
- Navigation checkpoint 2026-12-27 against 5803bf5. Changed static/site.js,
  static/site.css, base, _header, error and profile templates. Added motion
  preferences, retry and recovery actions, mobile navigation, dialog focus
  handling and region-filtered autocomplete with device fallback.
- tests/test_navigation.py covers 320, 390, 861 and 1440 px. Regression suite
  71 passed, 41 skipped. Fixture screenshots checked. Local HTTP timed out.
- Next review recent searches and favorites, then sharing and saved filters.
40 targeted tests passed, 42 skipped. Live PostgreSQL evaluation completed.
Run tools/coverage_report.py for the cached validation (web/coverage.py).
At 100,066 timelines, training on 16.21-23 and testing on blue side in 16.24
reduced minute-15 MAE by 24.0 to 35.2 gold vs even. Compared with the pooled
model, a seed-tier adjustment helped only TOP (+1.1 gold), worsening the
other four roles by 0.2 to 0.6 gold. Keep pooled weights. Seed tier describes
the player used to sample each match. Lane checks refresh on patch window
changes or at each additional 100k timelines on workspace startup.
web/rating_check.py
compared base weights vs equal weighting for the next recorded same-role win
on 43,132 player-role pairs. AUC differences below .002 in all roles. Keep
RiftScore descriptive and unchanged. Both holdouts cache by patch window.
Performance champion practice uses prior five valid games and latest five,
with role-specific suggestions and example links (_performance.html, performance.py).
Performance tracks three five-game blocks. Plan links repeated habits to
recorded pre-death snapshots. Map replay lists objectives after fights.
The dated ExtraTrees pilot used 318 games for training on 16.22, 135 for
tuning on 16.23, and 180 for testing on 16.24. Macro F1 rose for all roles
and accuracy fell by 0.6 to 0.9 percentage points. Production unchanged.
The local training dashboard shows the two experiments and log freshness.
The development server runs the action pilot only when out/run-action-pilot
exists before startup. It consumes the marker and saves aggregate results only.
Run tools/database_backup.py from the installed checkout for a space check.
Use --create to dump to out/database-backups and verify the archive with
pg_restore. Use --verify PATH to recheck an archive. This does not test a restore.
Use --restore-drill PATH for a network-isolated disposable PostgreSQL 17
restore and check for orphan timelines. Simulated tests only. Docker pipe
access denied here and no local archive was available.
The workspace collector runs only with out/collect-ranked.enabled and no stop
flags. It shares the existing PostgreSQL lock, checks .env every 15 seconds
after rejection, and writes sanitized collection-status.json and aggregate logs.
Keep Workspace-RiftWatch running. Progress now refreshes the stored total on
regional updates at most every 30 seconds and counts feature extraction steps.
Phase 9 reran tools/policy_pilot.py across all roles on the undated early
snapshot dataset (3,137 fit games and 785 test games). Effective game counts
604 to 720. No stable direction across propensity floors 5%, 10%, 15%, 20%.
The local training report displays the sensitivity checks. No model promotion.
Replay alignment rejects flat curves, high errors and competing offsets.
Synthetic tests passed. Validate thresholds on authorized clips before use
for training. Unaligned JSON uses video time explicitly.
The 180-game calibration pilot reduced loss for jungle and support, raised
loss for top and middle and left bottom unchanged. No promotion. Validate
on another patch and repeat the restore drill when Docker access is available.

## What we borrow from existing stat sites

Looked at op.gg and lolalytics (Sept 2026, patch 16.19) to decide what "rank-matched" and
"per-minute" should mean here.

| Site | What it does | What RiftWatch takes from it |
|---|---|---|
| **op.gg** summoner page | Search by Riot ID + region, an explicit *Update* button, per-champion CS/min / KDA / win rate, role share, and **"recent 20 games vs season"** deltas | Riot ID + region as the only user input; on-demand sync instead of polling; recent-vs-older comparison for the coach |
| **lolalytics** champion page | Every number is partitioned by **tier bucket**, **patch**, queue and role, and printed **next to its sample size**; win rate shown as a **delta vs the average** | Baselines keyed on tier bucket, role, champion and patch window; every baseline carries `n`; feedback phrased as percentiles and gaps to the median |
| **Mobalytics** (from memory) | Grades players across skill areas | Findings grouped into a few coaching areas instead of 40 raw metrics |

What none of them do, and RiftWatch does: judge a player **minute by minute** against people at
their own rank in the same role, and hand an LLM *only* those computed comparisons so its advice
can't invent numbers.

## Built

- [x] Riot API layer: per-region and per-endpoint token-bucket limiter that learns limits from
      headers, HTTP client that waits out 429s and retries 5xx, endpoint wrappers, Data Dragon
- [x] Postgres cache: matches and timelines downloaded once, rank snapshots, parallel downloads
- [x] `sync`, resumable `backfill`, cache hit-rate reporting
- [x] Per-minute features and ~40 per-game metrics, validated against real timelines
- [x] Rank-matched baselines from a ladder crawler (recent games only), with fallbacks
- [x] Percentile scoring and recent-vs-older trends
- [x] Grounded coach on Claude Sonnet 5.5 with prompt caching, a grounding check, and answers
      cached in Postgres; offline template coach
- [x] Terminal and self-contained HTML reports (per-minute charts, scorecard, deaths timeline)
- [x] Windows black-screen watchdog with a global kill-switch hotkey
- [x] Speed pass on both read and write paths (numbers in the README)
- [x] Website: JSON API, search, player and match pages, Update as a background job with
      progress, coaching on request (numbers in the README)

## Next: the website

The CLI is the engine; the website is a thin layer over it. The read path is already built
for this: a 20-game report is 47 ms from Postgres, and repeat coaching is a cache read.

- [x] **JSON API** over the existing pipeline, pooled connections, no raw Riot JSON on a request
- [x] **Background sync jobs** with progress, one shared rate limiter, and an update cooldown
- [x] **Coaching on request**, cached after the first time
- [x] **Pages**: search, player page, match page
- [x] **Fair queue across users**: workers take the next job from whoever has the least running
- [x] **Coaching streams to the page**: each point appears once it is written and passes the
      grounding check; the validated final answer replaces the preview
- [x] **Jobs in Postgres** (claimed with `FOR UPDATE SKIP LOCKED`, retried if a worker dies), so
      several server processes can share the work
- [x] **Baseline refresh** (`riftwatch refresh`): tops up every rank bucket on the live patch and
      rebuilds baselines; schedule it daily
- [x] **Sessions**: late-session and after-loss patterns, compared within sessions so day-to-day
      form can't fake a fatigue effect; CLI, page, API, coach evidence when clear
- [x] **Progress over time**: weekly standing and areas against a fixed yardstick, a trend
      called only past two standard errors, rank snapshots; CLI, page chart, API
- [x] **Champion pool**: per champion and role, average standing against the player's rank,
      areas, and a stronger/weaker call only when the gap beats the noise; CLI, page, coach
- [x] **Coach evaluation** (`eval-coach`): grounding, faithfulness, coverage, cost and latency
      on a seeded sample of games across ranks and roles; led to the death-totals evidence item
- [x] **Deploy prep**: Docker image (migrations on start, several workers), per-visitor
      limits in Postgres with `429`/`Retry-After`, a daily LLM coaching budget, Riot's legal
      notice, gzip and security headers, a deploy guide
- [ ] **Production key.** A public site needs a registered Riot product and a production API
      key; development keys are for personal use and expire daily.

## High-elo models

- [x] High-elo crawl: Challenger, Grandmaster and Master games from NA, EUW and KR at once
- [x] Situation / decision / outcome examples for all five roles, with player-known features only
- [x] Decision and outcome models per role, evaluated by game against baselines
- [x] Advisor: key moments in the player's games, fed to the coach and shown in the review
- [x] Objective timers as features (dragon, grubs, herald; spawn rules measured from 16.19 games).
      Measured gain was tiny (jungle 53.0% -> 53.4%): with one snapshot a minute the decision
      models are at their ceiling, so further gains need finer-grained data, not more features
- [x] Champion-specific comparisons: role baselines shifted by a champion effect pooled
      across tiers, tested against held-out tiers

## In-game data

- [x] **Live recorder** on Riot's Live Client Data API: own health, gold, items and events every
      second, linked to the match afterwards; trades, recalls and deaths in the review and coach
- [ ] **Enemy health from the screen** (computer vision on health bars) to see both sides of a
      trade. Built: bar detector, video scanner, alignment to game time by matching your own
      health curve, accuracy check against the recorder (`riftwatch vision`). Calibrated on a
      real 720p replay: 70% coverage, median error 0, 90% within 4.3 health points against the
      HUD panel; false bars cut by the level-box check; a 32-minute video in 54 s.
- [x] **Laning from video** (`riftwatch vision --lane`): trades with the lane opponent (who lost
      what, who started, skirmish or not) and spacing, checked frame by frame on a real replay
- [x] Game clock read off the replay HUD (offset right to the half-second); minion bars and
      wave edge at each trade
- [x] **Video library and laning models** (`riftwatch videos`): add, versioned processing,
      stats, situation dataset, decision and outcome models held out by game, coach evidence
      from your own game videos against the library and the model
- [x] Replay HUD panel and minimap: mana, level, which abilities and summoner spells are ready,
      map position, lane depth, in base, dead; each trade's starting state and what followed
      (death, forced recall, opponent leaving low), in the stats, the models and the coach
- [x] **The laning brain** (`riftwatch brain`): 40 features in 14 groups with recent history,
      seven heads (trade policy, threat, trade outcome and net, health swing, death, recall),
      grouped cross-validation, trees vs neural network selection, usable-only-if-it-beats-base,
      Platt calibration, bagged ensembles, role models, importance, learning curve, patterns in
      words, versioned registry, video review with key moments and reasons, coach evidence
- [x] First real training: 21 high-elo replays across top, jungle, mid and ADC; per-role held-out
      scores; self-adapting clock fonts; minimap line detection; 9-second death rule
- [x] Whole-game video archive in Postgres (every reader 4x a second, all ten champions from the side
      columns, minimap/scoreboard snapshots) so videos can be deleted; `videos ingest`; team-aware
      features; trees+network blend; patch/tier weighting; conformal intervals; `brain needs`
- [ ] Readers for the archived snapshots: champion icons on the minimap, CS/KDA/items/gold from the
      scoreboard; a mid/late-game brain from the whole-game readings
- [x] **Public website in the mould of op.gg/u.gg**: search with autocomplete, profiles, match history with
      expandable scoreboards, builds, skill order, runes and gold graphs, champion tier list and
      champion pages, leaderboard, live game, AI coach tab, dark/light themes, mobile layout
- [x] Website insights: did-well / could-improve notes per game (vs the game, the lane opponent and
      the rank), recurring patterns, a minute-by-minute map against high-elo choices, lobby lookup,
      grounded AI matchup explanations, and a tier board that reads recent patch notes
- [ ] Fetch patch notes automatically (today `stats/patch_notes.json` is updated by hand)
- [ ] A sequence model (transformer over the raw readings) once the library has a few hundred games
- [ ] Fill the library: high-elo videos per role (and your own games, linked to their matches);
      then tie bars to champions and read the player-view HUD clock

## Later

- [x] Build timing: first and second legendary items and boots, against players at your rank
- [x] Live-game scouting via spectator-v5: rank, recent form and champion experience for
      all ten players, from the shared match cache (CLI and a website page)
- [x] Matchup-specific lane comparisons: lane strength per champion and role, leads judged by
      strength(you) - strength(opponent); exact-pair tables tested and found to add nothing yet
- [x] Normal draft and ranked flex games: synced and coached alongside solo/duo, scored against
      the solo/duo baselines for the player's rank, flex rank as fallback (draft and ranked only)

## Riot API facts we design around

- **Routing:** account-v1 and match-v5 use *regional* hosts (americas / europe / asia / sea);
  league-v4 and summoner-v4 use *platform* hosts (na1, euw1, kr...). SEA accounts resolve
  through `asia`.
- **Development keys expire every 24 hours** and allow 20 requests / 1 s and 100 / 2 min per
  region, plus per-endpoint limits. RiftWatch reads the real values from response headers.
- A timeline has one frame per minute plus a final frame at game end, which can land just
  before a minute mark. Events with no assists omit `assistingParticipantIds` entirely.
- `championName` in match data is an internal id, not what players see (`MonkeyKing` is
  Wukong, `Kaisa` is Kai'Sa); display names come from Data Dragon's `champion.json`, while
  the Live Client Data API already uses display names.
- `WARD_PLACED` also fires for Teemo mushrooms and an `UNDEFINED` type some champions emit by
  the hundred; only trinkets, sight and control wards are wards.
