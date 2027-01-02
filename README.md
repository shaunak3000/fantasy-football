# fantasy-football

**Strategy write-up:** [The Rice Ball Draft Rule](https://shaunak3000.github.io/fantasy-football/) — the rule, the six strategies it beat, and what is measured versus advisory. Source in [`docs/`](docs/).

A full-season manager for an ESPN fantasy league, built around one rule: **no strategy ships unless it beats a simple baseline on real historical data.** Several didn't, and were cut.

## What it does, and what that's worth

| | measured result |
|---|---|
| **Weekly lineups** | Legal by construction, never starts a player who is out or on bye. Against what the other managers really started in 2026: **no edge**, -0.8 points a week (+/-1.1) — see the note below |
| **Draft** | +81 points a season over the humans, from a rule that fits on one line |
| **Waivers / trades** | advisory — priced in championship probability, not yet validated |

Both headline numbers come from replaying a completed season using only information available at the time, and scoring the result against what actually happened. `check_optimizer` and `check_rehearsal` reproduce them.

## Commands

```bash
uv sync
cp .env.example ~/Dropbox/secrets/fantasy-football.env   # then fill it in

# Draft
uv run python -m fantasy_football.live_draft prepare   # the morning of
uv run python -m fantasy_football.live_draft plan      # shape of every possible slot
uv run python -m fantasy_football.live_draft plan 5    # detail once your slot is drawn
uv run python -m fantasy_football.draft_app           # during: the board in your browser, click each pick
uv run python -m fantasy_football.live_draft watch     # terminal alternative, reads ESPN's feed

# In season
uv run python -m fantasy_football.weekly               # lineup, waivers, trades

# Validation
uv run python -m fantasy_football.check_scoring        # engine vs ESPN, exact
uv run python -m fantasy_football.check_calibration    # are the intervals honest?
uv run python -m fantasy_football.check_rehearsal      # draft strategies, head to head
uv run python -m fantasy_football.check_optimizer      # lineup edge, backtested
```

## Setting up on another machine

```bash
git clone https://github.com/shaunak3000/fantasy-football.git
cd fantasy-football
uv sync                    # fetches Python 3.12 and every dependency
uv run pre-commit install  # per-machine; .git/hooks is not cloned
uv run pytest -q           # 231 tests, no network needed
```

Credentials are found automatically at `~/Dropbox/secrets/fantasy-football.env` once
Dropbox has synced. The first command that touches nflverse downloads a few hundred MB
of historical data into `data/cache/` — expect one slow run, then it is cached.

## How it decides

**Scoring** is driven entirely by the league's own settings, in ESPN's stat-id space. It reproduces 4,087 historical player-weeks exactly — 100% across 2024 and 2025.

**Projections** blend expert consensus rank with ESPN's projections in *rank* space, then map through a curve fit on five seasons of preseason-rank-to-actual-outcome. Fitting on preseason rank rather than final rank matters: final rank is an order statistic describing whoever happened to finish RB5, and nobody can draft that in expectation. Intervals are backtested at 50/80/90% nominal → 52.3/80.5/88.7% actual.

**Drafting** takes the highest-ranked player at a position you still need. That is the entire rule, and it won a bench of six strategies — including a Monte Carlo lookahead board that lost by 241 points at 5.2 standard errors. Converting consensus rank into a derived value estimate made things *worse*, because expert rank already encodes injury and depth-chart information a curve cannot recover. The simulation still runs, but only to report who is likely to be gone by your next pick; `board_view` separates information from authority deliberately.

**Lineups** are solved as an assignment problem, so an illegal lineup is impossible by construction.

This repo previously claimed the optimizer was worth +200 points a season, beating all eight managers. **That claim has been withdrawn.** It came from a replay that mapped ESPN's `defaultPositionId` through the lineup-slot enumeration rather than the player-position one, which silently dropped every quarterback, receiver and kicker and relabelled tight ends as receivers. It also compared against a lineup ESPN cannot supply: a request for a past week returns the roster and slots *as they stand today*, so the "manager" baseline was the lineup they finished with, scored against every week of the season.

Measured against what the managers really scored, from the scoreboard itself, the projection-maximizing lineup is worth **+0.5 points a week across eight teams, with a spread of 3.7** — indistinguishable from zero, and that comparison already flatters the optimizer. See `PLAN.md` step 8.

Settling it needed lineups recorded as they happen, so `weekly.py` captures every roster on each run into `data/snapshots/`, committed rather than gitignored. **Run it weekly during the season — a week that passes uncaptured is unrecoverable.** `check_snapshots` shows coverage.

The 2026 season settled it. `check_optimizer` replays each captured week: the optimizer picks from the same roster with the same projections, and a week counts only when the captured lineup adds up to exactly the score ESPN recorded. Against the other seven managers the optimizer scored **-0.8 points a week (+/-1.1)**, better in 27 team-weeks and worse in 29, and would have turned 2 of their losses into wins and 4 wins into losses. These managers set lineups about as well as ESPN's projections do. See `PLAN.md` step 20.

**Roster moves** are priced as a change in P(finishing first), simulated through the actual playoff bracket. In a league where 4 of 8 qualify and the title is two short knockout rounds (two weeks each in 2026, read from the league's settings), points and championships genuinely diverge.

## ESPN credentials

Private leagues need a league ID and two browser cookies.

**League ID** — from the URL: `fantasy.espn.com/football/league?leagueId=123456`.

**Cookies** — `espn_s2` and `SWID` are `HttpOnly`, so `document.cookie` will not show them:

1. On any logged-in `espn.com` page, press **F12**
2. **Storage** tab (Firefox) or **Application** tab (Chrome/Edge)
3. **Cookies** → `https://fantasy.espn.com` (if the list looks short, check `.espn.com`)
4. Copy the full value of `espn_s2`, and of `SWID` **including its curly braces**

Put all three in `~/Dropbox/secrets/fantasy-football.env`. Keeping them in Dropbox rather than the repo means one file serves every machine and there is no credential inside the working tree to commit by mistake — which is the actual protection here. The gitleaks pre-commit hook catches known token formats (GitHub PATs, AWS keys); an ESPN cookie is not a format it recognizes, so do not rely on it for these.

The loader checks, in order: `$FANTASY_FOOTBALL_ENV`, then a project-local `.env`, then the Dropbox path. First one found wins, so a local `.env` still works for a one-off. The cookies expire; a sudden 401 means pull them again.

## Notes

Fit on 2,581 historical player-seasons and 1,185 draft picks from this league's own history. See [PLAN.md](PLAN.md) for the full record, including the strategies that were tested and rejected.
