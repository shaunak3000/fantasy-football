"""Judge draft strategies on many simulated drafts, scored by title odds.

    uv run python -m fantasy_football.check_bench [draws_per_slot] [--refresh]

Every preseason board 2021-2026, every slot, `draws_per_slot` drafts each (default
10), against opponents from the reacting model (`check_opponent_model` fits it).
--refresh re-downloads this season's stats and schedule so newly finished weeks count.
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict

import numpy as np
from espn_api.football import League

from .config import load_credentials
from .data.espn import fetch_raw_settings, parse_settings
from .draft.bench import (
    EARLY_ROUNDS,
    complete_weeks,
    load_bench_season,
    playoff_weeks,
    run_bench,
    score_real_draft,
)
from .draft.history import load_draft
from .draft.opponents import OpponentModel, model_path
from .draft.strategies import best_available_at_need, lineup_first
from .projections.scoring import ScoringEngine

CURRENT_SEASON = 2026
BENCH_SEASONS = (2021, 2022, 2023, 2024, 2025, 2026)
EIGHT_TEAM_DRAFTS = (2025, 2026)
ROUNDS = 16
TRIALS = 400

LABELS = {
    "lineup": "lineup first (live)",
    "need": "best available at need (2026)",
    "typical": "a simulated league-mate",
}


STRATEGIES = {
    "lineup": lineup_first,
    "need": best_available_at_need,
    "typical": None,
}


BASELINE = "lineup"


def paired(outcomes, name, metric):
    """Mean of `name` minus the baseline on the same draws, with its standard error."""
    ours = {(o.season, o.slot, o.draw): getattr(o, metric) for o in outcomes if o.strategy == name}
    base = {
        (o.season, o.slot, o.draw): getattr(o, metric) for o in outcomes if o.strategy == BASELINE
    }
    diffs = np.array([ours[k] - base[k] for k in ours])
    se = diffs.std(ddof=1) / np.sqrt(len(diffs)) if len(diffs) > 1 else 0.0
    return diffs.mean(), se


def mix_line(mixes: list[dict]) -> str:
    total = Counter()
    for mix in mixes:
        total.update(mix)
    n = max(len(mixes), 1)
    return "  ".join(f"{p} {total[p] / n:.1f}" for p in ("QB", "RB", "WR", "TE"))


def main(argv: list[str]) -> int:
    refresh = "--refresh" in argv
    numbers = [a for a in argv if a.isdigit()]
    draws = int(numbers[0]) if numbers else 10

    creds = load_credentials()
    league = League(
        league_id=creds.league_id, year=CURRENT_SEASON, espn_s2=creds.espn_s2, swid=creds.swid
    )
    settings = parse_settings(fetch_raw_settings(league), creds.league_id, CURRENT_SEASON)
    engine = ScoringEngine.from_settings(settings)
    season_length = settings.regular_season_weeks + playoff_weeks(settings)

    complete = [
        y
        for y in BENCH_SEASONS
        if len(complete_weeks(y, season_length, refresh=refresh and y == CURRENT_SEASON))
        == season_length
    ]
    seasons = [
        load_bench_season(
            y,
            engine,
            settings,
            [s for s in complete if s != y],
            refresh=refresh and y == CURRENT_SEASON,
        )
        for y in BENCH_SEASONS
    ]
    if not model_path().exists():
        print("No opponent model yet. Run:  check_opponent_model", file=sys.stderr)
        return 1
    opponents = OpponentModel.load(model_path())

    print(
        f"Draft bench: {len(seasons)} seasons x {settings.team_count} slots x {draws} drafts, "
        f"{TRIALS} schedules each. Opponents: the reacting model, fit on "
        f"{opponents.n_choices:,} picks from real league drafts."
    )
    for s in seasons:
        partial = "" if s.year in complete else "  (season in progress)"
        print(f"  {s.year}: weeks {s.weeks[0]}-{s.weeks[-1]}{partial}")

    contenders = STRATEGIES
    outcomes = run_bench(seasons, contenders, opponents, settings, draws, ROUNDS, TRIALS)

    fair = 1 / settings.team_count
    print(f"\n  Title odds (a fair share is {fair:.1%}), paired against {LABELS[BASELINE]}")
    print(f"  {'strategy':<32}{'title':>7}{'vs live':>16}{'pts/wk vs league':>19}")
    for name in contenders:
        rows = [o for o in outcomes if o.strategy == name]
        title = np.mean([o.title for o in rows])
        edge = np.mean([o.points_edge for o in rows])
        if name == BASELINE:
            versus = "--"
        else:
            diff, se = paired(outcomes, name, "title")
            versus = f"{diff:+.1%} +/-{se:.1%}"
        print(f"  {LABELS[name]:<32}{title:>7.1%}{versus:>16}{edge:>+19.1f}")

    print("\n  Title odds by season")
    print("  " + " " * 32 + "".join(f"{s.year:>8}" for s in seasons))
    for name in contenders:
        by_season = defaultdict(list)
        for o in outcomes:
            if o.strategy == name:
                by_season[o.season].append(o.title)
        cells = "".join(f"{np.mean(by_season[s.year]):>8.1%}" for s in seasons)
        print(f"  {LABELS[name]:<32}{cells}")

    by_year = {s.year: s for s in seasons}
    real_mixes = []
    real_results = {}
    for year in EIGHT_TEAM_DRAFTS:
        lg = League(league_id=creds.league_id, year=year, espn_s2=creds.espn_s2, swid=creds.swid)
        by_id = {p.espn_id: p for p in by_year[year].projections}
        rosters = defaultdict(list)
        for pick in load_draft(lg, year):
            rosters[pick.team_name].append(pick.espn_id)
        for roster in rosters.values():
            real_mixes.append(
                dict(Counter(by_id[p].position for p in roster[:EARLY_ROUNDS] if p in by_id))
            )
        real_results[year] = score_real_draft(by_year[year], dict(rosters), settings, TRIALS)

    print(f"\n  Positions in the first {EARLY_ROUNDS} picks (average)")
    for name in contenders:
        mixes = [o.early_mix for o in outcomes if o.strategy == name]
        print(f"  {LABELS[name]:<32}{mix_line(mixes)}")
    print(f"  {'the real family, 2025-2026':<32}{mix_line(real_mixes)}")

    for year, results in real_results.items():
        print(f"\n  The real {year} draft, rosters as drafted, scored on the bench")
        for team, per_week, odds in sorted(results, key=lambda r: -r[2]):
            print(f"    {team:<34}{per_week:>7.1f} pts/wk{odds:>8.1%} title")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
