"""Judge draft strategies on many simulated drafts, scored by how often they win the title.

`check_rehearsal` replays one real draft per season and scores season totals, and
that proved too weak to trust. In 2026 it called best-available-at-need the clear
winner while that rule's own slot-8 draft took five receivers and two
quarterbacks before a running back. Its edge there was Chuba Hubbard in round 14,
a coin flip with the player ranked beside him.

The bench removes that luck three ways:

- **breadth** — every preseason board 2021-2026, every slot, many drafts each,
  against opponents who react to the board the way real drafters do;
- **weekly scoring** — each week a team starts its best *expected* lineup among
  the players who actually played, so byes, injuries and bench depth count for
  what they really cost;
- **the real objective** — all eight rosters play the season out on real weekly
  scores across many random schedules, and a strategy is judged by how often it
  wins the title, not by points.

Every strategy faces the same opponent draws and the same schedules, so the
differences between them are paired.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import polars as pl

from ..data.nflverse import load_schedules, load_weekly_stats
from ..data.statmap import score_frame
from ..lineup.fast import select
from ..projections.curve import fit_all, replacement_points
from ..projections.ensemble import Projection, build_projections
from ..projections.history import SCORABLE_POSITIONS, training_table
from .history import board_with_ids
from .opponents import CANDIDATES, Lineup
from .state import DraftState, snake_slot_for_pick
from .strategies import LINEUP_POSITIONS

# How many games of preseason expectation a start/sit decision weighs against
# what the player has actually done so far this season.
PRIOR_GAMES = 4
GAMES_PER_SEASON = 17


@dataclass(frozen=True)
class BenchSeason:
    year: int
    projections: list[Projection]
    points: dict[int, dict[int, float]]  # espn id -> week -> points, only weeks he played
    weeks: tuple[int, ...]


def complete_weeks(year: int, last_week: int, refresh: bool = False) -> tuple[int, ...]:
    """Regular-season weeks whose every game has a result, up to `last_week`."""
    games = load_schedules(year, refresh=refresh).filter(pl.col("game_type") == "REG")
    done = (
        games.group_by("week")
        .agg(pl.col("result").is_not_null().all().alias("done"))
        .filter(pl.col("done") & (pl.col("week") <= last_week))
    )
    return tuple(sorted(done["week"].to_list()))


def load_bench_season(
    year: int, engine, settings, training_seasons: list[int], refresh: bool = False
) -> BenchSeason:
    """One season's preseason board and the weekly points that followed it.

    The rank curves are fit on the other complete seasons. They only feed the
    late-round lottery tiebreak and the preseason prior for start/sit, never the
    order players are drafted in, which is consensus rank.
    """
    training, _ = training_table(training_seasons, engine)
    curves = fit_all(training)
    board = board_with_ids(year)
    projections = build_projections(board, {}, curves, replacement_points(settings, curves))

    last_week = settings.regular_season_weeks + playoff_weeks(settings)
    weeks = complete_weeks(year, last_week, refresh=refresh)
    weekly = load_weekly_stats([year], refresh=refresh).filter(
        (pl.col("season_type") == "REG")
        & pl.col("position").is_in(SCORABLE_POSITIONS)
        & pl.col("week").is_in(list(weeks))
    )
    scored = score_frame(weekly, engine).select(["player_id", "week", "fantasy_points"])

    espn_by_gsis = {
        row["gsis_id"]: int(row["espn_id"])
        for row in board.iter_rows(named=True)
        if row["gsis_id"] is not None
    }
    points: dict[int, dict[int, float]] = {}
    for row in scored.iter_rows(named=True):
        espn_id = espn_by_gsis.get(row["player_id"])
        if espn_id is not None:
            points.setdefault(espn_id, {})[row["week"]] = float(row["fantasy_points"])

    return BenchSeason(year=year, projections=projections, points=points, weeks=weeks)


def playoff_weeks(settings) -> int:
    """Single-elimination rounds needed to settle the playoff field."""
    return max(int(np.ceil(np.log2(settings.playoff_team_count))), 1)


def simulate_draft(season, slot, chooser, opponents, settings, rng, rounds) -> list[list[int]]:
    """One full draft: our slot uses `chooser`, every other seat drafts like a real person.

    Opponents are the reacting model (`draft/opponents.py`) fit on real league
    drafts: each pick weighs the board against that drafter's open slots and the
    stage of the draft, so what we take changes what they take. A `chooser` of
    None puts the same drafter in our seat. A defence is a pick with no player
    attached, because historical boards carry none; our seat spends its last
    pick on one too, as everyone does.
    """
    projections = season.projections
    by_id = {p.espn_id: p for p in projections}
    board = sorted(projections, key=lambda p: p.consensus_overall_rank)
    lineup = Lineup.from_slots(settings.starting_slots)
    teams = settings.team_count
    rosters: list[list[int]] = [[] for _ in range(teams)]
    counts = [Counter() for _ in range(teams)]
    state = DraftState(team_count=teams, rounds=rounds, my_slot=slot)

    while not state.is_complete:
        team = snake_slot_for_pick(state.current_pick, teams) - 1
        mine = state.is_my_turn
        last_pick = len(rosters[team]) == rounds - 1
        if mine and chooser is not None:
            needs_defence = last_pick and counts[team]["DEF"] < lineup.starters["DEF"]
            pick = None if needs_defence else chooser(state, projections, settings, by_id)
        else:
            taken = state.drafted_set
            top = [p for p in board if p.espn_id not in taken][:CANDIDATES]
            choice = opponents.choose(
                [p.position for p in top],
                counts[team],
                lineup,
                state.round_of(state.current_pick),
                rounds,
                rng,
            )
            pick = None if choice >= len(top) else top[choice].espn_id
        position = "DEF" if pick is None else by_id[pick].position
        if pick is None:
            pick = -state.current_pick
        state.record(pick, mine=mine)
        rosters[team].append(pick)
        counts[team][position] += 1

    return rosters


def waiver_levels(season: BenchSeason, rosters) -> dict[str, float]:
    """Per-game value of the best player nobody drafted, at each lineup position.

    An eight-team league leaves a deep wire, so an empty slot in a bye or injury
    week is filled from it rather than left at zero. Valued at his projection,
    not at what he went on to score, which would be choosing with hindsight.
    """
    drafted = {pid for roster in rosters for pid in roster}
    levels: dict[str, float] = {}
    for p in season.projections:
        if p.espn_id not in drafted and p.position in LINEUP_POSITIONS:
            levels[p.position] = max(levels.get(p.position, 0.0), p.mean / GAMES_PER_SEASON)
    return levels


def weekly_scores(roster, season: BenchSeason, by_id, settings, waiver=None) -> np.ndarray:
    """Points a roster really scores each week, starting its best expected lineup.

    The start decision uses only what a manager could know before kickoff: who
    is playing, and how good each player looks — the preseason projection,
    giving way to his actual average as games accumulate. The score is what
    those starters really did. A slot no rostered player can fill takes the
    waiver level for that position, when one is given.
    """
    players = [pid for pid in roster if pid in by_id and by_id[pid].position in LINEUP_POSITIONS]
    prior = {pid: max(by_id[pid].mean, 0.0) / GAMES_PER_SEASON for pid in players}
    total = dict.fromkeys(players, 0.0)
    games = dict.fromkeys(players, 0)

    depth = sum(settings.starting_slots.get(p, 0) for p in LINEUP_POSITIONS)
    pickups = [
        SimpleNamespace(espn_id=None, position=position, mean=ppg)
        for position, ppg in (waiver or {}).items()
        for _ in range(depth)
    ]

    scores = []
    for week in season.weeks:
        playing = [pid for pid in players if week in season.points.get(pid, {})]
        candidates = [
            SimpleNamespace(
                espn_id=pid,
                position=by_id[pid].position,
                mean=(PRIOR_GAMES * prior[pid] + total[pid]) / (PRIOR_GAMES + games[pid]),
            )
            for pid in playing
        ]
        starters = select(candidates + pickups, settings)
        scores.append(
            sum(c.mean if c.espn_id is None else season.points[c.espn_id][week] for c in starters)
        )
        for pid in playing:
            total[pid] += season.points[pid][week]
            games[pid] += 1
    return np.array(scores)


def title_odds(scores: np.ndarray, rng, trials: int, settings) -> np.ndarray:
    """Each team's chance of winning the title, over random schedules.

    `scores` is teams x weeks of real points. The last weeks are the playoff
    rounds; the rest is a regular season of random pairings. The top seeds by
    wins (points as tiebreak) meet in one-week rounds, higher seed winning ties.
    """
    teams, weeks = scores.shape
    rounds = playoff_weeks(settings)
    regular = weeks - rounds
    if regular < 1:
        raise ValueError("not enough completed weeks for a regular season and playoffs")

    season_scores = scores[:, :regular].T  # weeks x teams
    perms = rng.permuted(np.tile(np.arange(teams), (trials, regular, 1)), axis=2)
    opponent = np.empty_like(perms)
    rows = np.arange(trials)[:, None, None]
    cols = np.arange(regular)[None, :, None]
    opponent[rows, cols, perms[..., 0::2]] = perms[..., 1::2]
    opponent[rows, cols, perms[..., 1::2]] = perms[..., 0::2]

    mine = np.broadcast_to(season_scores, (trials, regular, teams))
    theirs = np.take_along_axis(mine, opponent, axis=2)
    wins = (mine > theirs).sum(axis=1) + 0.5 * (mine == theirs).sum(axis=1)
    points_for = season_scores.sum(axis=0)
    # Wins move in half steps, so the points tiebreak is scaled to stay under one.
    seeding = np.argsort(-(wins + points_for / (2.0 * (points_for.max() + 1.0))), axis=1)

    field_size = 2**rounds
    alive = seeding[:, :field_size]
    for r in range(rounds):
        week = scores[:, regular + r]
        top, bottom = alive[:, : alive.shape[1] // 2], alive[:, alive.shape[1] // 2 :][:, ::-1]
        alive = np.where(week[top] >= week[bottom], top, bottom)
    champions = alive[:, 0]
    return np.bincount(champions, minlength=teams) / trials


@dataclass
class Outcome:
    season: int
    slot: int
    draw: int
    strategy: str
    title: float
    points_edge: float  # our points per week minus the other teams' average
    early_mix: dict[str, int] = field(default_factory=dict)  # positions in our first 6 picks


EARLY_ROUNDS = 6


def run_bench(seasons, strategies, opponents, settings, draws, rounds, trials) -> list[Outcome]:
    outcomes = []
    for season in seasons:
        by_id = {p.espn_id: p for p in season.projections}
        for slot in range(1, settings.team_count + 1):
            for draw in range(draws):
                for name, chooser in strategies.items():
                    draft_rng = np.random.default_rng([season.year, slot, draw])
                    rosters = simulate_draft(
                        season, slot, chooser, opponents, settings, draft_rng, rounds
                    )
                    waiver = waiver_levels(season, rosters)
                    scores = np.array(
                        [weekly_scores(r, season, by_id, settings, waiver) for r in rosters]
                    )
                    schedule_rng = np.random.default_rng([season.year, slot, draw, 1])
                    odds = title_odds(scores, schedule_rng, trials, settings)
                    me = slot - 1
                    per_week = scores.mean(axis=1)
                    others = np.delete(per_week, me).mean()
                    outcomes.append(
                        Outcome(
                            season=season.year,
                            slot=slot,
                            draw=draw,
                            strategy=name,
                            title=float(odds[me]),
                            points_edge=float(per_week[me] - others),
                            early_mix=dict(
                                Counter(
                                    by_id[p].position
                                    for p in rosters[me][:EARLY_ROUNDS]
                                    if p in by_id
                                )
                            ),
                        )
                    )
    return outcomes


def score_real_draft(season: BenchSeason, rosters: dict[str, list[int]], settings, trials, seed=0):
    """Weekly points and title odds for the rosters a real draft produced, as drafted."""
    by_id = {p.espn_id: p for p in season.projections}
    names = list(rosters)
    known = {n: [p for p in rosters[n] if p in by_id] for n in names}
    waiver = waiver_levels(season, known.values())
    scores = np.array([weekly_scores(known[n], season, by_id, settings, waiver) for n in names])
    odds = title_odds(scores, np.random.default_rng(seed), trials, settings)
    return [(n, float(scores[i].mean()), float(odds[i])) for i, n in enumerate(names)]
