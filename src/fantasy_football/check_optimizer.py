"""Does the lineup optimizer beat what managers really started?

    uv run python -m fantasy_football.check_optimizer [season]

Replays every finished week captured live in `data/snapshots/` (written by
`weekly.py`): each team's full roster, ESPN's projection at capture, the lineup
slots and what every player then scored. The optimizer picks from the same
roster with the same projections, and both lineups are scored with real points.

A team-week counts only when the captured lineup adds up to the score ESPN
recorded for that week (`pointsByScoringPeriod`), which proves it is the lineup
that was played. Otherwise the manager changed it after capture, with news the
capture did not have. Scores are per week, never per matchup: this league's
playoff matchups span two weeks.

History: this used to replay each manager's *finished* roster against every
week, because ESPN keeps no past lineups, and that produced a +200 pts/season
claim withdrawn in September 2026. Live snapshots replaced the replay.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from espn_api.football import League

from .config import load_credentials
from .data.espn import fetch_raw_settings, parse_settings
from .data.snapshots import load_season
from .draft.live import my_team_id
from .lineup.optimizer import optimize

IR_SLOT = 21
# ESPN reports scores to two decimals; a captured lineup within this of the
# recorded score is the lineup that was played.
MATCH_TOLERANCE = 0.05


@dataclass(frozen=True)
class TeamWeek:
    team_id: int
    week: int
    manager: float
    optimizer: float
    ceiling: float
    recorded: float

    @property
    def trusted(self) -> bool:
        return abs(self.manager - self.recorded) <= MATCH_TOLERANCE


def scoreboard(league: League, regular_weeks: int):
    """Each team's real score in each week, and its opponent in each regular-season week."""
    payload = league.espn_request.league_get(params={"view": "mMatchupScore"})
    scores: dict[int, dict[int, float]] = {}
    opponents: dict[tuple[int, int], int] = {}
    for matchup in payload.get("schedule", []):
        home, away = matchup.get("home"), matchup.get("away")
        for team in (home, away):
            if team:
                for week, points in (team.get("pointsByScoringPeriod") or {}).items():
                    scores.setdefault(team["teamId"], {})[int(week)] = float(points)
        week = matchup.get("matchupPeriodId")
        if week and week <= regular_weeks and home and away:
            opponents[(home["teamId"], week)] = away["teamId"]
            opponents[(away["teamId"], week)] = home["teamId"]
    return scores, opponents


def compare_week(snapshot, recorded: dict[int, dict[int, float]], settings) -> list[TeamWeek]:
    """Manager vs optimizer vs hindsight for every team in one captured week."""
    out = []
    for team_id, roster in snapshot.teams.items():
        score = recorded.get(team_id, {}).get(snapshot.week)
        if score is None:
            continue
        candidates = [
            SimpleNamespace(
                player=p.name,
                position=p.position,
                mean=p.projected or 0.0,
                sd=0.0,
                actual=p.actual or 0.0,
            )
            for p in roster
            if p.position and p.slot_id != IR_SLOT
        ]
        chosen = optimize(candidates, settings)
        hindsight = [SimpleNamespace(**{**vars(c), "mean": c.actual}) for c in candidates]
        out.append(
            TeamWeek(
                team_id=team_id,
                week=snapshot.week,
                manager=sum(p.actual or 0.0 for p in roster if p.started),
                optimizer=sum(c.actual for c in chosen.players),
                ceiling=optimize(hindsight, settings).mean,
                recorded=score,
            )
        )
    return out


def main(argv: list[str]) -> int:
    season = int(argv[0]) if argv else 2026
    creds = load_credentials()
    league = League(league_id=creds.league_id, year=season, espn_s2=creds.espn_s2, swid=creds.swid)
    settings = parse_settings(fetch_raw_settings(league), creds.league_id, season)
    names = {team.team_id: team.team_name.strip() for team in league.teams}
    ours = my_team_id(league, creds.swid)
    recorded, opponents = scoreboard(league, settings.regular_season_weeks)

    weeks = [s for s in load_season(season) if s.trustworthy and s.results_final]
    if not weeks:
        print(f"No finished, trustworthy snapshots for {season}. Run weekly.py during the season.")
        return 1
    rows = [row for snapshot in weeks for row in compare_week(snapshot, recorded, settings)]
    trusted = [r for r in rows if r.trusted]

    print(f"{settings.name} {season}: the optimizer against what managers really started")
    print(
        f"  {len(rows)} team-weeks in {len(weeks)} finished weeks; {len(trusted)} captured lineups "
        f"match ESPN's score exactly, the rest were changed after capture and are left out.\n"
    )
    print(f"  {'team':<30}{'weeks':>6}{'manager':>9}{'optimizer':>10}{'per week':>9}{'ceiling':>9}")
    for team_id in sorted({r.team_id for r in trusted}, key=lambda t: names.get(t, "")):
        mine = [r for r in trusted if r.team_id == team_id]
        manager = sum(r.manager for r in mine)
        optimizer = sum(r.optimizer for r in mine)
        tag = "  <- us" if team_id == ours else ""
        print(
            f"  {names.get(team_id, team_id)[:29]:<30}{len(mine):>6}{manager:>9.0f}"
            f"{optimizer:>10.0f}{(optimizer - manager) / len(mine):>+9.1f}"
            f"{sum(r.ceiling for r in mine):>9.0f}{tag}"
        )

    others = [r for r in trusted if r.team_id != ours]
    if len(others) < 2:
        return 0
    gain = np.array([r.optimizer - r.manager for r in others])
    bench = np.array([r.ceiling - r.manager for r in others])
    print(
        f"\n  Against the other managers: {gain.mean():+.1f} pts/wk "
        f"(+/-{gain.std(ddof=1) / np.sqrt(len(gain)):.1f}); better in {(gain > 0.05).sum()}, "
        f"worse in {(gain < -0.05).sum()}, identical in {(np.abs(gain) <= 0.05).sum()} team-weeks."
    )
    print(f"  Points left on benches, knowable only in hindsight: {bench.mean():.1f} pts/wk.")

    won = lost = 0
    for r in others:
        opponent = opponents.get((r.team_id, r.week))
        if opponent is None:
            continue
        theirs = recorded.get(opponent, {}).get(r.week)
        if theirs is None:
            continue
        won += r.manager < theirs <= r.optimizer
        lost += r.optimizer < theirs <= r.manager
    print(
        f"  Regular-season results it would have changed: {won} losses to wins, "
        f"{lost} wins to losses."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
