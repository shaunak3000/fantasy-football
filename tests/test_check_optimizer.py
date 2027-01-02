from fantasy_football.check_optimizer import compare_week
from fantasy_football.data.snapshots import PlayerSnapshot, WeekSnapshot


class Settings:
    starting_slots = {"QB": 1, "RB": 1, "WR": 1}


def snapshot(players):
    return WeekSnapshot(
        season=2026,
        week=3,
        captured_at="",
        nfl_week_at_capture=3,
        schema=1,
        teams={1: players},
        records={},
        names={},
    )


def p(name, pos, slot, projected, actual):
    return PlayerSnapshot(
        espn_id=hash(name) % 10_000,
        name=name,
        position=pos,
        slot_id=slot,
        injury_status=None,
        projected=projected,
        actual=actual,
    )


ROSTER = [
    p("QB A", "QB", 0, 20.0, 18.0),
    p("RB A", "RB", 2, 12.0, 4.0),  # started, projected below the bench back
    p("RB B", "RB", 20, 14.0, 20.0),
    p("WR A", "WR", 4, 15.0, 10.0),
    p("WR B", "WR", 21, 30.0, 0.0),  # on IR: never a candidate
]


def test_optimizer_starts_the_best_projected_legal_lineup():
    (row,) = compare_week(snapshot(ROSTER), {1: {3: 32.0}}, Settings())
    assert row.manager == 32.0
    assert row.optimizer == 48.0
    assert row.ceiling == 48.0


def test_a_lineup_matching_the_scoreboard_is_trusted():
    (row,) = compare_week(snapshot(ROSTER), {1: {3: 32.0}}, Settings())
    assert row.trusted


def test_a_lineup_changed_after_capture_is_not():
    (row,) = compare_week(snapshot(ROSTER), {1: {3: 47.5}}, Settings())
    assert not row.trusted


def test_a_team_with_no_recorded_score_that_week_is_skipped():
    assert compare_week(snapshot(ROSTER), {1: {4: 30.0}}, Settings()) == []
