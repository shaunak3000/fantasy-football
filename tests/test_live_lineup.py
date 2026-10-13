from dataclasses import dataclass

import pytest

from fantasy_football.lineup.live import (
    GAME_SECONDS,
    Kickoff,
    bank,
    elapsed,
    open_settings,
    unlocked,
)
from fantasy_football.lineup.optimizer import optimize
from fantasy_football.season.league_state import SLOT_ID_BY_NAME, RosterPlayer


@dataclass(frozen=True)
class Settings:
    starting_slots: dict


SETTINGS = Settings({"QB": 1, "RB": 2, "WR": 2, "TE": 1, "RB/WR/TE": 1})
NOW = 1_000_000.0


def player(espn_id, position, mean, slot):
    return RosterPlayer(
        player=f"P{espn_id}",
        position=position,
        espn_id=espn_id,
        mean=mean,
        sd=5.0,
        slot_id=SLOT_ID_BY_NAME[slot],
    )


def test_elapsed_clamps():
    assert elapsed(NOW + 10, NOW) == 0.0
    assert elapsed(NOW - GAME_SECONDS * 2, NOW) == 1.0
    assert elapsed(NOW - GAME_SECONDS / 2, NOW) == pytest.approx(0.5)


def test_finished_starter_banks_actual_points_not_projection():
    qb = player(1, "QB", 20.0, "QB")
    banked = bank([qb], {1: Kickoff(points=9.5, starts=NOW - 2 * GAME_SECONDS)}, NOW)
    assert banked.mean == pytest.approx(9.5)
    assert banked.variance == 0.0
    assert banked.locked == {1}
    assert banked.filled == {"QB": 1}


def test_in_progress_game_keeps_the_unplayed_share():
    wr = player(2, "WR", 16.0, "WR")
    banked = bank([wr], {2: Kickoff(points=6.0, starts=NOW - GAME_SECONDS / 4)}, NOW)
    assert banked.mean == pytest.approx(6.0 + 16.0 * 0.75)
    assert banked.variance == pytest.approx(25.0 * 0.75)


def test_locked_bench_player_is_locked_but_banks_nothing():
    rb = player(3, "RB", 12.0, "BE")
    banked = bank([rb], {3: Kickoff(points=30.0, starts=NOW - 2 * GAME_SECONDS)}, NOW)
    assert banked.mean == 0.0
    assert banked.locked == {3}
    assert banked.filled == {}


def test_not_yet_kicked_off_is_open():
    te = player(4, "TE", 8.0, "TE")
    banked = bank([te], {4: Kickoff(points=0.0, starts=NOW + 60)}, NOW)
    assert banked.locked == frozenset()
    assert unlocked([te], banked) == [te]


def test_optimizer_only_fills_open_slots_with_unlocked_players():
    played_rb = player(5, "RB", 25.0, "RB")
    benched_rb = player(6, "RB", 30.0, "BE")
    open_rb = player(7, "RB", 10.0, "BE")
    roster = [played_rb, benched_rb, open_rb]
    kick = {
        5: Kickoff(points=4.0, starts=NOW - 2 * GAME_SECONDS),
        6: Kickoff(points=0.0, starts=NOW - 2 * GAME_SECONDS),
    }
    banked = bank(roster, kick, NOW)
    settings = open_settings(SETTINGS, banked)
    assert settings.starting_slots["RB"] == 1
    lineup = optimize(unlocked(roster, banked), settings)
    assert [p.espn_id for p in lineup.players] == [7]


def test_weekly_main_does_not_shadow_the_schedule_helper():
    # Week 5 of 2026: a local named `kickoffs` in main() shadowed the imported
    # schedule function, the market block hit UnboundLocalError, and the Kalshi
    # blend silently fell back to ESPN-only for days.
    from fantasy_football import weekly

    assert "kickoffs" not in weekly.main.__code__.co_varnames
