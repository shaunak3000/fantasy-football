import pytest

from fantasy_football.draft.state import DraftState
from fantasy_football.draft.strategies import (
    best_available_at_need,
    lineup_first,
    open_starting_positions,
)
from fantasy_football.projections.ensemble import Projection


class Settings:
    starting_slots = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "RB/WR/TE": 1, "K": 1, "D/ST": 1}
    team_count = 8


SETTINGS = Settings()


def player(name, position, overall, vor, sd=50.0, mean=None):
    return Projection(
        player=name,
        position=position,
        team="X",
        espn_id=overall,
        consensus_rank=overall,
        consensus_overall_rank=overall,
        espn_rank=overall,
        blended_rank=float(overall),
        mean=vor + 150.0 if mean is None else mean,
        sd=sd,
        replacement=150.0,
    )


class TestEarlyRounds:
    def test_takes_the_highest_ranked_player_at_a_need(self):
        board = [
            player("Best", "WR", 1, 80.0),
            player("Second", "RB", 2, 75.0),
        ]
        state = DraftState(team_count=8, rounds=16, my_slot=1)
        assert best_available_at_need(state, board, SETTINGS, {p.espn_id: p for p in board}) == 1

    def test_ceiling_is_ignored_while_value_remains(self):
        """A high-variance player must not jump a better one early on."""
        board = [
            player("Solid", "WR", 1, 80.0, sd=20.0),
            player("Volatile", "WR", 2, 70.0, sd=200.0),
        ]
        state = DraftState(team_count=8, rounds=16, my_slot=1)
        chosen = best_available_at_need(state, board, SETTINGS, {p.espn_id: p for p in board})
        assert chosen == 1


class TestLateRoundLottery:
    def test_switches_to_ceiling_once_everything_is_below_replacement(self):
        """Past replacement level nothing improves the lineup in expectation,
        so the only thing left worth choosing on is upside."""
        board = [
            player("Safe Veteran", "WR", 1, -10.0, sd=15.0),
            player("Boom Rookie", "WR", 2, -12.0, sd=90.0),
        ]
        state = DraftState(team_count=8, rounds=16, my_slot=1)
        chosen = best_available_at_need(state, board, SETTINGS, {p.espn_id: p for p in board})
        assert chosen == 2

    def test_a_higher_ceiling_still_loses_to_a_much_better_mean(self):
        board = [
            player("Clearly Better", "WR", 1, -2.0, sd=10.0, mean=200.0),
            player("Wild", "WR", 2, -40.0, sd=30.0, mean=110.0),
        ]
        state = DraftState(team_count=8, rounds=16, my_slot=1)
        chosen = best_available_at_need(state, board, SETTINGS, {p.espn_id: p for p in board})
        assert chosen == 1

    def test_roster_needs_still_bind_in_the_lottery_rounds(self):
        board = [
            player("Extra QB", "QB", 1, -5.0, sd=99.0),
            player("Needed WR", "WR", 2, -8.0, sd=20.0),
        ]
        by_id = {p.espn_id: p for p in board}
        state = DraftState(team_count=8, rounds=16, my_slot=1)
        for _ in range(2):
            state.record_my_pick(1)  # two quarterbacks fills the cap
        chosen = best_available_at_need(state, board, SETTINGS, by_id)
        assert chosen == 2


def test_empty_board_returns_none():
    state = DraftState(team_count=8, rounds=16, my_slot=1)
    assert best_available_at_need(state, [], SETTINGS, {}) is None


def test_defenses_are_draftable():
    """Regression: D/ST was silently absent from the board entirely."""
    board = [player("Some D/ST", "DST", 1, 20.0)]
    state = DraftState(team_count=8, rounds=16, my_slot=1)
    chosen = best_available_at_need(state, board, SETTINGS, {p.espn_id: p for p in board})
    assert chosen == 1


@pytest.mark.parametrize("position", ["QB", "RB", "WR", "TE", "K", "DST"])
def test_every_position_can_be_chosen(position):
    board = [player(f"{position} guy", position, 1, 20.0)]
    state = DraftState(team_count=8, rounds=16, my_slot=1)
    assert best_available_at_need(state, board, SETTINGS, {p.espn_id: p for p in board}) == 1


def drafted(board, *names):
    state = DraftState(team_count=8, rounds=16, my_slot=1)
    by_name = {p.player: p for p in board}
    for name in names:
        state.record_my_pick(by_name[name].espn_id)
    return state


class TestLineupFirst:
    BOARD = [
        player("WR A", "WR", 1, 90.0),
        player("WR B", "WR", 2, 85.0),
        player("WR C", "WR", 3, 80.0),
        player("WR D", "WR", 4, 75.0),
        player("QB A", "QB", 5, 40.0),
        player("RB A", "RB", 6, 60.0),
        player("TE A", "TE", 7, 30.0),
        player("RB B", "RB", 8, 55.0),
        player("K A", "K", 9, 5.0),
        player("WR E", "WR", 10, 50.0),
    ]
    BY_ID = {p.espn_id: p for p in BOARD}

    def choose(self, *names):
        chosen = lineup_first(drafted(self.BOARD, *names), self.BOARD, SETTINGS, self.BY_ID)
        return self.BY_ID[chosen].player

    def test_takes_the_highest_ranked_player_while_every_slot_is_open(self):
        assert self.choose() == "WR A"

    def test_a_third_receiver_fills_the_flex(self):
        assert self.choose("WR A", "WR B") == "WR C"

    def test_skips_a_fourth_receiver_for_an_open_starting_slot(self):
        """The 2026 failure: WR D is ranked higher, but there is no slot to start him in."""
        assert self.choose("WR A", "WR B", "WR C") == "QB A"

    def test_a_filled_quarterback_slot_is_skipped(self):
        assert self.choose("WR A", "WR B", "WR C", "QB A") == "RB A"

    def test_the_kicker_waits_even_though_he_starts(self):
        assert self.choose("WR A", "WR B", "WR C", "QB A", "RB A", "RB B") == "TE A"

    def test_falls_back_to_best_available_at_need_once_the_lineup_is_full(self):
        assert self.choose("WR A", "WR B", "WR C", "QB A", "RB A", "RB B", "TE A") == "WR D"


class TestOpenStartingPositions:
    def test_empty_roster_needs_every_lineup_position(self):
        assert open_starting_positions({}, SETTINGS) == {"QB", "RB", "WR", "TE"}

    def test_flex_stays_open_until_a_spare_flex_player_arrives(self):
        counts = {"QB": 1, "RB": 2, "WR": 2, "TE": 1}
        assert open_starting_positions(counts, SETTINGS) == {"RB", "WR", "TE"}

    def test_a_full_lineup_needs_nothing(self):
        counts = {"QB": 1, "RB": 2, "WR": 3, "TE": 1}
        assert open_starting_positions(counts, SETTINGS) == set()

    def test_a_spare_quarterback_does_not_fill_a_non_superflex(self):
        counts = {"QB": 2, "RB": 2, "WR": 2, "TE": 1}
        assert open_starting_positions(counts, SETTINGS) == {"RB", "WR", "TE"}
