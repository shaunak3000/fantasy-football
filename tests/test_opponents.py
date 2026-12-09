import numpy as np

from fantasy_football.draft.opponents import (
    CANDIDATES,
    DEF,
    FEATURES,
    PHASES,
    POSITION_INDEX,
    POSITIONS,
    Lineup,
    OpponentModel,
    draft_choices,
    fit,
    position_features,
)

SLEEPER = ["QB", "RB", "RB", "WR", "WR", "TE", "FLEX", "K", "DEF", "BN", "BN"]
ESPN = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "RB/WR/TE": 1, "K": 1, "D/ST": 1}
SHORT, FLEX, SPARE, MUST = PHASES, PHASES + 1, PHASES + 2, PHASES + 3


class TestLineup:
    def test_sleeper_and_espn_describe_the_same_league(self):
        assert Lineup.from_slots(SLEEPER) == Lineup.from_slots(ESPN)

    def test_superflex_and_idp_are_refused(self):
        assert Lineup.from_slots(SLEEPER + ["SUPER_FLEX"]) is None
        assert Lineup.from_slots(SLEEPER + ["LB"]) is None


class TestPositionFeatures:
    LINEUP = Lineup.from_slots(ESPN)

    def row(self, counts, position, round_num=3, rounds=16):
        return position_features(counts, self.LINEUP, round_num, rounds)[POSITION_INDEX[position]]

    def test_an_empty_starting_slot_is_flagged(self):
        assert self.row({}, "RB")[SHORT] == 1.0
        assert self.row({"RB": 2}, "RB")[SHORT] == 0.0

    def test_a_third_receiver_fills_the_flex_and_a_fourth_is_bench(self):
        assert self.row({"WR": 2}, "WR")[FLEX] == 1.0
        assert self.row({"WR": 3}, "WR")[FLEX] == 0.0
        assert self.row({"WR": 4}, "WR")[SPARE] == 1.0

    def test_the_kicker_becomes_a_must_only_when_picks_run_out(self):
        assert self.row({}, "K", round_num=10)[MUST] == 0.0
        assert self.row({}, "K", round_num=15)[MUST] == 1.0


class TestDraftChoices:
    BOARD = [(i, "WR" if i % 2 else "RB") for i in range(1, 101)]

    def test_records_where_each_pick_sat_among_the_candidates(self):
        picks = [(1, "RB", 2), (2, "WR", 1), (2, "WR", 5), (1, "RB", 4)]
        choices = draft_choices(picks, self.BOARD, Lineup.from_slots(ESPN), teams=2, rounds=2)
        # Once 1, 2 and 5 are gone, player 4 sits second, behind 3.
        assert choices.chosen.tolist() == [1, 0, 2, 1]

    def test_a_defence_is_the_extra_option(self):
        choices = draft_choices(
            [(1, "DEF", None)], self.BOARD, Lineup.from_slots(ESPN), teams=1, rounds=1
        )
        assert choices.chosen.tolist() == [CANDIDATES]
        assert choices.position[0, CANDIDATES] == DEF

    def test_an_off_board_pick_still_counts_against_the_roster(self):
        picks = [(1, "RB", None), (1, "RB", None), (1, "RB", 2)]
        choices = draft_choices(picks, self.BOARD, Lineup.from_slots(ESPN), teams=1, rounds=3)
        rb = POSITION_INDEX["RB"]
        assert len(choices) == 1
        assert choices.design[0, rb, SHORT] == 0.0


def test_fit_recovers_a_planted_taste_for_running_backs():
    lineup = Lineup.from_slots(ESPN)
    weights = np.zeros((len(POSITIONS), FEATURES))
    weights[POSITION_INDEX["RB"], :PHASES] = 1.5
    truth = OpponentModel(board_weight=1.0, weights=weights)
    rng = np.random.default_rng(0)
    board = [(i, ["RB", "WR", "QB", "TE"][i % 4]) for i in range(1, 400)]

    picks = []
    remaining = list(board)
    for n in range(2000):
        top = remaining[:CANDIDATES]
        choice = truth.choose([p for _, p in top], {}, lineup, 2, 16, rng)
        if choice < len(top):
            picks.append((n, top[choice][1], top[choice][0]))
            remaining.remove(top[choice])
        if len(remaining) < CANDIDATES + 5:
            remaining = list(board)
    choices = draft_choices(
        [(0, pos, key) for _, pos, key in picks], board * 10, lineup, teams=1, rounds=16
    )
    model = fit(choices)
    rb, wr = POSITION_INDEX["RB"], POSITION_INDEX["WR"]
    assert model.weights[rb, :PHASES].sum() > model.weights[wr, :PHASES].sum() + 1.0
