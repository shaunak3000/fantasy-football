import numpy as np

from fantasy_football.draft.bench import (
    BenchSeason,
    simulate_draft,
    title_odds,
    weekly_scores,
)
from fantasy_football.draft.opponents import FEATURES, POSITIONS, OpponentModel
from fantasy_football.projections.ensemble import Projection


class Settings:
    starting_slots = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "RB/WR/TE": 1, "K": 1, "D/ST": 1}
    team_count = 8
    playoff_team_count = 4
    regular_season_weeks = 14


SETTINGS = Settings()


def player(espn_id, position, mean=170.0, rank=None):
    return Projection(
        player=f"{position}{espn_id}",
        position=position,
        team="X",
        espn_id=espn_id,
        consensus_rank=rank or espn_id,
        consensus_overall_rank=rank or espn_id,
        espn_rank=rank or espn_id,
        blended_rank=float(rank or espn_id),
        mean=mean,
        sd=40.0,
        replacement=100.0,
    )


class TestTitleOdds:
    def test_a_team_that_always_outscores_everyone_always_wins(self):
        scores = np.tile(np.arange(8, dtype=float)[:, None], (1, 16))
        odds = title_odds(scores, np.random.default_rng(0), 200, SETTINGS)
        assert odds[7] == 1.0
        assert odds.sum() == 1.0

    def test_the_playoff_weeks_decide_among_qualifiers(self):
        """Team 0 is best all season but worst in the playoffs: it cannot win."""
        scores = np.full((8, 16), 100.0) + np.arange(8)[:, None]
        scores[0, :14] = 500.0
        scores[0, 14:] = 0.0
        odds = title_odds(scores, np.random.default_rng(0), 200, SETTINGS)
        assert odds[0] == 0.0

    def test_a_team_outside_the_top_four_cannot_win(self):
        scores = np.full((8, 16), 100.0) + np.arange(8)[:, None]
        scores[0, 14:] = 1000.0  # huge in the playoffs, but last all season
        odds = title_odds(scores, np.random.default_rng(0), 200, SETTINGS)
        assert odds[0] == 0.0


class TestWeeklyScores:
    def season(self, points, weeks=(1, 2)):
        return BenchSeason(year=2025, projections=[], points=points, weeks=weeks)

    def test_a_player_who_did_not_play_is_not_started(self):
        qb = player(1, "QB", mean=340.0)
        backup = player(2, "QB", mean=170.0)
        by_id = {1: qb, 2: backup}
        season = self.season({1: {2: 30.0}, 2: {1: 12.0, 2: 9.0}})
        assert weekly_scores([1, 2], season, by_id, SETTINGS).tolist() == [12.0, 30.0]

    def test_starts_on_expectation_not_on_the_score_that_follows(self):
        """The better-projected QB starts even in the week his backup booms."""
        qb = player(1, "QB", mean=340.0)
        backup = player(2, "QB", mean=170.0)
        by_id = {1: qb, 2: backup}
        season = self.season({1: {1: 5.0}, 2: {1: 40.0}}, weeks=(1,))
        assert weekly_scores([1, 2], season, by_id, SETTINGS).tolist() == [5.0]

    def test_a_receiver_beyond_the_lineup_does_not_score(self):
        wrs = [player(i, "WR") for i in range(1, 5)]
        by_id = {p.espn_id: p for p in wrs}
        season = self.season({i: {1: 10.0} for i in range(1, 5)}, weeks=(1,))
        assert weekly_scores(list(by_id), season, by_id, SETTINGS).tolist() == [30.0]


class TestSimulateDraft:
    def board(self):
        positions = ["RB", "WR", "WR", "RB", "QB", "TE"] * 30 + ["K"] * 20
        return [player(i + 1, pos) for i, pos in enumerate(positions)]

    def model(self):
        """Prefers the top of the board, wants starters, and does not hoard."""
        weights = np.zeros((len(POSITIONS), FEATURES))
        weights[:, 4] = 3.0  # fills a starter
        weights[:, 6] = -1.0  # per bench player already held
        weights[4:, 7] = 6.0  # kicker and defence when the picks run out
        return OpponentModel(board_weight=1.0, weights=weights)

    def draft(self, chooser=None, seed=0):
        board = self.board()
        season = BenchSeason(year=2025, projections=board, points={}, weeks=(1,))
        rosters = simulate_draft(
            season, 3, chooser, self.model(), SETTINGS, np.random.default_rng(seed), rounds=16
        )
        return rosters, {p.espn_id: p for p in board}

    def test_every_team_fills_its_roster_without_sharing_a_player(self):
        rosters, _ = self.draft()
        picks = [p for roster in rosters for p in roster]
        assert all(len(roster) == 16 for roster in rosters)
        assert len(picks) == len(set(picks))

    def test_a_defence_is_a_pick_with_no_player_behind_it(self):
        rosters, by_id = self.draft(seed=1)
        defences = [p for roster in rosters for p in roster if p not in by_id]
        assert defences and all(p < 0 for p in defences)

    def test_our_seat_uses_the_strategy_and_still_takes_a_defence(self):
        def tight_ends_only(state, projections, settings, ids):
            return next(
                p.espn_id
                for p in projections
                if p.position == "TE" and p.espn_id not in state.drafted_set
            )

        rosters, by_id = self.draft(tight_ends_only, seed=2)
        ours = rosters[2]
        assert {by_id[p].position for p in ours[:-1]} == {"TE"}
        assert ours[-1] < 0


class TestWaiverFill:
    def test_a_bye_week_is_filled_from_the_wire_not_left_at_zero(self):
        qb = player(1, "QB", mean=340.0)
        by_id = {1: qb}
        season = BenchSeason(year=2025, projections=[], points={1: {1: 25.0}}, weeks=(1, 2))
        scores = weekly_scores([1], season, by_id, SETTINGS, waiver={"QB": 14.0})
        assert scores.tolist() == [25.0, 14.0]

    def test_a_rostered_player_who_plays_beats_a_worse_pickup(self):
        qb = player(1, "QB", mean=340.0)
        season = BenchSeason(year=2025, projections=[], points={1: {1: 8.0}}, weeks=(1,))
        assert weekly_scores([1], season, {1: qb}, SETTINGS, waiver={"QB": 14.0}).tolist() == [8.0]

    def test_the_waiver_level_is_the_best_undrafted_projection(self):
        from fantasy_football.draft.bench import waiver_levels

        board = [player(1, "QB", mean=340.0), player(2, "QB", mean=255.0), player(3, "RB", 170.0)]
        season = BenchSeason(year=2025, projections=board, points={}, weeks=(1,))
        assert waiver_levels(season, [[1]]) == {"QB": 15.0, "RB": 10.0}
