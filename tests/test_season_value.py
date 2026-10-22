from fantasy_football.data.espn import season_average
from fantasy_football.season.league_state import refresh_value


def test_season_average_reads_current_season_projection():
    stats = [
        {"statSourceId": 0, "statSplitTypeId": 0, "seasonId": 2026, "appliedAverage": 11.9},
        {"statSourceId": 1, "statSplitTypeId": 1, "seasonId": 2026, "appliedAverage": 20.0},
        {"statSourceId": 1, "statSplitTypeId": 0, "seasonId": 2025, "appliedAverage": 19.0},
        {"statSourceId": 1, "statSplitTypeId": 0, "seasonId": 2026, "appliedAverage": 17.6},
    ]
    assert season_average(stats, 2026) == 17.6


def test_season_average_missing_is_none():
    assert season_average([], 2026) is None
    assert (
        season_average([{"statSourceId": 1, "statSplitTypeId": 0, "seasonId": 2026}], 2026) is None
    )


def test_refresh_value_keeps_fitted_cv():
    mean, sd = refresh_value(20.0, 8.0, 15.0)
    assert mean == 15.0
    assert sd == 6.0


def test_refresh_value_falls_back_without_current():
    assert refresh_value(20.0, 8.0, None) == (20.0, 8.0)
    assert refresh_value(20.0, 8.0, 0.0) == (20.0, 8.0)


def test_kicker_edge_is_mostly_regressed():
    from fantasy_football.season.league_state import KICKER_PERSISTENCE, shrink_toward

    shrunk = shrink_toward(13.7, 11.0, KICKER_PERSISTENCE)
    assert 11.0 < shrunk < 11.7
    assert shrink_toward(9.0, None, KICKER_PERSISTENCE) == 9.0


def test_kicker_anchor_is_the_median_published_kicker():
    from fantasy_football.data.espn import WeeklyProjection
    from fantasy_football.season.league_state import kicker_anchor

    def k(i, avg, pos="K"):
        return WeeklyProjection(i, f"P{i}", pos, 10.0, None, season_average=avg)

    published = {1: k(1, 9.0), 2: k(2, 11.0), 3: k(3, 13.0), 4: k(4, 30.0, "QB"), 5: k(5, None)}
    assert kicker_anchor(published) == 11.0
    assert kicker_anchor({}) is None
