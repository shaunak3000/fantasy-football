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
