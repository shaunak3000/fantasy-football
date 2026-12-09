"""Fit the reacting opponent model on internet drafts, then test it on ours.

    uv run python -m fantasy_football.check_opponent_model

Fit on Sleeper league drafts (`data/sleeper.py`), with a fifth of them held out,
and scored on this league's own 2024-2026 drafts, which it never sees. Against
the same model with the roster and clock terms switched off, which knows only
consensus rank: if knowing a drafter's needs does not predict our family's picks
better, the model is not worth simulating with. Saves the full fit for the bench.
"""

from __future__ import annotations

import json
import sys
import zlib

import numpy as np
from espn_api.football import League

from .config import load_credentials
from .data.espn import fetch_raw_settings, parse_settings
from .data.nflverse import load_player_ids
from .data.sleeper import drafts_path
from .draft.history import load_draft
from .draft.opponents import (
    CANDIDATES,
    POSITIONS,
    Lineup,
    board_order,
    concat,
    espn_choices,
    fit,
    model_path,
    sleeper_choices,
)

SEASONS = range(2021, 2027)
FAMILY = (2024, 2025, 2026)
HOLDOUT_SHARE = 5


def main(argv: list[str]) -> int:
    with drafts_path().open() as f:
        records = [json.loads(line) for line in f]
    ids = load_player_ids().select(["sleeper_id", "espn_id"]).drop_nulls()
    espn_by_sleeper = dict(zip(ids["sleeper_id"].to_list(), ids["espn_id"].to_list(), strict=True))
    boards = {s: board_order(s) for s in SEASONS}

    def held_out(record):
        return zlib.crc32(record["league_id"].encode()) % HOLDOUT_SHARE == 0

    train = sleeper_choices([r for r in records if not held_out(r)], boards, espn_by_sleeper)
    test = sleeper_choices([r for r in records if held_out(r)], boards, espn_by_sleeper)

    creds = load_credentials()
    family_parts = []
    for season in FAMILY:
        league = League(
            league_id=creds.league_id, year=season, espn_s2=creds.espn_s2, swid=creds.swid
        )
        settings = parse_settings(fetch_raw_settings(league), creds.league_id, season)
        picks = load_draft(league, season)
        lineup = Lineup.from_slots(settings.starting_slots)
        rounds = len(picks) // settings.team_count
        family_parts.append(
            espn_choices(picks, boards[season], lineup, settings.team_count, rounds)
        )
    family = concat(family_parts)

    print(
        f"Internet drafts: {len(records)} stored; {len(train)} picks to fit, "
        f"{len(test)} held out. This league: {len(family)} picks, 2024-2026.\n"
    )
    rank_only = fit(train, rank_only=True)
    reactive = fit(train)

    chance = -np.log(CANDIDATES + 1)
    print(f"  {'':<34}{'log-lik/pick':>13}{'top pick right':>16}")
    for label, data in (("held-out internet drafts", test), ("this league's drafts", family)):
        print(f"  {label}")
        for name, model in (
            ("consensus rank only", rank_only),
            ("rank + roster + clock", reactive),
        ):
            print(f"    {name:<32}{model.log_likelihood(data):>13.3f}{model.accuracy(data):>15.1%}")
    print(f"  (picking at random among the {CANDIDATES + 1} options scores {chance:.3f})")

    full = fit(concat([train, test]))
    full.save(model_path())
    print(f"\n  Fit on all {len(train) + len(test)} internet picks; saved to {model_path()}.")
    print("  What moves a pick, by position (log-odds):")
    labels = ("fills a starter", "fills the flex", "per bench player held", "must fill now")
    print(f"    {'':<24}" + "".join(f"{p:>7}" for p in POSITIONS))
    for i, label in enumerate(labels):
        row = full.weights[:, 4 + i]
        print(f"    {label:<24}" + "".join(f"{w:>7.2f}" for w in row))
    print(f"    board weight: {full.board_weight:.2f} per log-place")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
