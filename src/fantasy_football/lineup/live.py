"""A matchup already under way.

Once a game kicks off its players are locked in place, and whatever they have
scored is in the books. The pre-week view ignores both: in week 4 of 2026 it
reported a 59% chance against an opponent already ahead on Thursday's points,
when the honest number was about 40%, and it kept recommending swaps of players
who had already played. This splits each side into what is banked — locked
starters, their points so far, plus the unplayed share of any game still in
progress — and the slots still open, which are the only ones worth optimizing.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import sqrt

from espn_api.football.constant import POSITION_MAP

from ..season.league_state import BENCH_SLOT_IDS

#: Wall-clock length of an NFL game, for how much of one in progress is left.
GAME_SECONDS = 3.25 * 3600


@dataclass(frozen=True)
class Kickoff:
    """One rostered player's game this week, as the box score reports it."""

    points: float
    #: Unix time the game kicked off (or will).
    starts: float


@dataclass
class Banked:
    """A side's locked starters: points scored plus what their games still owe."""

    mean: float = 0.0
    variance: float = 0.0
    locked: frozenset = frozenset()
    #: Starting slots locked players already fill, by slot name.
    filled: dict | None = None

    @property
    def sd(self) -> float:
        return sqrt(self.variance)


def elapsed(starts: float, now: float) -> float:
    """Fraction of a game played, 0 before kickoff and 1 once it is over."""
    return min(max((now - starts) / GAME_SECONDS, 0.0), 1.0)


def bank(week_roster: list, kickoffs: dict[int, Kickoff], now: float) -> Banked:
    """What a side has locked in. `week_roster` holds this week's numbers."""
    banked = Banked(filled={})
    locked = set()
    for player in week_roster:
        game = kickoffs.get(player.espn_id)
        if game is None or now < game.starts:
            continue
        locked.add(player.espn_id)
        if player.slot_id in BENCH_SLOT_IDS or player.slot_id not in POSITION_MAP:
            continue
        slot = POSITION_MAP[player.slot_id]
        banked.filled[slot] = banked.filled.get(slot, 0) + 1
        left = 1.0 - elapsed(game.starts, now)
        banked.mean += game.points + player.mean * left
        banked.variance += (player.sd**2) * left
    banked.locked = frozenset(locked)
    return banked


def open_settings(settings, banked: Banked):
    """The league settings with the slots locked starters fill taken out."""
    filled = banked.filled or {}
    slots = {
        slot: max(count - filled.get(slot, 0), 0) for slot, count in settings.starting_slots.items()
    }
    return replace(settings, starting_slots=slots)


def unlocked(week_roster: list, banked: Banked) -> list:
    return [p for p in week_roster if p.espn_id not in banked.locked]
