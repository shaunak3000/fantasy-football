"""The draft as the app sees it: every pick so far, saved after each click.

State is only ever the ordered list of drafted player ids plus our slot; who
owns each pick follows from the snake order, so nothing else can drift. It is
written to disk after every change, so a closed tab, a crash or a restart
resumes exactly where the draft is.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from ..data.ids import normalize_name
from ..draft.board_view import board_view
from ..draft.lineup_value import FLEX_ELIGIBILITY
from ..draft.state import DraftState, snake_slot_for_pick
from ..draft.strategies import lineup_first

# Ids for picks nobody can name, below anything ESPN uses (defences are -16001
# to -16034). Keeps the pick count right, which every later number depends on.
UNLISTED_BASE = -1000
SURVIVAL_TRIALS = 250
SURVIVAL_ROWS = 12
SLOT_ORDER = ("QB", "RB", "WR", "TE", "RB/WR/TE", "RB/WR", "WR/TE", "OP", "D/ST", "K")


def _plain(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", ascii_text.lower()).strip()


def search_key(player) -> str:
    """Every word someone might type for this player.

    Punctuation splits words ("St. Brown", "Amon-Ra", "Ja'Marr"), the name also
    appears run together ("amonra", "jamarr"), and the repo's own normaliser adds
    the nickname aliases. Defences answer to their city, nickname, abbreviation
    and "dst", "def" or "defense".
    """
    plain = _plain(player.player)
    words = [plain, plain.replace(" ", ""), normalize_name(player.player), _plain(player.team)]
    words.append(_plain(player.position))
    if player.position == "D/ST":
        words.append("dst def defense")
    return " ".join(words)


# A player who played fewer than this many games last season scored about one
# point a week under his rank, 2011-2025 (PLAN.md step 17). Shown, never acted on.
LOST_SEASON_GAMES = 8


def lost_season_ids(season: int) -> set[int]:
    """ESPN ids of veterans who played fewer than LOST_SEASON_GAMES games last season."""
    import polars as pl

    from ..data.nflverse import load_player_ids, load_weekly_stats

    stats = load_weekly_stats([season - 1]).filter(pl.col("season_type") == "REG")
    games = dict(stats.group_by("player_id").len().iter_rows())
    ids = load_player_ids().filter(
        pl.col("espn_id").is_not_null()
        & pl.col("gsis_id").is_not_null()
        & pl.col("draft_year").is_not_null()
        & (pl.col("draft_year") < season)
    )
    return {
        int(r["espn_id"])
        for r in ids.iter_rows(named=True)
        if games.get(r["gsis_id"], 0) < LOST_SEASON_GAMES
    }


@dataclass
class DraftSession:
    bundle: object
    settings: object
    season: int
    rounds: int
    path: Path
    my_slot: int
    teams: dict[int, str] = field(default_factory=dict)
    drafted: list[int] = field(default_factory=list)
    lost_season: set[int] = field(default_factory=set)

    def __post_init__(self):
        self.by_id = {p.espn_id: p for p in self.bundle.projections.projections}

    @classmethod
    def open(cls, bundle, settings, season, rounds, path, my_slot, teams=None) -> DraftSession:
        """Resume the saved draft at `path` if there is one for this season."""
        drafted: list[int] = []
        if path.exists():
            saved = json.loads(path.read_text())
            if saved.get("season") == season:
                drafted = saved["drafted"]
                my_slot = my_slot or saved["my_slot"]
        return cls(bundle, settings, season, rounds, path, my_slot or 1, teams or {}, drafted)

    @property
    def state(self) -> DraftState:
        state = DraftState(
            team_count=self.settings.team_count, rounds=self.rounds, my_slot=self.my_slot
        )
        for pick in self.drafted:
            state.record(pick, mine=state.is_my_turn)
        return state

    def _commit(self) -> None:
        self.path.write_text(
            json.dumps({"season": self.season, "my_slot": self.my_slot, "drafted": self.drafted})
        )

    def record(self, espn_id: int) -> str:
        if espn_id not in self.by_id:
            raise ValueError("That player is not on the list.")
        if espn_id in self.drafted:
            raise ValueError(f"{self.by_id[espn_id].player} is already drafted.")
        if self.state.is_complete:
            raise ValueError("The draft is complete.")
        self.drafted.append(espn_id)
        self._commit()
        return self.by_id[espn_id].player

    def record_unlisted(self) -> None:
        if self.state.is_complete:
            raise ValueError("The draft is complete.")
        self.drafted.append(UNLISTED_BASE - len(self.drafted))
        self._commit()

    def undo(self) -> str | None:
        if not self.drafted:
            return None
        removed = self.drafted.pop()
        self._commit()
        return self._label(removed)

    def set_slot(self, slot: int) -> None:
        if not 1 <= slot <= self.settings.team_count:
            raise ValueError(f"Slot must be 1-{self.settings.team_count}.")
        self.my_slot = slot
        self._commit()

    def adopt(self, picks: list[int]) -> None:
        """Replace the picks with ESPN's, which are authoritative when they arrive."""
        self.drafted = list(picks)
        self._commit()

    def reset(self) -> None:
        self.drafted = []
        self._commit()

    def _label(self, espn_id: int) -> str:
        player = self.by_id.get(espn_id)
        return player.player if player else "Unlisted pick"

    def view(self) -> dict:
        state = self.state
        settings = self.settings
        complete = state.is_complete
        taken = state.drafted_set
        projections = self.bundle.projections.projections

        rows = []
        if not complete:
            rows = board_view(
                state,
                projections,
                self.bundle.pick_model,
                settings,
                top=SURVIVAL_ROWS,
                trials=SURVIVAL_TRIALS,
                adp=getattr(self.bundle, "adp", None),
            )
        # At the turn we pick again immediately, so "will he last" is always yes.
        back_to_back = state.is_my_turn and state.picks_until_my_next() == 0
        survival = {} if back_to_back else {row.espn_id: row.survival for row in rows}
        best = next((row for row in rows if row.recommended), None)

        recommendation = None
        if best is not None:
            recommendation = {
                "id": best.espn_id,
                "name": best.player,
                "position": best.position,
                "team": best.team,
                "why": best.rationale(),
                "then": self._then(state, best.espn_id),
            }

        on_clock = (
            None if complete else snake_slot_for_pick(state.current_pick, settings.team_count)
        )
        adp = getattr(self.bundle, "adp", None) or {}
        available = sorted(
            (p for p in projections if p.espn_id not in taken),
            key=lambda p: p.consensus_overall_rank,
        )
        return {
            "season": self.season,
            "pick": min(state.current_pick, state.total_picks),
            "round": state.round_of(min(state.current_pick, state.total_picks)),
            "total_picks": state.total_picks,
            "complete": complete,
            "my_slot": self.my_slot,
            "team_count": settings.team_count,
            "teams": {str(slot): name for slot, name in self.teams.items()},
            "on_clock": on_clock,
            "my_turn": state.is_my_turn and not complete,
            "picks_until_mine": state.picks_until_my_next(),
            "back_to_back": back_to_back,
            "recommendation": recommendation,
            "lineup": self._lineup(state),
            "players": [
                {
                    "id": p.espn_id,
                    "name": p.player,
                    "position": p.position,
                    "team": p.team,
                    "rank": p.consensus_overall_rank,
                    "pos_rank": p.consensus_rank,
                    "adp": adp.get(p.espn_id),
                    "lasts": survival.get(p.espn_id),
                    "search": search_key(p),
                    "lost_season": p.espn_id in self.lost_season,
                }
                for p in available
            ],
            "log": [
                {
                    "pick": i + 1,
                    "round": state.round_of(i + 1),
                    "slot": snake_slot_for_pick(i + 1, settings.team_count),
                    "name": self._label(pick),
                    "position": self.by_id[pick].position if pick in self.by_id else "",
                }
                for i, pick in reversed(list(enumerate(self.drafted)))
            ],
        }

    def _then(self, state, first_id) -> dict | None:
        """At the turn we pick twice in a row, so the second pick is knowable now."""
        if not state.is_my_turn or state.picks_until_my_next() != 0:
            return None
        ahead = DraftState(
            team_count=state.team_count,
            rounds=state.rounds,
            my_slot=state.my_slot,
            drafted=list(state.drafted),
            my_roster=list(state.my_roster),
        )
        ahead.record_my_pick(first_id)
        second = lineup_first(ahead, self.bundle.projections.projections, self.settings, self.by_id)
        player = self.by_id.get(second)
        return (
            None
            if player is None
            else {"id": second, "name": player.player, "position": player.position}
        )

    def _lineup(self, state) -> list[dict]:
        """Our roster laid out in the league's starting slots, then the bench."""
        mine = sorted(
            (self.by_id[i] for i in state.my_roster if i in self.by_id),
            key=lambda p: p.consensus_overall_rank,
        )
        unlisted = sum(1 for i in state.my_roster if i not in self.by_id)
        slots = sorted(
            self.settings.starting_slots.items(),
            key=lambda item: SLOT_ORDER.index(item[0]) if item[0] in SLOT_ORDER else 99,
        )
        out = []
        for slot, count in slots:
            eligible = FLEX_ELIGIBILITY.get(slot, (slot,))
            for _ in range(int(count)):
                player = next((p for p in mine if p.position in eligible), None)
                if player is not None:
                    mine.remove(player)
                label = "FLEX" if slot in FLEX_ELIGIBILITY else slot
                out.append(
                    {
                        "slot": label,
                        "name": player.player if player else None,
                        "position": player.position if player else None,
                    }
                )
        for player in mine:
            out.append({"slot": "BN", "name": player.player, "position": player.position})
        out.extend({"slot": "BN", "name": "Unlisted pick", "position": ""} for _ in range(unlisted))
        return out
