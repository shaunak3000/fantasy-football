"""A drafter that reacts to the board, fit on thousands of real drafts.

The bench's first opponent model only knew how far from consensus rank players
go. It drafted from a list shuffled once before the draft began, so nothing we
did could change what an opponent wanted — and any idea about drafting to throw
opponents off was untestable by construction.

This one chooses each pick the way a person does, as a trade-off between:

- **the board** — how high the player sits among those still available;
- **the roster** — whether he fills an empty starting slot, the flex, or only
  the bench, at his position;
- **the clock** — how far through the draft we are, by position (kickers and
  defences wait; quarterbacks drift earlier in some rooms than others);
- **the obligation** — a kicker or defence with the last picks running out.

It is a conditional logit over the top `CANDIDATES` players still on the board
plus one "a defence" option (historical boards carry no defences), fit by
maximum likelihood on Sleeper league drafts and checked against this league's
own drafts, which it never sees in fitting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import cache_path

POSITIONS = ("QB", "RB", "WR", "TE", "K", "DEF")
POSITION_INDEX = {p: i for i, p in enumerate(POSITIONS)}
DEF = POSITION_INDEX["DEF"]
CANDIDATES = 40
PHASES = 4
# Per-position features: one per draft phase, then fills-a-starter, fills-the-flex,
# bench depth already held, and must-fill-now.
FEATURES = PHASES + 4


def model_path():
    return cache_path("opponent_model.npz")


FLEX_ELIGIBILITY = {
    "FLEX": ("RB", "WR", "TE"),
    "WRRB_FLEX": ("RB", "WR"),
    "REC_FLEX": ("WR", "TE"),
    "RB/WR/TE": ("RB", "WR", "TE"),
    "RB/WR": ("RB", "WR"),
    "WR/TE": ("WR", "TE"),
}
SLOT_ALIASES = {"D/ST": "DEF", "DST": "DEF"}


@dataclass(frozen=True)
class Lineup:
    """A league's starting requirements, in the model's own position names."""

    starters: dict[str, int]
    flex: tuple[tuple[str, ...], ...]

    @classmethod
    def from_slots(cls, slots) -> Lineup | None:
        """From a list of slot names (Sleeper) or a slot -> count mapping (ESPN).

        Returns None for lineups the model does not describe, such as superflex or
        individual defensive players.
        """
        counts = dict(slots) if isinstance(slots, dict) else _tally(slots)
        starters = dict.fromkeys(POSITIONS, 0)
        flex = []
        for slot, n in counts.items():
            slot = SLOT_ALIASES.get(slot, slot)
            if slot in starters:
                starters[slot] += n
            elif slot in FLEX_ELIGIBILITY:
                flex.extend([FLEX_ELIGIBILITY[slot]] * n)
            elif slot not in ("BN", "IR", "Bench", "BE"):
                return None
        if starters["QB"] != 1:
            return None
        return cls(starters=starters, flex=tuple(flex))


def _tally(slots) -> dict[str, int]:
    counts: dict[str, int] = {}
    for slot in slots:
        counts[slot] = counts.get(slot, 0) + 1
    return counts


def position_features(counts, lineup: Lineup, round_num: int, rounds: int) -> np.ndarray:
    """The (positions x FEATURES) design for one drafter at one pick."""
    z = np.zeros((len(POSITIONS), FEATURES), dtype=np.float32)
    phase = min(int(PHASES * (round_num - 1) / max(rounds, 1)), PHASES - 1)
    z[:, phase] = 1.0

    spare = {p: max(counts.get(p, 0) - lineup.starters[p], 0) for p in POSITIONS}
    flex_open: set[str] = set()
    for eligible in lineup.flex:
        filler = next((p for p in eligible if spare[p] > 0), None)
        if filler is None:
            flex_open.update(eligible)
        else:
            spare[filler] -= 1

    picks_left = rounds - round_num + 1
    unfilled_mandatory = sum(
        1 for p in ("K", "DEF") if lineup.starters[p] and counts.get(p, 0) < lineup.starters[p]
    )
    for i, p in enumerate(POSITIONS):
        short = counts.get(p, 0) < lineup.starters[p]
        z[i, PHASES] = float(short)
        z[i, PHASES + 1] = float(not short and p in flex_open)
        z[i, PHASES + 2] = float(spare[p])
        z[i, PHASES + 3] = float(p in ("K", "DEF") and short and picks_left <= unfilled_mandatory)
    return z


@dataclass
class Choices:
    """Every pick, as the choice the drafter faced."""

    board: np.ndarray  # (n, CANDIDATES + 1) -log(place on the remaining board)
    position: np.ndarray  # (n, CANDIDATES + 1) position index; -1 pads an empty seat
    chosen: np.ndarray  # (n,) index of the pick within the candidates
    design: np.ndarray  # (n, positions, FEATURES)

    def __len__(self) -> int:
        return len(self.chosen)


def draft_choices(picks, board_order, lineup: Lineup, teams: int, rounds: int) -> Choices:
    """Turn one draft into choices.

    `picks` is the draft in order as (slot, position, board key or None).
    `board_order` lists the board's keys best first, with their positions, as
    (key, position). Picks of players off the board, and picks below the top
    candidates, still update the drafter's roster but are not fit: the model
    only ever chooses among the candidates, so it is fit on the same footing.
    """
    remaining = list(board_order)
    remaining_keys = [k for k, _ in remaining]
    rosters: dict[int, dict[str, int]] = {}
    boards, positions, chosen, designs = [], [], [], []

    for pick_index, (slot, pick_position, key) in enumerate(picks):
        round_num = pick_index // teams + 1
        counts = rosters.setdefault(slot, {})
        top = remaining[:CANDIDATES]
        target = None
        if pick_position == "DEF":
            target = CANDIDATES
        elif key is not None:
            target = next((i for i, (k, _) in enumerate(top) if k == key), None)

        if target is not None and pick_position in POSITION_INDEX:
            board = np.full(CANDIDATES + 1, -np.log(CANDIDATES + 1), dtype=np.float32)
            pos = np.full(CANDIDATES + 1, -1, dtype=np.int8)
            for i, (_, p) in enumerate(top):
                board[i] = -np.log(i + 1)
                pos[i] = POSITION_INDEX.get(p, -1)
            pos[CANDIDATES] = DEF
            boards.append(board)
            positions.append(pos)
            chosen.append(target)
            designs.append(position_features(counts, lineup, round_num, rounds))

        if key is not None and key in remaining_keys:
            at = remaining_keys.index(key)
            del remaining[at]
            del remaining_keys[at]
        if pick_position:
            counts[pick_position] = counts.get(pick_position, 0) + 1

    if not chosen:
        return Choices(
            np.zeros((0, CANDIDATES + 1), np.float32),
            np.zeros((0, CANDIDATES + 1), np.int8),
            np.zeros(0, np.int64),
            np.zeros((0, len(POSITIONS), FEATURES), np.float32),
        )
    return Choices(np.stack(boards), np.stack(positions), np.array(chosen), np.stack(designs))


def concat(parts: list[Choices]) -> Choices:
    parts = [p for p in parts if len(p)]
    return Choices(
        np.concatenate([p.board for p in parts]),
        np.concatenate([p.position for p in parts]),
        np.concatenate([p.chosen for p in parts]),
        np.concatenate([p.design for p in parts]),
    )


@dataclass(frozen=True)
class OpponentModel:
    board_weight: float
    weights: np.ndarray  # (positions, FEATURES)
    n_choices: int = 0

    def utilities(self, board, position, design) -> np.ndarray:
        by_position = np.einsum("npf,pf->np", design, self.weights)
        safe = np.where(position < 0, 0, position)
        u = self.board_weight * board + np.take_along_axis(by_position, safe.astype(np.int64), 1)
        return np.where(position < 0, -np.inf, u)

    def probabilities(self, choices: Choices) -> np.ndarray:
        u = self.utilities(choices.board, choices.position, choices.design)
        u = u - u.max(axis=1, keepdims=True)
        e = np.exp(u)
        return e / e.sum(axis=1, keepdims=True)

    def log_likelihood(self, choices: Choices) -> float:
        p = self.probabilities(choices)
        return float(np.log(p[np.arange(len(choices)), choices.chosen] + 1e-12).mean())

    def accuracy(self, choices: Choices) -> float:
        p = self.probabilities(choices)
        return float((p.argmax(axis=1) == choices.chosen).mean())

    def choose(self, top_positions, counts, lineup: Lineup, round_num, rounds, rng) -> int:
        """One pick: an index into `top_positions` (best first), or CANDIDATES for a defence."""
        board = np.full((1, CANDIDATES + 1), -np.log(CANDIDATES + 1), dtype=np.float32)
        position = np.full((1, CANDIDATES + 1), -1, dtype=np.int8)
        k = min(len(top_positions), CANDIDATES)
        board[0, :k] = -np.log(np.arange(1, k + 1))
        position[0, :k] = [POSITION_INDEX.get(p, -1) for p in top_positions[:k]]
        position[0, CANDIDATES] = DEF
        design = position_features(counts, lineup, round_num, rounds)[None]
        u = self.utilities(board, position, design)[0]
        p = np.exp(u - u.max())
        return int(rng.choice(CANDIDATES + 1, p=p / p.sum()))

    def save(self, path) -> None:
        np.savez(path, board_weight=self.board_weight, weights=self.weights, n=self.n_choices)

    @classmethod
    def load(cls, path) -> OpponentModel:
        data = np.load(path)
        return cls(float(data["board_weight"]), data["weights"], int(data["n"]))


def fit(choices: Choices, steps: int = 400, rate: float = 0.05, l2: float = 1e-3, rank_only=False):
    """Maximum likelihood by Adam. `rank_only` fits the board term alone, as a baseline."""
    n = len(choices)
    params = np.zeros(1 + len(POSITIONS) * FEATURES)
    params[0] = 1.0
    m = np.zeros_like(params)
    v = np.zeros_like(params)
    onehot = np.zeros((n, CANDIDATES + 1), dtype=np.float32)
    onehot[np.arange(n), choices.chosen] = 1.0
    valid = choices.position >= 0

    for step in range(1, steps + 1):
        model = OpponentModel(params[0], params[1:].reshape(len(POSITIONS), FEATURES))
        resid = (onehot - model.probabilities(choices)) * valid
        grad_board = (resid * choices.board).sum() / n
        per_position = np.zeros((n, len(POSITIONS)), dtype=np.float64)
        for j in range(len(POSITIONS)):
            per_position[:, j] = (resid * (choices.position == j)).sum(axis=1)
        grad_w = np.einsum("np,npf->pf", per_position, choices.design) / n
        grad = -np.concatenate([[grad_board], grad_w.ravel()]) + l2 * params
        grad[0] -= l2 * params[0]
        if rank_only:
            grad[1:] = 0.0
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        params -= rate * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)

    return OpponentModel(params[0], params[1:].reshape(len(POSITIONS), FEATURES), n)


def board_order(season: int) -> list[tuple[int, str]]:
    """That season's preseason consensus board as (espn id, position), best first."""
    from .history import board_with_ids

    board = board_with_ids(season).sort("consensus_rank")
    return [(int(r["espn_id"]), r["pos"]) for r in board.iter_rows(named=True)]


def sleeper_choices(records, boards: dict[int, list], espn_by_sleeper: dict[int, int]) -> Choices:
    """Choices from stored Sleeper drafts whose lineup the model can describe."""
    parts = []
    for record in records:
        lineup = Lineup.from_slots(record["roster_positions"])
        board = boards.get(record["season"])
        teams, rounds = record["teams"], record["rounds"]
        if lineup is None or not board or len(record["picks"]) != teams * rounds:
            continue
        on_board = {k for k, _ in board}
        picks = []
        for _, slot, player_id, position in record["picks"]:
            espn_id = espn_by_sleeper.get(int(player_id)) if str(player_id).isdigit() else None
            picks.append((slot, position, espn_id if espn_id in on_board else None))
        parts.append(draft_choices(picks, board, lineup, teams, rounds))
    return concat(parts)


def espn_choices(picks, board: list, lineup: Lineup, teams: int, rounds: int) -> Choices:
    """Choices from one of this league's own drafts (`draft.history.DraftPick`s)."""
    position_of = dict(board)
    sequence = []
    for pick in picks:
        if pick.espn_id in position_of:
            sequence.append((pick.team_name, position_of[pick.espn_id], pick.espn_id))
        else:
            # ESPN gives team defences negative ids; anything else off the board is
            # a deep player of unknown position, counted as a pick and nothing more.
            sequence.append((pick.team_name, "DEF" if pick.espn_id < 0 else None, None))
    return draft_choices(sequence, board, lineup, teams, rounds)
