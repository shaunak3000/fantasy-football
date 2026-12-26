import json
import threading
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest

from fantasy_football.draft.model import PickModel
from fantasy_football.draft.strategies import lineup_first
from fantasy_football.draft_app.server import App, serve
from fantasy_football.draft_app.session import DraftSession, search_key
from fantasy_football.projections.ensemble import Projection


class Settings:
    starting_slots = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "RB/WR/TE": 1, "K": 1, "D/ST": 1}
    team_count = 8


def player(espn_id, name, position, team="X"):
    return Projection(
        player=name,
        position=position,
        team=team,
        espn_id=espn_id,
        consensus_rank=espn_id,
        consensus_overall_rank=espn_id,
        espn_rank=espn_id,
        blended_rank=float(espn_id),
        mean=300.0 - espn_id,
        sd=40.0,
        replacement=100.0,
    )


NAMED = [
    player(1, "Amon-Ra St. Brown", "WR", "DET"),
    player(2, "Ja'Marr Chase", "WR", "CIN"),
    player(3, "Harold Fannin Jr.", "TE", "CLE"),
    player(-16034, "Houston Texans", "D/ST", "HOU"),
]


def typed(query: str, key: str) -> bool:
    """What the page does: every typed word starts some word of the key."""
    from fantasy_football.draft_app.session import _plain

    words = key.split()
    return all(any(w.startswith(t) for w in words) for t in _plain(query).split())


@pytest.mark.parametrize(
    "query, name",
    [
        ("st brown", "Amon-Ra St. Brown"),
        ("St. Brown", "Amon-Ra St. Brown"),
        ("amonra", "Amon-Ra St. Brown"),
        ("amon ra", "Amon-Ra St. Brown"),
        ("jamarr", "Ja'Marr Chase"),
        ("ja'marr", "Ja'Marr Chase"),
        ("fannin", "Harold Fannin Jr."),
        ("texans", "Houston Texans"),
        ("hou d", "Houston Texans"),
        ("houston defense", "Houston Texans"),
        ("texans dst", "Houston Texans"),
    ],
)
def test_the_ways_people_type_a_name_all_find_the_player(query, name):
    by_name = {p.player: p for p in NAMED}
    hits = [p.player for p in NAMED if typed(query, search_key(p))]
    assert hits == [name], (query, hits)
    assert by_name[name]


def board():
    positions = ["WR", "RB", "WR", "RB", "QB", "TE"] * 30 + ["K"] * 10 + ["D/ST"] * 10
    return [player(i + 1, f"Player {i + 1}", pos) for i, pos in enumerate(positions)]


def bundle():
    model = PickModel(ranks=np.arange(1, 400), drift=np.zeros(399), spread=np.full(399, 3.0))
    return SimpleNamespace(
        projections=SimpleNamespace(projections=board()), pick_model=model, adp={}
    )


def session(tmp_path, slot=3):
    return DraftSession.open(bundle(), Settings(), 2027, 16, tmp_path / "draft.json", slot)


class TestSession:
    def test_picks_survive_a_restart(self, tmp_path):
        first = session(tmp_path)
        for espn_id in (1, 2, 3):
            first.record(espn_id)
        again = DraftSession.open(bundle(), Settings(), 2027, 16, tmp_path / "draft.json", None)
        assert again.drafted == [1, 2, 3]
        assert again.my_slot == 3
        assert again.state.my_roster == [3]

    def test_a_drafted_player_cannot_be_picked_twice(self, tmp_path):
        s = session(tmp_path)
        s.record(1)
        with pytest.raises(ValueError, match="already drafted"):
            s.record(1)

    def test_an_unlisted_pick_still_advances_the_draft(self, tmp_path):
        s = session(tmp_path, slot=1)
        s.record_unlisted()
        view = s.view()
        assert view["pick"] == 2
        assert view["lineup"][-1]["name"] == "Unlisted pick"

    def test_undo_removes_the_last_pick(self, tmp_path):
        s = session(tmp_path)
        s.record(1)
        s.record(2)
        assert s.undo() == "Player 2"
        assert s.drafted == [1]

    def test_changing_slot_changes_whose_picks_are_ours(self, tmp_path):
        s = session(tmp_path, slot=1)
        s.record(1)
        s.record(2)
        s.set_slot(2)
        assert s.state.my_roster == [2]

    def test_the_recommendation_is_the_live_rule(self, tmp_path):
        s = session(tmp_path, slot=3)
        s.record(1)
        s.record(2)
        view = s.view()
        by_id = {p.espn_id: p for p in s.bundle.projections.projections}
        expected = lineup_first(s.state, s.bundle.projections.projections, Settings(), by_id)
        assert view["my_turn"] and view["recommendation"]["id"] == expected

    def test_at_the_turn_it_names_both_picks(self, tmp_path):
        s = session(tmp_path, slot=8)
        for espn_id in range(1, 8):
            s.record(espn_id)
        view = s.view()
        assert view["recommendation"]["then"] is not None

    def test_drafted_players_leave_the_list(self, tmp_path):
        s = session(tmp_path)
        s.record(1)
        assert 1 not in {p["id"] for p in s.view()["players"]}


def test_the_server_records_a_click(tmp_path):
    app = App(session(tmp_path), league=None, creds=None, season=2027)
    server = serve(app, port=18765)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "Draft board" in page
        request = urllib.request.Request(
            base + "/api/pick",
            data=json.dumps({"id": 1}).encode(),
            headers={"Content-Type": "application/json"},
        )
        state = json.loads(urllib.request.urlopen(request).read())
        assert state["message"] == "Recorded Player 1" and state["pick"] == 2
        state = json.loads(urllib.request.urlopen(base + "/api/state").read())
        assert state["log"][0]["name"] == "Player 1"
    finally:
        server.shutdown()
        server.server_close()


def test_at_the_turn_nobody_is_flagged_as_likely_gone(tmp_path):
    s = session(tmp_path, slot=8)
    for espn_id in range(1, 8):
        s.record(espn_id)
    view = s.view()
    assert view["back_to_back"]
    assert all(p["lasts"] is None for p in view["players"])


def test_lost_season_players_are_tagged(tmp_path):
    s = session(tmp_path)
    s.lost_season = {5}
    tagged = {p["id"] for p in s.view()["players"] if p["lost_season"]}
    assert tagged == {5}
