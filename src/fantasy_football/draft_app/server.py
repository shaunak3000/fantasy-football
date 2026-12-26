"""Draft night in the browser: every player listed, click whoever was just picked.

    uv run python -m fantasy_football.draft_app            # opens the board
    uv run python -m fantasy_football.draft_app --season 2027

Replaces typing names into `live_draft manual`, which failed on draft night 2026
whenever a typed name did not match (every one of that night's 128 picks was on
the list; the names just would not resolve). Nothing to type now, and the search
box accepts any fragment of a name, team or city.

Runs on this machine only (127.0.0.1). Needs `live_draft prepare` to have built
the bundle. ESPN is optional: with it, the app finds our slot and the team
names, and a button pulls in any picks ESPN has published; without it, it runs
on the cached league settings and you set the slot by hand.
"""

from __future__ import annotations

import json
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from espn_api.football import League

from ..config import cache_path, load_credentials
from ..data.espn import fetch_raw_settings, load_settings_snapshot, parse_settings
from ..draft.cache import load_bundle
from ..draft.live import DraftFeed, draft_order, my_team_id, slot_for_team
from ..live_draft import ROUNDS, SEASON
from .session import DraftSession, lost_season_ids

PAGE = Path(__file__).with_name("index.html")
PORT = 8765


def _connect(creds, season):
    """The league, its settings, our slot and team names — or offline fallbacks."""
    try:
        league = League(
            league_id=creds.league_id, year=season, espn_s2=creds.espn_s2, swid=creds.swid
        )
        settings = parse_settings(fetch_raw_settings(league), creds.league_id, season)
        order = draft_order(league)
        names = {team.team_id: team.team_name.strip() for team in league.teams}
        teams = {slot: names.get(team_id, f"Slot {slot}") for slot, team_id in enumerate(order, 1)}
        slot = slot_for_team(order, my_team_id(league, creds.swid))
        return league, settings, teams, slot, None
    except Exception as exc:  # noqa: BLE001 - offline is a mode, not a failure
        try:
            settings = load_settings_snapshot(creds.league_id, season)
        except FileNotFoundError:
            message = f"ESPN unreachable ({exc}) and no cached settings for {season}."
            raise SystemExit(message) from None
        return None, settings, {}, None, f"ESPN unreachable ({type(exc).__name__}); offline mode"


class App:
    def __init__(self, session: DraftSession, league, creds, season, notice=None):
        self.session = session
        self.league = league
        self.creds = creds
        self.season = season
        self.notice = notice
        self.lock = threading.Lock()

    def state(self, message=None, error=None) -> dict:
        view = self.session.view()
        view["message"] = message
        view["error"] = error
        bundle = self.session.bundle
        stale = (
            f"Rankings are {bundle.age_hours / 24:.0f} days old: run 'live_draft prepare'"
            if getattr(bundle, "is_stale", False)
            else None
        )
        view["notice"] = " · ".join(filter(None, [self.notice, stale])) or None
        return view

    def handle(self, action: str, body: dict) -> dict:
        with self.lock:
            try:
                if action == "pick":
                    return self.state(message=f"Recorded {self.session.record(int(body['id']))}")
                if action == "unlisted":
                    self.session.record_unlisted()
                    return self.state(message="Recorded a pick that is not on the list")
                if action == "undo":
                    removed = self.session.undo()
                    return self.state(message=f"Undid {removed}" if removed else "Nothing to undo")
                if action == "slot":
                    self.session.set_slot(int(body["slot"]))
                    return self.state(message=f"You are drafting from slot {self.session.my_slot}")
                if action == "reset":
                    self.session.reset()
                    return self.state(message="Started over")
                if action == "espn":
                    return self.pull_from_espn()
            except (ValueError, KeyError) as exc:
                return self.state(error=str(exc))
        return self.state(error=f"Unknown action {action!r}")

    def pull_from_espn(self) -> dict:
        """Take ESPN's picks when it has at least as many as we do; never fewer."""
        league, settings, teams, slot, notice = _connect(self.creds, self.season)
        if league is None:
            return self.state(error=notice)
        self.league, self.notice = league, None
        self.session.teams = teams or self.session.teams
        if slot:
            self.session.set_slot(slot)
        feed = DraftFeed(league=league)
        feed.poll()
        if feed.last_error:
            return self.state(error=f"ESPN feed: {feed.last_error}")
        theirs = [p.player_id for p in feed.picks]
        if len(theirs) < len(self.session.drafted):
            return self.state(
                message=f"ESPN shows {len(theirs)} picks and you have "
                f"{len(self.session.drafted)}; kept yours. (ESPN often publishes "
                "nothing until the draft ends.)"
            )
        self.session.adopt(theirs)
        return self.state(message=f"Loaded {len(theirs)} picks from ESPN")


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, body: bytes, content_type: str):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload: dict):
            self._send(HTTPStatus.OK, json.dumps(payload).encode(), "application/json")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                with app.lock:
                    self._json(app.state())
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

        def do_POST(self):
            if not self.path.startswith("/api/"):
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
                return
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            self._json(app.handle(self.path.removeprefix("/api/"), body))

        def log_message(self, *args):
            pass

    return Handler


def serve(app: App, port: int = PORT) -> ThreadingHTTPServer:
    for candidate in range(port, port + 20):
        try:
            return ThreadingHTTPServer(("127.0.0.1", candidate), make_handler(app))
        except OSError:
            continue
    raise SystemExit(f"No free port between {port} and {port + 19}.")


def main(argv: list[str]) -> int:
    season = int(argv[argv.index("--season") + 1]) if "--season" in argv else SEASON
    bundle = load_bundle(season)
    if bundle is None:
        print(f"No prepared bundle for {season}. Run:  live_draft prepare", file=sys.stderr)
        return 1

    creds = load_credentials()
    league, settings, teams, slot, notice = _connect(creds, season)
    path = cache_path(f"draft_night_{season}.json")
    session = DraftSession.open(bundle, settings, season, ROUNDS, path, slot, teams)
    try:
        session.lost_season = lost_season_ids(season)
    except Exception as exc:  # noqa: BLE001 - a tag, never worth failing draft night
        print(f"  lost-season tags unavailable ({exc})")
    app = App(session, league, creds, season, notice)

    server = serve(app)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Draft board: {url}")
    print(f"  slot {session.my_slot}, {len(session.drafted)} picks saved in {path}")
    if notice:
        print(f"  {notice}")
    if bundle.is_stale:
        print(f"  WARNING: bundle is {bundle.age_hours:.0f}h old - run 'live_draft prepare'.")
    print("  Ctrl-C to stop. Picks are saved after every click.")
    if "--no-browser" not in argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Your picks are saved.")
    return 0
