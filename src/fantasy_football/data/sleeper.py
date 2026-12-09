"""Real league drafts from Sleeper's public API, to learn how people actually draft.

Our own league gives three drafts, 24 drafters. That is too little to model how
an opponent reacts to the board, which is what testing any draft-as-chess idea
needs. Sleeper's API is public, read-only and unauthenticated, and every league
draft on it is a real one, pick by pick.

There is no endpoint that lists drafts, so leagues are found by following
league-mates: a user's leagues, the users in those leagues, their leagues, and
so on, each league also walked back through its earlier seasons.

Only picks and league settings are stored, never usernames or user ids. Calls
are spaced to stay under half of Sleeper's published 1,000-per-minute limit.

    uv run python -m fantasy_football.data.sleeper [target_drafts] [seed_username ...]
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

from ..config import cache_path

BASE = "https://api.sleeper.app/v1"
USER_AGENT = "fantasy-research-script"
MIN_INTERVAL = 0.12
RETRIES = 4
DISCOVERY_SEASONS = (2026, 2025)
OLDEST_SEASON = 2021
DEFAULT_SEEDS = ("matt",)


def drafts_path() -> Path:
    return cache_path("sleeper_drafts.jsonl")


class Client:
    def __init__(self):
        self._last = 0.0
        self.calls = 0

    def get(self, path: str):
        for attempt in range(RETRIES):
            wait = MIN_INTERVAL - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            self.calls += 1
            request = urllib.request.Request(BASE + path, headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    return json.load(response)
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    return None
                if error.code != 429 and error.code < 500:
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                pass
            time.sleep(2.0 * 2**attempt)
        return None


def _position(pick: dict) -> str | None:
    return (pick.get("metadata") or {}).get("position")


def draft_record(client: Client, league: dict) -> dict | None:
    """One league's draft, if it is a completed redraft snake with a single-QB lineup."""
    positions = league.get("roster_positions") or []
    if (league.get("settings") or {}).get("type", 0) != 0:
        return None
    if positions.count("QB") != 1 or "SUPER_FLEX" in positions:
        return None
    draft_id = league.get("draft_id")
    draft = client.get(f"/draft/{draft_id}") if draft_id else None
    if not draft or draft.get("type") != "snake" or draft.get("status") != "complete":
        return None
    picks = client.get(f"/draft/{draft_id}/picks") or []
    if not picks or any(p.get("is_keeper") for p in picks):
        return None
    return {
        "season": int(league["season"]),
        "league_id": league["league_id"],
        "teams": int(league.get("total_rosters") or 0),
        "rounds": int((draft.get("settings") or {}).get("rounds") or 0),
        "rec": float((league.get("scoring_settings") or {}).get("rec") or 0.0),
        "roster_positions": positions,
        "start_time": draft.get("start_time"),
        "picks": [
            [p["pick_no"], p["draft_slot"], p["player_id"], _position(p)]
            for p in sorted(picks, key=lambda pick: pick["pick_no"])
        ],
    }


def crawl(target: int, seeds=DEFAULT_SEEDS, out: Path | None = None) -> int:
    """Append drafts to `out` until `target` are stored; returns how many were added."""
    out = out or drafts_path()
    seen_leagues: set[str] = set()
    if out.exists():
        with out.open() as f:
            seen_leagues = {json.loads(line)["league_id"] for line in f}
    stored = len(seen_leagues)
    added = 0

    client = Client()
    queue: deque[str] = deque()
    seen_users: set[str] = set()
    for name in seeds:
        user = client.get(f"/user/{name}")
        if user:
            queue.append(user["user_id"])
            seen_users.add(user["user_id"])

    with out.open("a") as f:
        while queue and stored < target:
            user_id = queue.popleft()
            leagues = [
                league
                for season in DISCOVERY_SEASONS
                for league in client.get(f"/user/{user_id}/leagues/nfl/{season}") or []
            ]
            for league in leagues:
                current = league
                while current and current["league_id"] not in seen_leagues:
                    seen_leagues.add(current["league_id"])
                    record = draft_record(client, current)
                    if record:
                        f.write(json.dumps(record) + "\n")
                        f.flush()
                        stored += 1
                        added += 1
                    previous = current.get("previous_league_id")
                    if not previous or previous == "0" or int(current["season"]) <= OLDEST_SEASON:
                        break
                    current = client.get(f"/league/{previous}")

                for member in client.get(f"/league/{league['league_id']}/users") or []:
                    if member["user_id"] not in seen_users:
                        seen_users.add(member["user_id"])
                        queue.append(member["user_id"])
            if added and added % 100 == 0:
                print(f"  {stored} drafts stored, {client.calls} calls", flush=True)

    print(f"{stored} drafts stored ({added} new), {client.calls} calls.")
    return added


if __name__ == "__main__":
    args = sys.argv[1:]
    target = int(args[0]) if args and args[0].isdigit() else 2000
    seeds = tuple(a for a in args if not a.isdigit()) or DEFAULT_SEEDS
    crawl(target, seeds)
