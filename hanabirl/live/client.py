"""Play a trained agent on hanab.live as a bot account.

    python play_live.py --run outputs/<run>            # credentials from HANABI_USERNAME / HANABI_PASSWORD or .env

Then, on the site: create a 2-player table (No Variant, no special options), and send the bot a private message
`/join` (in the lobby chat: `/pm <bot name> /join`). Start the game; the bot plays its turns.

Protocol notes come from the site's server source (server/protocol/src in hanabi-live): every frame is JSON; our
requests are {"id", "request", "data"}, the server answers {"reply": id, "data" | "error"} and also sends
{"event", "data"} on its own.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path

import requests
import websocket

from hanabirl.live.mirror import GameMirror, MirrorError
from hanabirl.policy import Policy

log = logging.getLogger("hanabirl.live")

SUPPORTED_VARIANT = "r-y-g-b-p"  # No Variant
UNSUPPORTED_OPTIONS = ("deckPlays", "emptyClues", "oneExtraCard", "oneLessCard", "allOrNothing")


def describe(mirror: GameMirror, action: int) -> str:
    hs, nc = mirror.hs, mirror.nc
    if action < hs:
        return f"discard slot {action} (oldest=0)"
    if action < 2 * hs:
        return f"play slot {action - hs} (oldest=0)"
    a = action - 2 * hs
    colors = ["red", "yellow", "green", "blue", "purple"]
    if a < (mirror.n - 1) * nc:
        return f"clue {colors[a % nc]}"
    return f"clue {a - (mirror.n - 1) * nc + 1}"


class Game:
    def __init__(self, table_id: int, player_names: list[str], our_index: int, policy_state=None):
        self.table_id = table_id
        self.policy_state = policy_state
        self.probs = None
        self.fed_turn = -1
        self.players = player_names
        self.mirror = GameMirror(len(player_names), our_index)
        self.broken = False
        self.acted_turn = -1
        self.end_condition = None

    def summary(self) -> str:
        st = self.mirror.state
        if st is None:
            return "no moves"
        score = int(st.fireworks.sum())
        lives = int(st.life_tokens.sum())
        result = 0 if lives == 0 else score
        return (f"score {result}/25 (fireworks {score}, lives left {lives}), {self.mirror.turns} turns, "
                f"end: {self.end_condition}")


class LiveBot:
    def __init__(self, policy: Policy, host: str, username: str, password: str, secure: bool = True,
                 create_account: bool = False, allowed: set[str] | None = None):
        self.policy = policy
        self.host = host
        self.http = "https" if secure else "http"
        self.wsp = "wss" if secure else "ws"
        self.username = username
        self.password = password
        self.create_account = create_account
        self.allowed = allowed
        self.tables: dict[int, dict] = {}
        self.games: dict[int, Game] = {}
        # Shared replays of games we just played: we stay in them, because the table's owner can only restart
        # (play again with the same players) while all the original players are there.
        self.replays: set[int] = set()
        self.next_id = 1
        self.callbacks = {}
        self.lock = threading.Lock()
        self.ws = None

    # ---------- connection ----------

    def login_cookie(self) -> str:
        form = {"username": self.username, "password": self.password, "client": "bot"}
        if self.create_account:
            form["createAccount"] = "true"
        resp = requests.post(f"{self.http}://{self.host}/login", data=form, timeout=30)
        if resp.status_code != 200:
            raise SystemExit(f"login failed ({resp.status_code}): {resp.text[:300]}")
        if not resp.cookies:
            raise SystemExit("login returned no session cookie")
        return "; ".join(f"{k}={v}" for k, v in resp.cookies.items())

    def run(self, retry_delays=(10, 30, 60, 120, 300)):
        """Connect and play until interrupted. After a disconnect (e.g. server maintenance) log in again; the
        server's welcome lists the games we are still seated at, and their full history is replayed."""
        failures = 0
        while True:
            started = time.time()
            try:
                self.connect_once()
            except KeyboardInterrupt:
                raise
            except (requests.RequestException, SystemExit) as e:
                log.error("connection attempt failed: %s", e)
            if time.time() - started > 300:  # it had been up for a while: start the backoff again
                failures = 0
            delay = retry_delays[min(failures, len(retry_delays) - 1)]
            failures += 1
            log.info("reconnecting in %d s", delay)
            time.sleep(delay)

    def connect_once(self):
        cookie = self.login_cookie()
        log.info("logged in as %s", self.username)
        self.callbacks.clear()
        self.games.clear()  # rebuilt from the full event history when we re-attend
        self.ws = websocket.WebSocketApp(
            f"{self.wsp}://{self.host}/ws?client=bot",
            cookie=cookie,
            on_open=lambda ws: log.info("websocket connected"),
            on_message=lambda ws, msg: self.on_message(msg),
            on_error=lambda ws, err: log.error("websocket error: %s", err),
            on_close=lambda ws, code, msg: log.info("websocket closed (%s %s)", code, msg),
        )
        self.ws.run_forever(ping_interval=30)

    def send(self, request: str, data: dict, on_reply=None):
        rid = self.next_id
        self.next_id += 1
        if on_reply is not None:
            self.callbacks[rid] = on_reply
        self.ws.send(json.dumps({"id": rid, "request": request, "data": data}))
        log.debug("-> %s %s", request, data)

    def pm(self, who: str, text: str):
        self.send("chatPm", {"recipient": who, "text": text})

    def on_message(self, message: str):
        try:
            frame = json.loads(message)
        except ValueError:
            log.error("non-JSON frame from server")
            return
        with self.lock:
            try:
                if "reply" in frame:
                    cb = self.callbacks.pop(frame["reply"], None)
                    if frame.get("error") is not None:
                        log.error("request %s refused: %s", frame["reply"], frame["error"])
                    elif cb is not None:
                        cb(frame.get("data"))
                elif "event" in frame:
                    handler = getattr(self, "ev_" + frame["event"], None)
                    if handler is not None:
                        handler(frame.get("data"))
            except Exception:
                log.exception("handling %s failed", frame.get("event", frame.get("reply")))

    # ---------- lobby ----------

    def ev_welcome(self, data):
        self.username = data.get("username", self.username)
        self.tables = {t["tableId"]: t for t in data.get("tables", [])}
        for table_id in data.get("playingAtTables", []):
            self.send("tableReattend", {"tableId": table_id})
        log.info("in the lobby as %s; waiting for a private '/join' message", self.username)

    def ev_warning(self, data):
        log.warning("server: %s", data.get("message", data))

    def ev_error(self, data):
        log.error("server: %s", data.get("message", data))

    def ev_table(self, data):
        self.tables[data["tableId"]] = data

    def ev_tableRemoved(self, data):
        self.tables.pop(data["tableId"], None)
        self.replays.discard(data["tableId"])

    def ev_chat(self, data):
        kind = data.get("kind", {})
        author = kind.get("author", {})
        if kind.get("type") != "private" or kind.get("recipient") != self.username or author.get("type") != "user":
            return
        who, text = author["username"], data.get("text", "").strip()
        if not text.startswith("/"):
            return
        if self.allowed is not None and who not in self.allowed:
            self.pm(who, "Sorry, I only play with my owner for now.")
            return
        command = text[1:].split()[0] if len(text) > 1 else ""
        if command == "join":
            self.join_table_of(who)
        else:
            self.pm(who, "Commands: /join (create a 2-player No Variant table first).")

    def join_table_of(self, who: str):
        for table in self.tables.values():
            if table.get("phase", {}).get("type") == "pregame" and who in table.get("playerNames", []):
                for replay in self.replays:  # moving on to a new table: leave the replays we waited in
                    self.send("tableUnattend", {"tableId": replay})
                self.replays.clear()
                self.send("tableJoin", {"tableId": table["tableId"]})
                log.info("joining table %s of %s", table["tableId"], who)
                return
        self.pm(who, "Create a table first, then send /join.")

    def ev_tableJoined(self, data):
        table_id, stage = data["tableId"], data.get("stage")
        if stage == "replay":
            if table_id not in self.replays:
                self.send("tableUnattend", {"tableId": table_id})
        elif stage in ("justStarted", "playing"):  # also a restart of a replay we stayed in
            self.replays.discard(table_id)
            self.send("gameInitLoad", {"tableId": table_id}, lambda init: self.game_init(table_id, init))

    # ---------- game ----------

    def game_init(self, table_id: int, init: dict):
        mode = init.get("mode", {})
        if mode.get("type") != "playing":
            return
        names = init["playerNames"]
        humans = [n for n in names if n != self.username]
        opts = init.get("options", {})
        problems = []
        if len(names) != self.policy.cfg.num_agents:
            problems.append(f"this agent plays {self.policy.cfg.num_agents}-player games, the table has {len(names)}")
        if opts.get("variantRecipe", SUPPORTED_VARIANT) != SUPPORTED_VARIANT:
            problems.append(f"only No Variant is supported (table: {opts.get('variantRecipe')})")
        problems += [f"option {o} is not supported" for o in UNSUPPORTED_OPTIONS if opts.get(o)]
        game = Game(table_id, names, mode["ourPlayerIndex"], self.policy.initial_state())
        self.games[table_id] = game
        if problems:
            game.broken = True
            for h in humans:
                self.pm(h, "I can't play this game: " + "; ".join(problems) + ". Please terminate it.")
            log.error("table %s unsupported: %s", table_id, problems)
        self.send("gameStateLoad", {"tableId": table_id})

    def ev_gameState(self, data):
        game = self.games.get(data["tableId"])
        if game is None:
            return
        self.apply(game, data.get("events", []))
        self.send("gameLoaded", {"tableId": game.table_id})
        self.maybe_act(game)

    def ev_gameEvent(self, data):
        game = self.games.get(data["tableId"])
        if game is None:
            return
        self.apply(game, data.get("events", []))
        if any(e["type"] == "turn" for e in data.get("events", [])):
            self.maybe_act(game)

    def ev_gameFinished(self, data):
        game = self.games.pop(data["tableId"], None)
        self.replays.add(data["tableId"])  # stay in the shared replay, so the owner can restart
        if game is not None:
            log.info("game at table %s finished: %s", data["tableId"], game.summary())

    def apply(self, game: Game, events: list[dict]):
        if game.broken:
            return
        try:
            for ev in events:
                if ev["type"] != "draw" or game.mirror.state is not None:
                    game.mirror.start()  # the deal is over: the policy sees the opening position first
                    self.sync_policy(game)
                game.mirror.apply_event(ev)
                if ev["type"] == "turn":
                    self.sync_policy(game)
                elif ev["type"] == "misplay":
                    log.info("%s misplayed (strike)", game.players[ev["playerIndex"]])
                elif ev["type"] == "gameOver":
                    game.end_condition = ev.get("endCondition")
        except MirrorError as e:
            self.fail(game, e)

    def sync_policy(self, game: Game):
        """Feed the policy the current position once per turn (every turn, like in training)."""
        m = game.mirror
        if m.state is None or m.finished or game.fed_turn == m.turns:
            return
        obs, legal = m.observation()
        game.policy_state, game.probs = self.policy.step(game.policy_state, obs, legal, first=game.fed_turn < 0)
        game.fed_turn = m.turns

    def fail(self, game: Game, err: Exception):
        game.broken = True
        log.error("lost track of table %s: %s", game.table_id, err)
        for h in game.players:
            if h != self.username:
                self.pm(h, f"Sorry, I lost track of the game ({err}). I'll stop playing; please terminate it.")

    def maybe_act(self, game: Game):
        if game.broken:
            return
        try:
            if not game.mirror.our_turn() or game.acted_turn == game.mirror.turns:
                return
            self.sync_policy(game)
            probs = game.probs
            action = self.policy.choose(probs)
            site_action = game.mirror.to_site_action(action)
        except MirrorError as e:
            self.fail(game, e)
            return
        top = sorted(range(len(probs)), key=lambda a: -probs[a])[:3]
        log.info("turn %d: %s   [%s]", game.mirror.turns, describe(game.mirror, action),
                 ", ".join(f"{describe(game.mirror, a)} {probs[a]:.2f}" for a in top if probs[a] > 0.005))
        game.acted_turn = game.mirror.turns
        self.send("playerAction", {"tableId": game.table_id, "action": site_action})


def load_dotenv(path: Path):
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
