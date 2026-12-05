"""Drive LiveBot with simulated server frames and check the moves it sends.

The bot's policy runs on the mirrored observations; a reference copy of the same policy runs on the environment's
own observations. Their move probabilities must agree at every bot turn (this also checks that a recurrent policy
is fed every turn, like in training).
"""

import json
from pathlib import Path

import jax
import numpy as np
import pytest
from flax import serialization

import jaxmarl
from hanabirl.ippo import Config, make_train
from hanabirl.live.client import LiveBot
from hanabirl.live.sim import simulate
from hanabirl.policy import Policy


def make_run(dirpath: Path, network: str, num_agents: int = 2) -> Path:
    """A briefly trained tiny policy, saved like train.py does."""
    cfg = Config(num_envs=8, num_steps=8, total_timesteps=8 * 8 * 2, updates_per_chunk=2, num_minibatches=2,
                 update_epochs=1, hidden_sizes=(32, 32), network=network,
                 num_agents=num_agents)
    init, train_chunk = make_train(cfg)
    runner, _ = train_chunk(init(jax.random.PRNGKey(0)))
    dirpath.mkdir(parents=True)
    (dirpath / "config.json").write_text(json.dumps(cfg.to_dict()))
    ts = runner.train_state
    (dirpath / "checkpoint.msgpack").write_bytes(serialization.to_bytes(
        {"params": ts.params, "opt_state": ts.opt_state, "step": ts.step, "update": runner.update, "key": runner.key}))
    return dirpath


@pytest.fixture(scope="module", params=["mlp", "lstm"])
def run_dir(request, tmp_path_factory):
    return make_run(tmp_path_factory.mktemp("runs") / request.param, request.param)


class FakeSocket:
    def __init__(self):
        self.sent = []

    def send(self, text):
        self.sent.append(json.loads(text))


def frame(event, data):
    return json.dumps({"event": event, "data": data})


@pytest.mark.parametrize("viewer,seed", [(0, 3), (1, 4)])
def test_bot_plays_a_full_game(run_dir, viewer, seed):
    env = jaxmarl.make("hanabi", num_agents=2)
    policy = Policy(run_dir)
    reference = Policy(run_dir)
    ref_state = reference.initial_state()
    rng = np.random.default_rng(seed)
    table = 7
    bot = LiveBot(policy, "localhost", "bot", "pw", secure=False)
    bot.ws = FakeSocket()

    bot.on_message(frame("welcome", {"username": "bot", "tables": [], "playingAtTables": []}))
    bot.on_message(frame("tableJoined", {"tableId": table, "stage": "justStarted"}))
    req = bot.ws.sent[-1]
    assert req["request"] == "gameInitLoad"
    names = ["human", "bot"] if viewer == 1 else ["bot", "human"]
    bot.on_message(json.dumps({"reply": req["id"], "data": {
        "playerNames": names, "mode": {"type": "playing", "ourPlayerIndex": viewer},
        "options": {"variantRecipe": "r-y-g-b-p"}}}))
    assert bot.ws.sent[-1]["request"] == "gameStateLoad"

    ref = {}

    def choose(seat, obs, legal):
        if seat == viewer:
            return int(np.argmax(ref["probs"]))
        return int(rng.choice(np.flatnonzero(legal)))

    bot_moves, expected = 0, None
    for i, step in enumerate(simulate(env, viewer, choose, jax.random.PRNGKey(seed))):
        if expected is not None:  # the bot's move from the previous turn must be the one the game then made
            ev = step["events"][0]
            assert step["actor"] == viewer
            if expected["type"] == "clue":
                assert ev["type"] == "clue" and ev["receiverIndex"] == expected["receiverIndex"]
                assert ev["clue"] == expected["clue"]
            else:
                assert ev["order"] == expected["order"]
                assert ev["type"] == expected["type"] or (expected["type"] == "play" and ev["type"] == "misplay")
            expected = None
        # reference policy on the env's own observation, fed every turn
        if not step["events"][-1].get("type") == "turn" or "currentPlayerIndex" in step["events"][-1]:
            ref_state, ref["probs"] = reference.step(ref_state, step["obs"], step["legal"], first=(i == 0))

        n_sent = len(bot.ws.sent)
        name = "gameState" if i == 0 else "gameEvent"
        bot.on_message(frame(name, {"tableId": table, "events": step["events"]}))
        actions = [m for m in bot.ws.sent[n_sent:] if m["request"] == "playerAction"]
        assert len(actions) <= 1
        if actions:
            np.testing.assert_allclose(bot.games[table].probs, ref["probs"], rtol=1e-5, atol=1e-6)
            expected = actions[0]["data"]["action"]
            bot_moves += 1
    assert not bot.games[table].broken
    assert bot_moves >= 3


def test_rejoin_mid_game_rebuilds_state(run_dir):
    """After a reconnect the server sends the whole history in one gameState: the rebuilt bot must be in the same
    position, with the same policy memory, as a bot that saw the game turn by turn."""
    env = jaxmarl.make("hanabi", num_agents=2)
    rng = np.random.default_rng(5)

    def new_bot():
        bot = LiveBot(Policy(run_dir), "localhost", "bot", "pw", secure=False)
        bot.ws = FakeSocket()
        bot.on_message(frame("welcome", {"username": "bot", "tables": [], "playingAtTables": [7]}))
        bot.on_message(frame("tableJoined", {"tableId": 7, "stage": "playing"}))
        req = bot.ws.sent[-1]
        bot.on_message(json.dumps({"reply": req["id"], "data": {
            "playerNames": ["human", "bot"], "mode": {"type": "playing", "ourPlayerIndex": 1},
            "options": {"variantRecipe": "r-y-g-b-p"}}}))
        return bot

    live = new_bot()
    history, checked = [], 0
    def no_play(seat, obs, legal):  # clues and discards only: a long game
        idx = np.flatnonzero(legal)
        return int(rng.choice(idx[(idx < 5) | (idx >= 10)]))

    for i, step in enumerate(simulate(env, 1, no_play, jax.random.PRNGKey(5))):
        history += step["events"]
        live.on_message(frame("gameState" if i == 0 else "gameEvent", {"tableId": 7, "events": step["events"]}))
        if i in (6, 40):
            rejoined = new_bot()
            rejoined.on_message(frame("gameState", {"tableId": 7, "events": list(history)}))
            a, b = live.games[7], rejoined.games[7]
            assert a.mirror.hands == b.mirror.hands and a.mirror.turns == b.mirror.turns
            np.testing.assert_allclose(a.probs, b.probs, rtol=1e-5, atol=1e-6)
            checked += 1
    assert checked == 2


def test_stays_in_replay_for_restart(run_dir):
    """After a game the bot stays in the shared replay (a restart needs every original player there), follows the
    restart into the new game at the same table, and leaves the replay only when invited to another table."""
    bot = LiveBot(Policy(run_dir), "localhost", "bot", "pw", secure=False)
    bot.ws = FakeSocket()
    bot.on_message(frame("welcome", {"username": "bot", "tables": [], "playingAtTables": []}))

    def start(table):
        bot.on_message(frame("tableJoined", {"tableId": table, "stage": "justStarted"}))
        req = bot.ws.sent[-1]
        assert req["request"] == "gameInitLoad" and req["data"]["tableId"] == table
        bot.on_message(json.dumps({"reply": req["id"], "data": {
            "playerNames": ["human", "bot"], "mode": {"type": "playing", "ourPlayerIndex": 1},
            "options": {"variantRecipe": "r-y-g-b-p"}}}))
        assert table in bot.games

    start(7)
    n = len(bot.ws.sent)
    bot.on_message(frame("gameFinished", {"tableId": 7}))
    bot.on_message(frame("tableJoined", {"tableId": 7, "stage": "replay"}))
    assert not [m for m in bot.ws.sent[n:] if m["request"] == "tableUnattend"]
    start(7)  # the owner restarted: same table, new game

    bot.on_message(frame("gameFinished", {"tableId": 7}))
    bot.on_message(frame("table", {"tableId": 9, "phase": {"type": "pregame"}, "playerNames": ["human"]}))
    n = len(bot.ws.sent)
    bot.on_message(frame("chat", {"kind": {"type": "private", "recipient": "bot",
                                           "author": {"type": "user", "username": "human"}}, "text": "/join"}))
    sent = [(m["request"], m["data"].get("tableId")) for m in bot.ws.sent[n:]]
    assert sent == [("tableUnattend", 7), ("tableJoin", 9)]

    n = len(bot.ws.sent)
    bot.on_message(frame("tableJoined", {"tableId": 5, "stage": "replay"}))  # some other replay: leave it
    assert [(m["request"], m["data"]["tableId"]) for m in bot.ws.sent[n:]] == [("tableUnattend", 5)]
