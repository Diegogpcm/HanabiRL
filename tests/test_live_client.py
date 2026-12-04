"""Drive LiveBot with simulated server frames and check the moves it sends."""

import json
from types import SimpleNamespace

import jax
import numpy as np
import pytest

import jaxmarl
from hanabirl.live.client import LiveBot
from hanabirl.live.sim import simulate


class FixedPolicy:
    """Deterministic stand-in for a trained policy: a fixed random linear score over legal moves."""

    def __init__(self, obs_dim, num_moves, seed=0):
        self.w = np.random.default_rng(seed).normal(size=(obs_dim, num_moves))
        self.cfg = SimpleNamespace(num_agents=2)

    def probabilities(self, obs, legal):
        z = np.where(legal > 0, obs @ self.w, -np.inf)
        p = np.exp(z - z.max())
        return p / p.sum()

    def act(self, obs, legal):
        return int(np.argmax(self.probabilities(obs, legal)))


class FakeSocket:
    def __init__(self):
        self.sent = []

    def send(self, text):
        self.sent.append(json.loads(text))


def frame(event, data):
    return json.dumps({"event": event, "data": data})


@pytest.mark.parametrize("viewer", [0, 1])
def test_bot_plays_a_full_game(viewer):
    env = jaxmarl.make("hanabi", num_agents=2)
    policy = FixedPolicy(env.obs_size, int(env.num_moves))
    table = 7
    bot = LiveBot(policy, "localhost", "bot", "pw", secure=False)
    bot.ws = FakeSocket()

    bot.on_message(frame("welcome", {"username": "bot", "tables": [], "playingAtTables": []}))
    bot.on_message(frame("tableJoined", {"tableId": table, "stage": "justStarted"}))
    req = bot.ws.sent[-1]
    assert req["request"] == "gameInitLoad"
    bot.on_message(json.dumps({"reply": req["id"], "data": {
        "playerNames": ["human", "bot"] if viewer == 1 else ["bot", "human"], "mode": {"type": "playing", "ourPlayerIndex": viewer},
        "options": {"variantRecipe": "r-y-g-b-p"}}}))
    assert bot.ws.sent[-1]["request"] == "gameStateLoad"

    def choose(seat, obs, legal):
        return policy.act(obs, legal) if seat == viewer else int(np.random.default_rng(seat).choice(np.flatnonzero(legal)))

    bot_moves = 0
    expected = None
    for i, step in enumerate(simulate(env, viewer, choose, jax.random.PRNGKey(3))):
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
        n_sent = len(bot.ws.sent)
        if i == 0:
            bot.on_message(frame("gameState", {"tableId": table, "events": step["events"]}))
        else:
            bot.on_message(frame("gameEvent", {"tableId": table, "events": step["events"]}))
        actions = [m for m in bot.ws.sent[n_sent:] if m["request"] == "playerAction"]
        assert len(actions) <= 1
        if actions:
            expected = actions[0]["data"]["action"]
            bot_moves += 1
    assert not bot.games[table].broken
    assert bot_moves >= 3
