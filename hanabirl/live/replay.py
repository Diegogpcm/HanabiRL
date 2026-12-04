"""Replay a finished hanab.live game in JaxMARL, with full knowledge of the deck, and show what a policy would do.

Fetches https://hanab.live/export/<game id> (deck order + moves), steps the JaxMARL environment through the same
moves, and for the chosen seat feeds the policy the environment's own observation every turn (like in training).
At that seat's turns it prints the move made in the game next to the policy's choice: a mismatch for a game the bot
played means the live client fed the policy something different from the true observation.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import requests

import jaxmarl
from hanabirl.policy import Policy

COLORS = ["red", "yellow", "green", "blue", "purple"]


def fetch_game(game_id: int) -> dict:
    resp = requests.get(f"https://hanab.live/export/{game_id}", timeout=30)
    resp.raise_for_status()
    return resp.json()


def card_name(c: int, r: int) -> str:
    return f"{COLORS[c]} {r + 1}"


def replay(game: dict, policy: Policy | None = None, seat: int = 0):
    """Yields one dict per turn: turn, player, site action, env action, text, and (for `seat`) policy probs."""
    n = len(game["playerNames"])
    env = jaxmarl.make("hanabi", num_agents=n)
    hs = env.hand_size
    deck = jnp.array([[c["suitIndex"], c["rank"] - 1] for c in game["deck"]])
    obs, state = env.reset_from_deck_of_pairs(deck)
    orders = [[p * hs + s for s in range(hs)] for p in range(n)]
    next_order = n * hs
    step = jax.jit(env.step_env)
    pstate = policy.initial_state() if policy else None
    first = True

    for turn, act in enumerate(a for a in game["actions"] if a["type"] in ("play", "discard", "clue")):
        if bool(state.terminal):
            break
        player = int(np.argmax(np.asarray(state.cur_player_idx)))
        probs = None
        if policy is not None:
            pstate, probs = policy.step(pstate, np.asarray(obs[env.agents[seat]]),
                                        np.asarray(env.get_legal_moves(state)[env.agents[seat]]), first=first)
        first = False

        if act["type"] in ("play", "discard"):
            slot = orders[player].index(act["order"])
            c, r = np.argwhere(np.asarray(state.player_hands[player, slot]))[0]
            action = slot if act["type"] == "discard" else hs + slot
            ok = act["type"] == "discard" or int(np.asarray(state.fireworks)[c].sum()) == r
            text = f"{act['type']} slot {slot} ({card_name(c, r)})" + ("" if ok else " -> MISPLAY")
            orders[player].pop(slot)
            drew = int(state.num_cards_dealt) < int(env.deck_size)
            orders[player].append(next_order if drew else None)
            next_order += drew
        else:
            recv = act["receiverIndex"]
            offset = (recv - player - 1) % n
            clue = act["clue"]
            hand = np.asarray(state.player_hands[recv])
            if clue["type"] == "color":
                action = 2 * hs + offset * env.num_colors + clue["color"]
                touched = [s for s in range(hs) if hand[s].sum(axis=1)[clue["color"]] > 0]
                what = COLORS[clue["color"]]
            else:
                action = 2 * hs + (n - 1) * env.num_colors + offset * env.num_ranks + clue["rank"] - 1
                touched = [s for s in range(hs) if hand[s].sum(axis=0)[clue["rank"] - 1] > 0]
                what = str(clue["rank"])
            text = f"clue {what} to {game['playerNames'][recv]} -> slots {touched}"

        yield {"turn": turn, "player": player, "action": action, "text": text, "probs": probs,
               "hand": [card_name(*np.argwhere(np.asarray(c))[0]) if np.asarray(c).any() else "-"
                        for c in state.player_hands[player]]}
        actions = {a: jnp.array(int(env.num_moves) - 1) for a in env.agents}
        actions[env.agents[player]] = jnp.array(action)
        obs, state, _, _, _ = step(jax.random.PRNGKey(0), state, actions)

    fw = int(np.asarray(state.fireworks).sum())
    lives = int(np.asarray(state.life_tokens).sum())
    yield {"final": True, "score": 0 if lives == 0 else fw, "fireworks": fw, "lives": lives}
