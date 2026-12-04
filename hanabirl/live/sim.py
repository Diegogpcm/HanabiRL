"""Generate hanab.live-style event streams from JaxMARL games (for testing the mirror offline).

The event shapes follow the site's protocol (server/protocol/src/game.rs in hanabi-live): draw / play / misplay /
discard carry {playerIndex, order, identity?}, clue carries {playerIndex, receiverIndex, clue, orders}, and each move
ends with a turn event {turn, currentPlayerIndex?}. Card orders are numbered in dealing order.
"""

from __future__ import annotations

from typing import Callable, Iterator

import jax
import jax.numpy as jnp
import numpy as np


def card_of(onehot) -> tuple[int, int] | None:
    onehot = np.asarray(onehot)
    if not onehot.any():
        return None
    c, r = np.argwhere(onehot > 0)[0]
    return int(c), int(r)


def simulate(env, viewer: int, choose: Callable[[int, np.ndarray, np.ndarray], int], key) -> Iterator[dict]:
    """Play one game with `choose(seat, obs, legal) -> action`.

    Yields dicts with: "events" (the site events the viewer receives for this step), "obs"/"legal" (the env's truth
    for the viewer after the step), "actor", "action" and "orders" (card orders of each hand before the step).
    The first item has the initial deal and no action.
    """
    n, hs = env.num_agents, env.hand_size
    obs, state = env.reset(key)
    orders = [[p * hs + s for s in range(hs)] for p in range(n)]
    next_order = n * hs

    def ident(card, owner):
        c = card_of(card)
        return None if (owner == viewer or c is None) else {"suitIndex": c[0], "rank": c[1] + 1}

    def with_identity(ev, card, owner):
        i = ident(card, owner)
        if i is not None:
            ev["identity"] = i
        return ev

    deal = [with_identity({"type": "draw", "playerIndex": p, "order": orders[p][s]}, state.player_hands[p, s], p)
            for p in range(n) for s in range(hs)]
    legal = env.get_legal_moves(state)
    yield {"events": deal, "obs": np.asarray(obs[env.agents[viewer]]), "legal": np.asarray(legal[env.agents[viewer]]),
           "actor": None, "action": None, "orders": [list(o) for o in orders]}

    turn = 0
    while not bool(state.terminal):
        actor = int(np.argmax(np.asarray(state.cur_player_idx)))
        legal = env.get_legal_moves(state)
        a_obs = np.asarray(obs[env.agents[actor]])
        action = int(choose(actor, a_obs, np.asarray(legal[env.agents[actor]])))
        orders_before = [list(o) for o in orders]
        events = []
        if action < 2 * hs:  # discard or play
            slot = action % hs
            card = state.player_hands[actor, slot]
            c, r = card_of(card)
            if action < hs:
                kind = "discard"
            else:
                kind = "play" if int(np.asarray(state.fireworks)[c].sum()) == r else "misplay"
            # the site reveals played / discarded cards to everyone
            events.append({"type": kind, "playerIndex": actor, "order": orders[actor][slot],
                           "identity": {"suitIndex": c, "rank": r + 1}})
            drew = int(state.num_cards_dealt) < int(env.deck_size)
            orders[actor].pop(slot)
            if drew:
                new_card = state.deck[int(state.num_cards_dealt)]
                events.append(with_identity({"type": "draw", "playerIndex": actor, "order": next_order}, new_card, actor))
                orders[actor].append(next_order)
                next_order += 1
            else:
                orders[actor].append(None)
        else:  # clue
            target, idx = env._get_target_player_and_hint_index(actor, action)
            target, idx = int(target), int(idx)
            is_color = bool(env._is_hint_color(action))
            hand = np.asarray(state.player_hands[target])
            touched = [o for o, card in zip(orders[target], hand)
                       if o is not None and (card.sum(axis=1)[idx] if is_color else card.sum(axis=0)[idx]) > 0]
            clue = {"type": "color", "color": idx} if is_color else {"type": "rank", "rank": idx + 1}
            events.append({"type": "clue", "playerIndex": actor, "receiverIndex": target, "clue": clue,
                           "orders": touched})

        actions = {a: jnp.array(int(env.num_moves) - 1) for a in env.agents}
        actions[env.agents[actor]] = jnp.array(action)
        obs, state, _, _, _ = env.step_env(jax.random.PRNGKey(0), state, actions)
        turn += 1
        turn_ev = {"type": "turn", "turn": turn}
        if not bool(state.terminal):
            turn_ev["currentPlayerIndex"] = int(np.argmax(np.asarray(state.cur_player_idx)))
        events.append(turn_ev)
        legal = env.get_legal_moves(state)
        yield {"events": events, "obs": np.asarray(obs[env.agents[viewer]]),
               "legal": np.asarray(legal[env.agents[viewer]]), "actor": actor, "action": action,
               "orders": orders_before}
