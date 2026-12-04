"""Mirror a hanab.live game inside the JaxMARL Hanabi environment.

The site sends us events (draw, play, misplay, discard, clue, turn). We replay each move with the environment's own
step function on a mirrored JaxMARL state, so the agent sees exactly the observation encoding it was trained on.

What we cannot see (our own cards, the rest of the deck) gets placeholder identities. That is safe because the
JaxMARL observation of a player never contains the identities of their own cards or of the deck, only:
- whether hand slots / deck positions hold a card (placeholders hold one),
- card knowledge from clues: before a clue to us is applied, our placeholders are re-chosen so that they match the
  cards the site says the clue touched, so the knowledge the env computes is the real one,
- played / discarded cards: the site reveals them, and we write the real identity before stepping.

Card bookkeeping uses the site's card `order` ids. JaxMARL hand slots are ordered oldest first: a played or
discarded card is removed and the new card is appended at the end; the policy's slot numbers refer to that order.
Colours map by index: site suit / colour index i <-> JaxMARL colour i. Ranks: site 1..5 <-> JaxMARL 0..4.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np

import jaxmarl


class MirrorError(RuntimeError):
    """The site's events disagree with the mirrored state (or use rules we do not support)."""


@dataclass
class PendingTurn:
    action: Optional[dict] = None
    draw: Optional[dict] = None


class GameMirror:
    def __init__(self, num_players: int, our_index: int):
        self.env = jaxmarl.make("hanabi", num_agents=num_players)
        self.n = num_players
        self.me = our_index
        self.hs = self.env.hand_size
        self.nc = self.env.num_colors
        self.nr = self.env.num_ranks
        self.noop = int(self.env.num_moves) - 1
        self.hands: list[list[Optional[int]]] = [[] for _ in range(num_players)]  # card orders, JaxMARL slot order
        self.initial_draws: list[dict] = []
        self.state = None
        self.obs = None  # dict agent -> obs, after the last replayed move
        self.pending = PendingTurn()
        self.finished = False
        self.turns = 0

    # ---------- helpers ----------

    def _onehot(self, color: int, rank: int) -> jnp.ndarray:
        return jnp.zeros((self.nc, self.nr)).at[color, rank].set(1)

    @staticmethod
    def _identity(ev: dict) -> Optional[tuple[int, int]]:
        ident = ev.get("identity")
        if ident is None or ident.get("suitIndex", -1) < 0 or ident.get("rank", -1) < 1:
            return None
        return int(ident["suitIndex"]), int(ident["rank"]) - 1

    def _agent(self, seat: int) -> str:
        return self.env.agents[seat]

    def current_player(self) -> int:
        return int(np.argmax(np.asarray(self.state.cur_player_idx)))

    # ---------- initial deal ----------

    def start(self) -> None:
        """Build the mirrored state once the initial deal is complete (called automatically by later events)."""
        self._initialize()

    def _initialize(self):
        if self.state is not None:
            return
        if any(len(h) != self.hs for h in self.hands):
            raise MirrorError(f"initial deal incomplete: {[len(h) for h in self.hands]}")
        placeholder = (0, 0)
        deck = [placeholder] * int(self.env.deck_size)
        for ev in self.initial_draws:
            p = ev["playerIndex"]
            slot = self.hands[p].index(ev["order"])
            ident = self._identity(ev)
            if ident is None and p != self.me:
                raise MirrorError(f"no identity for a partner's card: {ev}")
            deck[p * self.hs + slot] = ident or placeholder
        self.obs, self.state = self.env.reset_from_deck_of_pairs(jnp.array(deck))
        self.initial_draws = []

    # ---------- events ----------

    def apply_events(self, events: list[dict]) -> None:
        for ev in events:
            self.apply_event(ev)

    def apply_event(self, ev: dict) -> None:
        t = ev["type"]
        if t == "draw":
            if self.state is None:  # initial deal
                self.hands[ev["playerIndex"]].append(ev["order"])
                self.initial_draws.append(ev)
            else:
                if self.pending.draw is not None:
                    raise MirrorError("two draws in one turn")
                self.pending.draw = ev
        elif t in ("play", "misplay", "discard", "clue"):
            self._initialize()
            if self.pending.action is not None:
                raise MirrorError("two actions in one turn")
            self.pending.action = ev
        elif t == "turn":
            self._initialize()
            if self.pending.action is not None:
                self._replay_turn()
            if ev.get("currentPlayerIndex") is None:
                self.finished = True
            elif ev["currentPlayerIndex"] != self.current_player():
                raise MirrorError(f"site says player {ev['currentPlayerIndex']} is next, mirror says {self.current_player()}")
        elif t == "gameOver":
            self.finished = True
        # playerTimes and anything else: nothing to mirror

    def _replay_turn(self) -> None:
        ev, draw = self.pending.action, self.pending.draw
        self.pending = PendingTurn()
        actor = ev["playerIndex"]
        if actor != self.current_player():
            raise MirrorError(f"player {actor} acted but the mirror expected player {self.current_player()}")
        state = self.state

        if ev["type"] == "clue":
            receiver = ev["receiverIndex"]
            clue = ev["clue"]
            offset = (receiver - actor - 1) % self.n
            touched = set(ev["orders"])
            if clue["type"] == "color":
                kind, value = "color", int(clue["color"])
                action = 2 * self.hs + offset * self.nc + value
            elif clue["type"] == "rank":
                kind, value = "rank", int(clue["rank"]) - 1
                action = 2 * self.hs + (self.n - 1) * self.nc + offset * self.nr + value
            else:
                raise MirrorError(f"unsupported clue {clue}")
            if receiver == self.me:
                state = self._fit_own_hand_to_clue(state, kind, value, touched)
            else:
                self._check_clue(receiver, kind, value, touched)
        else:
            slot = self.hands[actor].index(ev["order"])
            ident = self._identity(ev)
            if ident is None:
                raise MirrorError(f"played/discarded card without identity: {ev}")
            hands = state.player_hands.at[actor, slot].set(self._onehot(*ident))
            state = state.replace(player_hands=hands)
            action = slot if ev["type"] == "discard" else self.hs + slot
            if ev["type"] != "discard":
                c, r = ident
                valid = int(np.asarray(state.fireworks)[c].sum()) == r
                if valid != (ev["type"] == "play"):
                    raise MirrorError(f"site says {ev['type']} but the mirror's fireworks say valid={valid}")
            # the card drawn after this action
            if draw is not None:
                if draw["playerIndex"] != actor:
                    raise MirrorError("draw for a player who did not act")
                d_ident = self._identity(draw)
                if d_ident is None and actor != self.me:
                    raise MirrorError(f"no identity for a partner's draw: {draw}")
                if d_ident is not None:
                    deck = state.deck.at[state.num_cards_dealt].set(self._onehot(*d_ident))
                    state = state.replace(deck=deck)
            elif int(state.num_cards_dealt) < int(self.env.deck_size):
                raise MirrorError("no draw although the mirrored deck is not empty")
            self.hands[actor].pop(slot)
            self.hands[actor].append(draw["order"] if draw is not None else None)

        actions = {a: jnp.array(self.noop) for a in self.env.agents}
        actions[self._agent(actor)] = jnp.array(action)
        self.obs, self.state, _, _, _ = self.env.step_env(jax.random.PRNGKey(0), state, actions)
        self.turns += 1

    def _check_clue(self, receiver: int, kind: str, value: int, touched: set) -> None:
        hand = np.asarray(self.state.player_hands[receiver])
        axis = 1 if kind == "color" else 0  # sum over ranks -> colours, over colours -> ranks
        expected = {o for o, card in zip(self.hands[receiver], hand) if o is not None and card.sum(axis=axis)[value] > 0}
        if expected != touched:
            raise MirrorError(f"clue touched {sorted(touched)} on the site, mirror expects {sorted(expected)}")

    def _fit_own_hand_to_clue(self, state, kind: str, value: int, touched: set):
        """Re-choose our placeholder cards so that the clue touches exactly `touched`, keeping earlier clues true."""
        knowledge = np.asarray(state.card_knowledge[self.me]).reshape(self.hs, self.nc, self.nr)
        hands = state.player_hands
        for slot, order in enumerate(self.hands[self.me]):
            if order is None:
                continue
            allowed = knowledge[slot].copy()
            sel = np.zeros_like(allowed, dtype=bool)
            if kind == "color":
                sel[value, :] = True
            else:
                sel[:, value] = True
            allowed = allowed * (sel if order in touched else ~sel)
            if not allowed.any():
                raise MirrorError(f"clue on our card {order} contradicts earlier clues")
            c, r = np.argwhere(allowed > 0)[0]
            hands = hands.at[self.me, slot].set(self._onehot(int(c), int(r)))
        if touched - {o for o in self.hands[self.me] if o is not None}:
            raise MirrorError("clue touched cards that are not in our hand")
        return state.replace(player_hands=hands)

    # ---------- acting ----------

    def our_turn(self) -> bool:
        self._initialize()
        return not self.finished and self.current_player() == self.me

    def observation(self) -> tuple[np.ndarray, np.ndarray]:
        """(obs, legal mask) for our seat in the current position."""
        self._initialize()
        agent = self._agent(self.me)
        legal = self.env.get_legal_moves(self.state)[agent]
        return np.asarray(self.obs[agent]), np.asarray(legal)

    def to_site_action(self, action: int) -> dict:
        """Convert a JaxMARL action index of our seat to a hanab.live playerAction."""
        a = int(action)
        if a < self.hs:
            return {"type": "discard", "order": self._own_order(a)}
        if a < 2 * self.hs:
            return {"type": "play", "order": self._own_order(a - self.hs)}
        a -= 2 * self.hs
        if a < (self.n - 1) * self.nc:
            offset, color = divmod(a, self.nc)
            return {"type": "clue", "receiverIndex": (self.me + 1 + offset) % self.n,
                    "clue": {"type": "color", "color": color}}
        a -= (self.n - 1) * self.nc
        if a < (self.n - 1) * self.nr:
            offset, rank = divmod(a, self.nr)
            return {"type": "clue", "receiverIndex": (self.me + 1 + offset) % self.n,
                    "clue": {"type": "rank", "rank": rank + 1}}
        raise MirrorError(f"action {action} is not a move")

    def _own_order(self, slot: int) -> int:
        order = self.hands[self.me][slot]
        if order is None:
            raise MirrorError(f"no card in slot {slot}")
        return order
