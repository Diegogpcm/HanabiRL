"""Depth-limited search at the acting player's turn, with the exact simulator and sampled hidden cards.

The searcher cannot see its own hand. It samples K hands from a proposal q (a learned "belief" network's logits, or
none), each completed with a random shuffle of the remaining unseen cards into the deck, and evaluates every move in
every sampled world with the exact rules:

    Q(world, a) = r_t + g r_t+1 + g^2 V(searcher's next turn)

where the partner answers with the blueprint policy (greedy) and V is the blueprint's value. Q(a) is a weighted average
over the worlds: plain average if q is taken as the belief, or self-normalized importance weights p/q towards the public
(clue-only) posterior p.

Hands are drawn slot by slot: slot s gets card c with probability proportional to exp(logits[s, c]) x (copies of c
still unaccounted for), restricted to cards the clues allow. With zero logits this proposes from card counting, and the
probability of a hand under the public posterior is proportional to the product of those remaining counts, so the
importance weight is exact (`log_p`). A draw that runs out of allowed cards is marked invalid and gets weight 0.

Only feed-forward blueprints (network "mlp"); the searcher's hand slot order is the environment's (0 = oldest).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from hanabirl.obl import set_hand, unseen_counts


def actor_and_seat(env, state):
    """(agent index, seat) of the player to move. Agents map to seats through state.seat_order."""
    seat = jnp.argmax(state.cur_player_idx)
    return state.seat_order[seat], seat


def hand_log_prob(env, state, seat, logits, hand):
    """log q(hand) under the slot-by-slot proposal with these logits [hs, C*R]; also the log public weight.
    hand: [hs] card ids, -1 for an empty slot. Returns (log_q, log_p, valid)."""
    hs, ncards = env.hand_size, env.num_colors * env.num_ranks
    know = state.card_knowledge[seat].reshape(hs, ncards)
    return hand_log_prob_from(unseen_counts(env, state, seat), know, logits, hand)


def hand_log_prob_from(count, know, logits, hand):
    """hand_log_prob from what it needs: unseen card counts [C*R] and the seat's clue knowledge [hs, C*R]."""
    hs, ncards = know.shape

    def slot(carry, s):
        remaining, log_q, log_p, valid = carry
        c = hand[s]
        allowed = (know[s] > 0) & (remaining > 0)
        lg = jnp.where(allowed, logits[s] + jnp.log(jnp.maximum(remaining, 1)), -jnp.inf)
        lsm = jax.nn.log_softmax(jnp.where(allowed.any(), lg, 0.0))
        empty = c < 0
        ci = jnp.maximum(c, 0)
        ok = empty | allowed[ci]
        log_q = log_q + jnp.where(empty, 0.0, lsm[ci])
        log_p = log_p + jnp.where(empty, 0.0, jnp.log(jnp.maximum(remaining[ci], 1)))
        remaining = remaining - jnp.where(empty, 0, jax.nn.one_hot(ci, ncards))
        return (remaining, log_q, log_p, valid & ok), None

    (_, log_q, log_p, valid), _ = jax.lax.scan(slot, (count, 0.0, 0.0, jnp.array(True)), jnp.arange(hs))
    return log_q, log_p, valid


def sample_hands(env, key, state, seat, logits, K):
    """K hands [K, hs] (card ids, -1 for empty slots) from the slot-by-slot proposal, with log_q, log_p, valid [K]."""
    hs, ncards = env.hand_size, env.num_colors * env.num_ranks
    count = unseen_counts(env, state, seat)
    know = state.card_knowledge[seat].reshape(hs, ncards)
    occupied = state.player_hands[seat].reshape(hs, ncards).any(-1)

    def one(k):
        def slot(remaining, s):
            allowed = (know[s] > 0) & (remaining > 0)
            lg = jnp.where(allowed, logits[s] + jnp.log(jnp.maximum(remaining, 1)), -jnp.inf)
            c = jax.random.categorical(jax.random.fold_in(k, s), jnp.where(allowed.any(), lg, 0.0))
            c = jnp.where(occupied[s], c, -1)
            remaining = remaining - jnp.where(c < 0, 0, jax.nn.one_hot(jnp.maximum(c, 0), ncards))
            return remaining, c

        _, hand = jax.lax.scan(slot, count, jnp.arange(hs))
        return hand

    hands = jax.vmap(one)(jax.random.split(key, K))
    log_q, log_p, valid = jax.vmap(lambda h: hand_log_prob(env, state, seat, logits, h))(hands)
    return hands, log_q, log_p, valid


def hand_onehot(env, hand):
    ncards = env.num_colors * env.num_ranks
    return jax.nn.one_hot(jnp.maximum(hand, 0), ncards) * (hand >= 0)[:, None]


def true_hand(env, state, seat):
    """The real hand of `seat` as card ids [hs] (-1 for empty slots)."""
    h = state.player_hands[seat].reshape(env.hand_size, -1)
    return jnp.where(h.any(-1), jnp.argmax(h, -1), -1)


class Evaluator:
    """Q(world, a) for all moves, with a feed-forward blueprint (hanabirl.policy.Policy) answering and valuing."""

    def __init__(self, env, policy, gamma: float = 0.99):
        assert not policy.model.recurrent, "search needs a feed-forward blueprint"
        self.env, self.model, self.gamma = env, policy.model, gamma
        self.agents = env.agents
        self.noop = int(env.num_moves) - 1

    def _forward(self, params, obs, st):
        n = len(self.agents)
        o = jnp.stack([obs[a] for a in self.agents])  # [N, D]
        legal = jnp.stack([self.env.get_legal_moves(st)[a] for a in self.agents]).astype(jnp.float32)
        _, logits, value = self.model.apply(params, self.model.initial_carry(n), o[None], jnp.zeros((1, n)), legal[None])
        return logits[0], value[0]

    def action_values(self, params, key, world, actor):
        """Q [A] of every move of agent `actor` in `world` (values of illegal moves are meaningless)."""
        env, agents = self.env, self.agents

        def one(a):
            actions = {ag: jnp.where(i == actor, a, self.noop) for i, ag in enumerate(agents)}
            obs, st, r, d, _ = env.step_env(key, world, actions)
            ret, alive, disc = r["__all__"], 1.0 - d["__all__"], self.gamma
            for _ in range(len(agents) - 1):  # the partners answer greedily with the blueprint
                logits, _ = self._forward(params, obs, st)
                acts = jnp.argmax(logits, -1)
                obs, st, r, d, _ = env.step_env(key, st, {ag: acts[i] for i, ag in enumerate(agents)})
                ret = ret + alive * disc * r["__all__"]
                alive = alive * (1.0 - d["__all__"])
                disc = disc * self.gamma
            _, value = self._forward(params, obs, st)
            return ret + alive * disc * value[actor]

        return jax.vmap(one)(jnp.arange(int(env.num_moves)))

    def world_values(self, params, key, state, seat, actor, hands):
        """Q [K, A] in the K worlds where `seat` holds hands [K, hs]."""
        keys = jax.random.split(key, hands.shape[0])

        def one(k, h):
            k_deck, k_step = jax.random.split(k)
            world = set_hand(self.env, k_deck, state, seat, hand_onehot(self.env, h))
            return self.action_values(params, k_step, world, actor)

        return jax.vmap(one)(keys, hands)


def combine(q_worlds, log_q, log_p, valid, importance: bool):
    """Q(a) [A] from per-world values [K, A]: importance weights p/q (self-normalized) or a plain average."""
    logw = jnp.where(valid, log_p - log_q if importance else 0.0, -jnp.inf)
    w = jax.nn.softmax(jnp.where(valid.any(), logw, 0.0))
    return (w[:, None] * q_worlds).sum(0), valid.any()
