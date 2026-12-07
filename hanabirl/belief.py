"""Learned proposals q_phi(own hand | observation) for search (hanabirl/search.py), trained three ways:

- likelihood: maximise log q(true hand). q becomes a belief, including what the blueprint partner's moves imply
  (Learned Belief Search, Hu et al. 2021). Search takes q as the belief (plain average over sampled worlds).
- importance: q is a proposal for the public (clue-only) posterior p. It is fitted to q* proportional to
  p x relevance, where relevance = spread of the move values in that world (worlds that change the decision), by
  self-normalized weighted maximum likelihood on its own samples. Search reweights by p/q, so it stays an estimate
  of the public-belief values, with less noise at a given K.
- decision: q is trained only by how well search does with it. Its K worlds give the search's move; the reward is
  that move's value in the true world (true hand and deck: hindsight used as a training signal, never as an input)
  minus the blueprint move's value there. REINFORCE on log q of the sampled worlds. Search takes q as the belief.

All modes train on states from greedy blueprint self-play, at the acting player's turn, and only ever give q the
acting player's observation.
"""

from __future__ import annotations

from typing import Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState

from hanabirl.search import Evaluator, actor_and_seat, hand_log_prob, sample_hands, true_hand

MODES = ("likelihood", "importance", "decision")


class BeliefNet(nn.Module):
    """observation -> per-slot logits [hs, C*R] (added to card counting; zero output = clue-only proposal)."""

    hand_size: int
    num_cards: int
    hidden_sizes: Sequence[int] = (512, 512)

    @nn.compact
    def __call__(self, obs):
        x = obs
        for i, h in enumerate(self.hidden_sizes):
            x = nn.relu(nn.Dense(h, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0), name=f"h{i}")(x))
        out = nn.Dense(self.hand_size * self.num_cards, kernel_init=constant(0.0), bias_init=constant(0.0),
                       name="out")(x)
        return out.reshape(obs.shape[:-1] + (self.hand_size, self.num_cards))


class SelfPlay:
    """G games played greedily by the blueprint, advanced one turn at a time (finished games restart)."""

    def __init__(self, env, policy, num_games: int):
        self.env, self.policy, self.G = env, policy, num_games
        self.ev = Evaluator(env, policy)

    def reset(self, key):
        obs, state = jax.vmap(self.env.reset)(jax.random.split(key, self.G))
        return obs, state

    def blueprint_actions(self, params, obs, state):
        """Greedy blueprint move of every agent [G, N] and the acting agent's [G]."""
        logits, _ = jax.vmap(lambda o, s: self.ev._forward(params, o, s))(obs, state)
        return jnp.argmax(logits, -1)

    def step(self, params, key, obs, state, actions):
        """Apply actions [G, N]; games that end restart."""
        env = self.env
        k_step, k_reset = jax.random.split(key)
        acts = {a: actions[:, i] for i, a in enumerate(env.agents)}
        obs2, state2, _, done, _ = jax.vmap(env.step_env)(jax.random.split(k_step, self.G), state, acts)
        obs_r, state_r = jax.vmap(env.reset)(jax.random.split(k_reset, self.G))
        d = done["__all__"]
        pick = lambda a, b: jnp.where(d.reshape((-1,) + (1,) * (a.ndim - 1)), b, a)
        return jax.tree.map(pick, obs2, obs_r), jax.tree.map(pick, state2, state_r), state2, d


def actor_obs(env, obs, actor):
    """obs dict of [G, D] -> the acting agent's observation [G, D]."""
    stacked = jnp.stack([obs[a] for a in env.agents], 1)  # [G, N, D]
    return jnp.take_along_axis(stacked, actor[:, None, None], 1)[:, 0]


def make_belief_trainer(env, policy, mode: str, K: int = 8, lr: float = 3e-4, hidden=(512, 512),
                        decay_steps: int = 0):
    """decay_steps > 0: cosine decay of the learning rate to 0 over that many steps."""
    assert mode in MODES, mode
    hs, ncards = env.hand_size, env.num_colors * env.num_ranks
    net = BeliefNet(hs, ncards, tuple(hidden))
    ev = Evaluator(env, policy)
    bp = policy.params
    schedule = optax.cosine_decay_schedule(lr, decay_steps) if decay_steps else lr
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(schedule))

    def init(key, init_params=None):
        params = init_params if init_params is not None else net.init(key, jnp.zeros((1, env.obs_size)))
        return TrainState.create(apply_fn=net.apply, params=params, tx=tx)

    def per_state(params, key, obs_a, state, bp_action):
        """Loss terms for one state at the actor's turn."""
        actor, seat = actor_and_seat(env, state)
        logits_fn = lambda p: net.apply(p, obs_a)
        if mode == "likelihood":
            lq, _, ok = hand_log_prob(env, state, seat, logits_fn(params), true_hand(env, state, seat))
            return -jnp.where(ok, lq, 0.0), {"valid": ok.astype(jnp.float32)}

        k_s, k_q, k_t = jax.random.split(key, 3)
        hands, _, log_p, valid = sample_hands(env, k_s, state, seat, jax.lax.stop_gradient(logits_fn(params)), K)
        q = jax.lax.stop_gradient(ev.world_values(bp, k_q, state, seat, actor, hands))  # [K, A]
        legal = jnp.stack([env.get_legal_moves(state)[a] for a in env.agents])[actor] > 0
        log_q = jax.vmap(lambda h: hand_log_prob(env, state, seat, logits_fn(params), h)[0])(hands)
        if mode == "importance":
            qm = jnp.where(legal[None], q, 0.0)
            n = legal.sum()
            mean = qm.sum(-1, keepdims=True) / n
            spread = jnp.sqrt((jnp.where(legal[None], (q - mean) ** 2, 0.0)).sum(-1) / n) + 1e-3
            logw = jnp.where(valid, log_p - jax.lax.stop_gradient(log_q) + jnp.log(spread), -jnp.inf)
            w = jax.nn.softmax(jnp.where(valid.any(), logw, 0.0))
            return -(jax.lax.stop_gradient(w) * log_q).sum(), {"valid": valid.mean()}
        # decision
        qhat = jnp.where(valid[:, None], q, 0.0).sum(0) / jnp.maximum(valid.sum(), 1)
        choice = jnp.argmax(jnp.where(legal, qhat, -jnp.inf))
        choice = jnp.where(valid.any(), choice, bp_action)
        r_true = ev.action_values(bp, k_t, state, actor)  # hindsight: the real hand and deck
        adv = jax.lax.stop_gradient(r_true[choice] - r_true[bp_action])
        return -adv * jnp.where(valid, log_q, 0.0).sum(), {"valid": valid.mean(), "adv": adv,
                                                            "deviate": (choice != bp_action).astype(jnp.float32)}

    @jax.jit
    def train_step(ts, key, obs, state, bp_actions):
        actor, _ = jax.vmap(lambda s: actor_and_seat(env, s))(state)
        obs_a = actor_obs(env, obs, actor)
        bp_action = jnp.take_along_axis(bp_actions, actor[:, None], 1)[:, 0]
        keys = jax.random.split(key, obs_a.shape[0])

        def loss(p):
            l, aux = jax.vmap(lambda k, o, s, b: per_state(p, k, o, s, b))(keys, obs_a, state, bp_action)
            return l.mean(), jax.tree.map(jnp.mean, aux)

        (l, aux), grads = jax.value_and_grad(loss, has_aux=True)(ts.params)
        return ts.apply_gradients(grads=grads), dict(aux, loss=l)

    return net, init, train_step
