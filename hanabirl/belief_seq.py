"""A belief over the own hand that reads the whole game so far (recurrent), trained by likelihood.

hanabirl/belief.py's beliefs see only the current observation, which shows the clues but not what the partners did
in earlier turns (beyond the last move). With a blueprint partner, those moves carry information about the own hand
(Learned Belief Search, Hu et al. 2021, uses an LSTM over the history for this reason).

SeqBeliefNet: obs -> Dense -> LSTM -> per-slot logits [hs, C*R], stepped on every turn for every agent (like a
recurrent policy), reset when a game starts. The logits are added to card counting as in hanabirl/search.py, so a zero
output is the clue-only proposal; search uses q as the belief (plain average).

Training: greedy blueprint self-play in rollouts of T turns; the loss is -log q(true hand) for every agent at every
turn, back-propagated through the T turns (the carry from the previous rollout is a constant). The reported loss is
measured on each rollout before training on it, next to loss_clue, the same loss for the clue-only proposal.
"""

from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState

from hanabirl.networks import ScannedLSTM
from hanabirl.obl import unseen_counts
from hanabirl.search import hand_log_prob_from, true_hand


class SeqBeliefNet(nn.Module):
    """carry, obs [T, B, D], resets [T, B] -> carry, logits [T, B, hs, C*R]."""

    hand_size: int
    num_cards: int
    hidden: int = 512

    @nn.compact
    def __call__(self, carry, obs, resets):
        x = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0),
                             name="embed")(obs))
        carry, h = ScannedLSTM(self.hidden, name="lstm")(carry, (x, resets))
        h = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0), name="h")(h))
        out = nn.Dense(self.hand_size * self.num_cards, kernel_init=constant(0.0), bias_init=constant(0.0),
                       name="out")(h)
        return carry, out.reshape(obs.shape[:-1] + (self.hand_size, self.num_cards))

    def initial_carry(self, batch):
        return ScannedLSTM.initialize_carry(batch, self.hidden)


def agent_seats(state):
    """Seat of every agent [N] (state.seat_order maps seat -> agent)."""
    return jnp.argsort(state.seat_order)


def labels(env, state):
    """What the likelihood loss needs, for every agent [N, ...]: unseen counts, clue knowledge, true hand."""
    hs, ncards = env.hand_size, env.num_colors * env.num_ranks
    seats = agent_seats(state)
    count = jax.vmap(lambda s: unseen_counts(env, state, s))(seats)
    know = state.card_knowledge[seats].reshape(env.num_agents, hs, ncards)
    hand = jax.vmap(lambda s: true_hand(env, state, s))(seats)
    return count, know, hand


def make_seq_trainer(env, policy, sp, num_steps: int, hidden: int = 512, lr: float = 3e-4, decay_steps: int = 0):
    """Returns (net, init, iterate). sp: hanabirl.belief.SelfPlay with G games.

    iterate(ts, runner) -> ts, runner, metrics, where runner = (key, obs, state, resets [G, N], carry over G*N)."""
    hs, ncards, N, G = env.hand_size, env.num_colors * env.num_ranks, env.num_agents, sp.G
    net = SeqBeliefNet(hs, ncards, hidden)
    schedule = optax.cosine_decay_schedule(lr, decay_steps) if decay_steps else lr
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(schedule))
    bp = policy.params

    def init(key):
        params = net.init(key, net.initial_carry(1), jnp.zeros((1, 1, env.obs_size)), jnp.ones((1, 1), bool))
        ts = TrainState.create(apply_fn=net.apply, params=params, tx=tx)
        k_reset, k = jax.random.split(key)
        obs, state = sp.reset(k_reset)
        runner = (k, obs, state, jnp.ones((G, N), bool), net.initial_carry(G * N))
        return ts, runner

    def rollout(runner):
        def step(carry, _):
            key, obs, state, resets = carry
            key, k = jax.random.split(key)
            o = jnp.stack([obs[a] for a in env.agents], 1)  # [G, N, D]
            lab = jax.vmap(lambda s: labels(env, s))(state)
            acts = sp.blueprint_actions(bp, obs, state)
            obs2, state2, _, done = sp.step(bp, k, obs, state, acts)
            return (key, obs2, state2, jnp.broadcast_to(done[:, None], (G, N))), (o, resets, lab)

        key, obs, state, resets, carry = runner
        (key, obs, state, resets), (o, r, lab) = jax.lax.scan(step, (key, obs, state, resets), None, num_steps)
        return (key, obs, state, resets, carry), (o, r, lab)

    def loss_fn(params, carry, o, r, lab):
        T = o.shape[0]
        carry, logits = net.apply(params, carry, o.reshape(T, G * N, -1), r.reshape(T, G * N))
        count, know, hand = (x.reshape((T * G * N,) + x.shape[3:]) for x in lab)
        lq, _, ok = jax.vmap(hand_log_prob_from)(count, know, logits.reshape(T * G * N, hs, ncards), hand)
        n = jnp.maximum(ok.sum(), 1)
        nll = -jnp.where(ok, lq, 0.0).sum() / n
        lq0, _, _ = jax.vmap(hand_log_prob_from)(count, know, jnp.zeros((T * G * N, hs, ncards)), hand)
        return nll, (carry, ok.mean(), -jnp.where(ok, lq0, 0.0).sum() / n)

    @jax.jit
    def iterate(ts, runner):
        runner, (o, r, lab) = rollout(runner)
        carry0 = runner[4]
        (nll, (carry, valid, nll_clue)), grads = jax.value_and_grad(loss_fn, has_aux=True)(ts.params, carry0, o, r, lab)
        ts = ts.apply_gradients(grads=grads)
        runner = runner[:4] + (jax.lax.stop_gradient(carry),)
        return ts, runner, {"loss": nll, "loss_clue": nll_clue, "valid": valid}

    return net, init, iterate
