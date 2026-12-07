"""Value-trained reweighting of sampled worlds ("learned quadrature") for search (hanabirl/search.py).

Search averages move values over K sampled worlds. Here the proposal stays fixed (the clue-only card-counting proposal,
or a trained belief such as hanabirl/belief.py's likelihood mode) and a network learns how much each sampled world
should count:

    w = softmax(base + s_theta(observation, hand_k, Q(world_k, .)))      Q_hat(a) = sum_k w_k Q(world_k, a)

base is the importance log-weight log p - log q for the clue-only proposal (so a zero score is the usual importance
search towards the public belief), or 0 for a belief proposal (a plain average). The score's last layer starts at zero.

Training target: the move values in the true world, R(a) (real hand and deck; hindsight is only a training signal,
never an input). Loss: squared error between Q_hat and R over the legal moves, centred per state by default (only
differences between moves matter for the decision, and centring removes luck common to all moves). Differentiable
in theta: no REINFORCE, and the expensive world values are computed once per batch of states and reused for several
gradient steps.

The scorer sees only what the searcher may use: its own observation, the sampled hands and their world values.
"""

from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState

from hanabirl.search import Evaluator, actor_and_seat, hand_onehot, sample_hands


class WorldScorer(nn.Module):
    """(obs [D], hands [K, hs, C] one-hot, q [K, A], legal [A]) -> score [K] per world."""

    hidden: int = 256

    @nn.compact
    def __call__(self, obs, hands_oh, q, legal):
        K = hands_oh.shape[0]
        dense = lambda n, name: nn.Dense(n, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0), name=name)
        q = jnp.where(legal, q, 0.0)
        n = jnp.maximum(legal.sum(), 1)
        within = jnp.where(legal, q - q.sum(-1, keepdims=True) / n, 0.0)  # this world's move preferences
        across = jnp.where(legal, q - q.mean(0, keepdims=True), 0.0)  # how it differs from the other worlds
        e = nn.relu(dense(self.hidden, "obs")(obs))
        x = jnp.concatenate([jnp.broadcast_to(e, (K, self.hidden)), hands_oh.reshape(K, -1), within, across], -1)
        h = nn.relu(dense(self.hidden, "w0")(x))
        h = nn.relu(dense(self.hidden, "w1")(jnp.concatenate([h, jnp.broadcast_to(h.mean(0), h.shape)], -1)))
        return nn.Dense(1, kernel_init=constant(0.0), bias_init=constant(0.0), name="out")(h)[:, 0]


def weighted_values(scorer, params, item):
    """Q_hat [A] and the weights [K] for one state's batch item (see collect)."""
    s = scorer.apply(params, item["obs"], item["hands_oh"], item["q"], item["legal"])
    logw = jnp.where(item["valid"], item["base"] + s, -jnp.inf)
    w = jax.nn.softmax(jnp.where(item["valid"].any(), logw, 0.0))
    return (w[:, None] * item["q"]).sum(0), w


def batched_map(fn, xs, K, worlds=1024):
    """vmap of fn over the leading axis, in chunks of about `worlds` sampled worlds (K per state) to bound memory."""
    return jax.lax.map(lambda x: fn(*x), xs, batch_size=max(1, worlds // K))


def make_collector(env, policy, K, proposal=None):
    """collect(key, obs_a [G, D], state [G]) -> batch of what scoring and training need, per state.

    proposal: None (clue-only proposal, importance base log p - log q) or (BeliefNet, params) used as the belief
    (base 0). With `truth`, also the true-world move values R [G, A] (training and evaluation only)."""
    ev = Evaluator(env, policy)
    hs, ncards = env.hand_size, env.num_colors * env.num_ranks

    def one(key, obs_a, state, truth):
        actor, seat = actor_and_seat(env, state)
        if proposal is None:
            logits = jnp.zeros((hs, ncards))
        else:
            logits = proposal[0].apply(proposal[1], obs_a)
        k_s, k_q, k_t = jax.random.split(key, 3)
        hands, log_q, log_p, valid = sample_hands(env, k_s, state, seat, logits, K)
        q = ev.world_values(policy.params, k_q, state, seat, actor, hands)
        legal = jnp.stack([env.get_legal_moves(state)[a] for a in env.agents])[actor] > 0
        item = {"obs": obs_a, "hands_oh": jax.vmap(lambda h: hand_onehot(env, h))(hands), "q": q, "legal": legal,
                "valid": valid, "base": log_p - log_q if proposal is None else jnp.zeros(K)}
        if truth:
            item["r"] = ev.action_values(policy.params, k_t, state, actor)
        return item

    def collect(key, obs_a, state, truth=True):
        keys = jax.random.split(key, obs_a.shape[0])
        return batched_map(lambda k, o, s: one(k, o, s, truth), (keys, obs_a, state), K)

    return collect


def value_loss(qhat, r, legal, centred=True):
    d = jnp.where(legal, qhat - r, 0.0)
    n = jnp.maximum(legal.sum(), 1)
    if centred:
        d = jnp.where(legal, d - d.sum() / n, 0.0)
    return (d ** 2).sum() / n


def make_reweight_trainer(scorer, lr=3e-4, centred=True):
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr))

    def init(key, example_item):
        params = scorer.init(key, example_item["obs"], example_item["hands_oh"], example_item["q"],
                             example_item["legal"])
        return TrainState.create(apply_fn=scorer.apply, params=params, tx=tx)

    def stats(params, batch, a_bp):
        """Loss and decision quality on a batch (no gradient): gain over the blueprint move in the true world for
        the reweighted search and for the base weights alone."""
        def one(item, b):
            qhat, w = weighted_values(scorer, params, item)
            base_w = jax.nn.softmax(jnp.where(item["valid"], item["base"], -jnp.inf))
            qbase = (base_w[:, None] * item["q"]).sum(0)
            legal, r = item["legal"], item["r"]
            pick = lambda v: jnp.where(item["valid"].any() & (v.max() > v[b]), jnp.argmax(v), b)
            choose = lambda v: pick(jnp.where(legal, v, -jnp.inf))
            gain = lambda a: r[a] - r[b]
            ess = 1.0 / (w ** 2).sum()
            return {"loss": value_loss(qhat, r, legal, centred), "loss_base": value_loss(qbase, r, legal, centred),
                    "gain": gain(choose(qhat)), "gain_base": gain(choose(qbase)), "ess": ess}
        return jax.tree.map(jnp.mean, jax.vmap(one)(batch, a_bp))

    @jax.jit
    def train_step(ts, batch):
        def loss(p):
            l = jax.vmap(lambda item: value_loss(weighted_values(scorer, p, item)[0], item["r"], item["legal"],
                                                 centred))(batch)
            return l.mean()

        l, grads = jax.value_and_grad(loss)(ts.params)
        return ts.apply_gradients(grads=grads), l

    return init, train_step, jax.jit(stats)
