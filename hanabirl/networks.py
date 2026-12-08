"""Policy/value networks for Hanabi."""

from functools import partial
from typing import Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax.linen.initializers import constant, orthogonal


class ActorCritic(nn.Module):
    """Feed-forward actor-critic with separate torsos and illegal-action masking.

    Returns masked logits (illegal actions pushed to a very negative value) and a scalar value.
    """

    num_actions: int
    hidden_sizes: Sequence[int] = (512, 512)

    @nn.compact
    def __call__(self, obs: jnp.ndarray, legal: jnp.ndarray):
        def torso(x, name):
            for i, h in enumerate(self.hidden_sizes):
                x = nn.Dense(h, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0), name=f"{name}_{i}")(x)
                x = nn.relu(x)
            return x

        logits = nn.Dense(self.num_actions, kernel_init=orthogonal(0.01), bias_init=constant(0.0), name="pi_out")(
            torso(obs, "pi")
        )
        logits = jnp.where(legal.astype(bool), logits, -1e10)
        value = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0), name="v_out")(torso(obs, "v"))
        return logits, jnp.squeeze(value, -1)


class ScannedLSTM(nn.Module):
    """LSTM scanned over time. Inputs: (x [T, B, D], resets [T, B]); the carry is zeroed where resets is True
    (the first step of a new episode)."""

    features: int

    @partial(nn.scan, variable_broadcast="params", in_axes=0, out_axes=0, split_rngs={"params": False})
    @nn.compact
    def __call__(self, carry, inputs):
        x, resets = inputs
        zero = self.initialize_carry(x.shape[0], self.features)
        carry = jax.tree.map(lambda z, c: jnp.where(resets[:, None], z, c), zero, carry)
        carry, y = nn.OptimizedLSTMCell(self.features, name="cell")(carry, x)
        return carry, y

    @staticmethod
    def initialize_carry(batch: int, features: int):
        return (jnp.zeros((batch, features)), jnp.zeros((batch, features)))


class ActorCriticLSTM(nn.Module):
    """obs -> Dense -> LSTM (shared) -> separate actor / critic heads, with illegal-action masking.

    Call with carry, obs [T, B, D], resets [T, B], legal [T, B, A]; returns carry, logits [T, B, A], value [T, B].
    """

    num_actions: int
    embed_size: int = 512
    lstm_size: int = 512
    lstm_layers: int = 1  # stacked LSTMs; the carry is one (c, h) per layer when there are several

    @nn.compact
    def __call__(self, carry, obs, resets, legal):
        x = nn.relu(nn.Dense(self.embed_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0), name="embed")(obs))
        if self.lstm_layers == 1:
            carry, h = ScannedLSTM(self.lstm_size, name="lstm")(carry, (x, resets))
        else:
            new, h = [], x
            for i, c in enumerate(carry):
                c, h = ScannedLSTM(self.lstm_size, name="lstm" if i == 0 else f"lstm_{i}")(c, (h, resets))
                new.append(c)
            carry = tuple(new)

        pi = nn.relu(nn.Dense(self.lstm_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0), name="pi_0")(h))
        logits = nn.Dense(self.num_actions, kernel_init=orthogonal(0.01), bias_init=constant(0.0), name="pi_out")(pi)
        logits = jnp.where(legal.astype(bool), logits, -1e10)

        v = nn.relu(nn.Dense(self.lstm_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0), name="v_0")(h))
        value = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0), name="v_out")(v)
        return carry, logits, jnp.squeeze(value, -1)


class WindowedTransformer(nn.Module):
    """Causal transformer over a sequence of steps, each attending to itself and the previous `window` steps of the
    same episode (Transformer-XL style), computed for all T steps in parallel.

    The carry is, for each layer, that layer's input (residual stream) at the last `window` steps before the
    sequence, newest last, and which of them are valid (same episode); it lets a sequence continue the previous one,
    so stepping one step at a time (T = 1) gives exactly the same outputs as a whole sequence. `resets[t]` marks the
    first step of a new episode: nothing before it is visible from t on. Keys and values get a learned embedding of
    the age (t - s, 0 = now). Pre-LayerNorm blocks.
    """

    d_model: int
    num_layers: int
    num_heads: int
    window: int

    @nn.compact
    def __call__(self, carry, x, resets):
        cache, valid = carry  # [B, L, W, D], [B, W]
        T, B, D = x.shape
        W, H = self.window, self.num_heads
        hd = D // H
        x = jnp.swapaxes(x, 0, 1)  # [B, T, D]
        ep = jnp.cumsum(jnp.swapaxes(resets, 0, 1).astype(jnp.int32), axis=1)  # [B, T] episode index in sequence
        ep_all = jnp.concatenate([jnp.zeros((B, W), jnp.int32), ep], axis=1)  # [B, W + T]; memory is episode 0
        valid_all = jnp.concatenate([valid, jnp.ones((B, T), bool)], axis=1)
        pos = jnp.arange(W + T) - W  # position of each token: memory -W..-1, sequence 0..T-1
        age = jnp.arange(T)[:, None] - pos[None, :]  # [T, W + T]
        band = (age >= 0) & (age <= W)
        visible = band[None] & (ep[:, :, None] == ep_all[:, None, :]) & valid_all[:, None, :]  # [B, T, W + T]
        age_c = jnp.clip(age, 0, W)
        by_age = jax.nn.one_hot(age_c, W + 1) * band[..., None]  # [T, W + T, W + 1]
        age_emb = self.param("age_emb", nn.initializers.normal(0.02), (W + 1, D))

        h = x
        new_cache = []
        for l in range(self.num_layers):
            seq = jnp.concatenate([cache[:, l], h], axis=1)  # [B, W + T, D]
            new_cache.append(seq[:, -W:])
            hn = nn.LayerNorm(name=f"ln_att_{l}")(h)
            sn = nn.LayerNorm(name=f"ln_mem_{l}")(seq)
            dq, dk, dv = (nn.Dense(D, name=f"{n}_{l}") for n in "qkv")
            q = dq(hn).reshape(B, T, H, hd)
            k = dk(sn).reshape(B, W + T, H, hd)
            v = dv(sn).reshape(B, W + T, H, hd)
            zero = jnp.zeros((1, D))
            k_age = (dk(age_emb) - dk(zero)).reshape(W + 1, H, hd)  # linear part only: k(s, t) = k[s] + k_age[t - s]
            v_age = (dv(age_emb) - dv(zero)).reshape(W + 1, H, hd)
            scores = jnp.einsum("bthd,bshd->bhts", q, k)
            s_age = jnp.einsum("bthd,ahd->bhta", q, k_age)  # [B, H, T, W + 1]
            scores = scores + jnp.take_along_axis(s_age, jnp.broadcast_to(age_c, (B, H, T, W + T)), axis=-1)
            att = jax.nn.softmax(jnp.where(visible[:, None], scores / np.sqrt(hd), -1e9), axis=-1)
            o = jnp.einsum("bhts,bshd->bthd", att, v)
            o = o + jnp.einsum("bhta,ahd->bthd", jnp.einsum("bhts,tsa->bhta", att, by_age), v_age)
            h = h + nn.Dense(D, name=f"o_{l}")(o.reshape(B, T, D))
            m = nn.LayerNorm(name=f"ln_mlp_{l}")(h)
            m = nn.Dense(4 * D, name=f"mlp_in_{l}")(m)
            h = h + nn.Dense(D, name=f"mlp_out_{l}")(nn.gelu(m))

        keep = (ep_all[:, -W:] == ep[:, -1:]) & valid_all[:, -W:]  # memory for the next sequence
        new_cache = jnp.stack(new_cache, axis=1) * keep[:, None, :, None]
        out = nn.LayerNorm(name="ln_out")(h)
        return (new_cache, keep), jnp.swapaxes(out, 0, 1)

    @staticmethod
    def initialize_carry(batch: int, d_model: int, num_layers: int, window: int):
        return (jnp.zeros((batch, num_layers, window, d_model)), jnp.zeros((batch, window), bool))


class ActorCriticTransformer(nn.Module):
    """obs -> Dense -> causal windowed transformer over the game's steps -> separate actor / critic heads.

    Same interface as ActorCriticLSTM: carry, obs [T, B, D], resets [T, B], legal [T, B, A] -> carry, logits, value.
    """

    num_actions: int
    d_model: int = 256
    num_layers: int = 2
    num_heads: int = 4
    window: int = 32

    @nn.compact
    def __call__(self, carry, obs, resets, legal):
        x = nn.Dense(self.d_model, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0), name="embed")(obs)
        carry, h = WindowedTransformer(self.d_model, self.num_layers, self.num_heads, self.window, name="tf")(
            carry, x, resets)

        pi = nn.relu(nn.Dense(self.d_model, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0), name="pi_0")(h))
        logits = nn.Dense(self.num_actions, kernel_init=orthogonal(0.01), bias_init=constant(0.0), name="pi_out")(pi)
        logits = jnp.where(legal.astype(bool), logits, -1e10)

        v = nn.relu(nn.Dense(self.d_model, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0), name="v_0")(h))
        value = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0), name="v_out")(v)
        return carry, logits, jnp.squeeze(value, -1)
