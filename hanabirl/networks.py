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

    @nn.compact
    def __call__(self, carry, obs, resets, legal):
        x = nn.relu(nn.Dense(self.embed_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0), name="embed")(obs))
        carry, h = ScannedLSTM(self.lstm_size, name="lstm")(carry, (x, resets))

        pi = nn.relu(nn.Dense(self.lstm_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0), name="pi_0")(h))
        logits = nn.Dense(self.num_actions, kernel_init=orthogonal(0.01), bias_init=constant(0.0), name="pi_out")(pi)
        logits = jnp.where(legal.astype(bool), logits, -1e10)

        v = nn.relu(nn.Dense(self.lstm_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0), name="v_0")(h))
        value = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0), name="v_out")(v)
        return carry, logits, jnp.squeeze(value, -1)


class TransformerCell(nn.Module):
    """One time step of a causal transformer with a sliding window of memory (Transformer-XL style).

    The carry holds, for each layer, the layer's input (residual stream) at the last `window` steps, newest last,
    and which of those steps are valid. The current step attends to the valid past steps and itself; keys get a
    learned embedding of their age (0 = now). Pre-LayerNorm blocks.
    """

    d_model: int
    num_layers: int
    num_heads: int
    window: int

    @nn.compact
    def __call__(self, carry, x):
        cache, valid = carry  # [B, L, W, D], [B, W]
        B = x.shape[0]
        hd = self.d_model // self.num_heads
        age = self.param("age_emb", nn.initializers.normal(0.02), (self.window + 1, self.d_model))
        mask = jnp.concatenate([valid, jnp.ones((B, 1), bool)], axis=1)  # [B, W + 1], oldest first, now last
        h = x
        new_cache = []
        for l in range(self.num_layers):
            new_cache.append(h)
            seq = jnp.concatenate([cache[:, l], h[:, None]], axis=1)  # [B, W + 1, D]
            hn = nn.LayerNorm(name=f"ln_att_{l}")(h)
            sn = nn.LayerNorm(name=f"ln_mem_{l}")(seq) + age[::-1][None]  # age of position j is W - j
            q = nn.Dense(self.d_model, name=f"q_{l}")(hn).reshape(B, self.num_heads, hd)
            k = nn.Dense(self.d_model, name=f"k_{l}")(sn).reshape(B, -1, self.num_heads, hd)
            v = nn.Dense(self.d_model, name=f"v_{l}")(sn).reshape(B, -1, self.num_heads, hd)
            att = jnp.einsum("bhd,bthd->bht", q, k) / np.sqrt(hd)
            att = jax.nn.softmax(jnp.where(mask[:, None, :], att, -1e9), axis=-1)
            o = jnp.einsum("bht,bthd->bhd", att, v).reshape(B, self.d_model)
            h = h + nn.Dense(self.d_model, name=f"o_{l}")(o)
            m = nn.LayerNorm(name=f"ln_mlp_{l}")(h)
            m = nn.Dense(4 * self.d_model, name=f"mlp_in_{l}")(m)
            h = h + nn.Dense(self.d_model, name=f"mlp_out_{l}")(nn.gelu(m))
        new_cache = jnp.stack(new_cache, axis=1)  # [B, L, D]
        cache = jnp.concatenate([cache[:, :, 1:], new_cache[:, :, None]], axis=2)
        valid = jnp.concatenate([valid[:, 1:], jnp.ones((B, 1), bool)], axis=1)
        return (cache, valid), nn.LayerNorm(name="ln_out")(h)


class ScannedTransformer(nn.Module):
    """TransformerCell scanned over time; the memory is cleared where resets is True."""

    d_model: int
    num_layers: int
    num_heads: int
    window: int

    @partial(nn.scan, variable_broadcast="params", in_axes=0, out_axes=0, split_rngs={"params": False})
    @nn.compact
    def __call__(self, carry, inputs):
        x, resets = inputs
        cache, valid = carry
        cache = jnp.where(resets[:, None, None, None], 0.0, cache)
        valid = jnp.where(resets[:, None], False, valid)
        # rematerialised: the backward pass recomputes each step's attention instead of storing it (memory)
        return nn.remat(TransformerCell)(self.d_model, self.num_layers, self.num_heads, self.window, name="cell")(
            (cache, valid), x)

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
        carry, h = ScannedTransformer(self.d_model, self.num_layers, self.num_heads, self.window, name="tf")(
            carry, (x, resets))

        pi = nn.relu(nn.Dense(self.d_model, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0), name="pi_0")(h))
        logits = nn.Dense(self.num_actions, kernel_init=orthogonal(0.01), bias_init=constant(0.0), name="pi_out")(pi)
        logits = jnp.where(legal.astype(bool), logits, -1e10)

        v = nn.relu(nn.Dense(self.d_model, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0), name="v_0")(h))
        value = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0), name="v_out")(v)
        return carry, logits, jnp.squeeze(value, -1)
