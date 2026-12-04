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
