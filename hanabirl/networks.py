"""Policy/value networks for Hanabi."""

from typing import Sequence

import flax.linen as nn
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
