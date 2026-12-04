"""Colour permutations of JaxMARL Hanabi observations and actions (for Other-Play, Hu et al. 2020).

An agent that sees the game "through" a colour permutation sigma sees colour sigma(c) wherever the real game has
colour c, and its colour clue on (its) colour d is the real clue on colour sigma^-1(d). Both maps are gathers:

    obs_view   = obs[obs_index(sigma_inv)]
    legal_view = legal[action_index(sigma_inv)]
    real_action = action_index(sigma_inv)[action_view]

The index tables are built from JaxMARL's observation layout (hanabi.py, get_obs); tests/test_symmetry.py checks
them against a game played on a colour-permuted deck.
"""

import jax.numpy as jnp
import numpy as np


def _block(shape, colour_axis=None):
    """Per-element (colour, stride) for a block of the observation; colourless elements get stride 0."""
    n = int(np.prod(shape))
    if colour_axis is None:
        return np.zeros(n, int), np.zeros(n, int)
    colour = np.indices(shape)[colour_axis].ravel()
    stride = int(np.prod(shape[colour_axis + 1:]))
    return colour, np.full(n, stride)


def _tables(env):
    n, hs, C, R = env.num_agents, env.hand_size, env.num_colors, env.num_ranks
    blocks = [
        _block((n - 1, hs, C, R), 2),  # other players' hands
        _block((n,)),  # missing cards
        _block((env.deck_size - n * hs,)),  # deck thermometer
        _block((C, R), 0),  # fireworks
        _block((env.max_info_tokens + env.max_life_tokens,)),  # info and life tokens
        _block((C, int(np.sum(env.num_cards_of_rank))), 0),  # discards
        _block((n + 4 + n,)),  # acting player, move type, target player
        _block((C,), 0),  # colour revealed
        _block((R + hs + hs,)),  # rank revealed, reveal outcome, position played/discarded
        _block((C, R), 0),  # card played/discarded
        _block((2,)),  # scored, added info token
    ]
    card = [_block((C, R), 0), _block((C,), 0), _block((R,))]  # v0 belief per card: deductions, colour hint, rank hint
    blocks += card * (n * hs)
    colour = np.concatenate([b[0] for b in blocks])
    stride = np.concatenate([b[1] for b in blocks])
    assert colour.size == env.obs_size, (colour.size, env.obs_size)

    a_colour = np.zeros(env.num_moves, int)
    a_stride = np.zeros(env.num_moves, int)
    for i in np.asarray(env.color_action_range):
        a_colour[i] = (i - 2 * hs) % C
        a_stride[i] = 1
    return colour, stride, a_colour, a_stride


class ColourSymmetry:
    def __init__(self, env):
        self.num_colors = env.num_colors
        colour, stride, a_colour, a_stride = _tables(env)
        self._colour, self._stride = jnp.asarray(colour), jnp.asarray(stride)
        self._a_colour, self._a_stride = jnp.asarray(a_colour), jnp.asarray(a_stride)
        self._obs_base = jnp.arange(colour.size)
        self._act_base = jnp.arange(a_colour.size)

    def obs_index(self, sigma_inv):
        """sigma_inv [..., C] -> gather index [..., obs_size]."""
        return self._obs_base + self._stride * (jnp.take(sigma_inv, self._colour, axis=-1) - self._colour)

    def action_index(self, sigma_inv):
        """sigma_inv [..., C] -> gather index [..., num_actions] (maps view actions to real actions)."""
        return self._act_base + self._a_stride * (jnp.take(sigma_inv, self._a_colour, axis=-1) - self._a_colour)
