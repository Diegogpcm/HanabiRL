"""The colour-permutation tables must match JaxMARL exactly: a game dealt from a colour-permuted deck, with the same
moves (colour clues renamed), must produce the permuted observations and legal moves at every step."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxmarl
from hanabirl.symmetry import ColourSymmetry


@pytest.mark.parametrize("num_agents,seed", [(2, 0), (2, 1), (3, 2)])
def test_permuted_deck_gives_permuted_observations(num_agents, seed):
    env = jaxmarl.make("hanabi", num_agents=num_agents)
    sym = ColourSymmetry(env)
    rng = np.random.default_rng(seed)
    sigma = rng.permutation(env.num_colors)
    sigma_inv = np.argsort(sigma)
    obs_idx = np.asarray(sym.obs_index(jnp.asarray(sigma_inv)))
    act_idx = np.asarray(sym.action_index(jnp.asarray(sigma_inv)))
    assert sorted(obs_idx) == list(range(env.obs_size)) and sorted(act_idx) == list(range(env.num_moves))

    full = np.asarray(env.get_full_deck())
    deck = np.array([np.argwhere(c)[0] for c in full])[rng.permutation(len(full))]  # shuffled (colour, rank) pairs
    obs_a, state_a = env.reset_from_deck_of_pairs(jnp.asarray(deck))
    obs_b, state_b = env.reset_from_deck_of_pairs(jnp.asarray(np.stack([sigma[deck[:, 0]], deck[:, 1]], 1)))
    step = jax.jit(env.step_env)
    colour_clues = 0
    for t in range(200):
        legal_a, legal_b = env.get_legal_moves(state_a), env.get_legal_moves(state_b)
        for ag in env.agents:
            np.testing.assert_array_equal(np.asarray(obs_b[ag]), np.asarray(obs_a[ag])[obs_idx], err_msg=f"t={t}")
            np.testing.assert_array_equal(np.asarray(legal_b[ag]), np.asarray(legal_a[ag])[act_idx])
        if bool(state_a.terminal):
            break
        actions_a, actions_b = {}, {}
        for ag in env.agents:
            legal = np.flatnonzero(np.asarray(legal_a[ag]))
            safe = legal[~np.isin(legal, np.asarray(env.play_action_range))]  # play rarely: long games
            a = int(rng.choice(legal if rng.random() < 0.1 or safe.size == 0 else safe))
            actions_a[ag] = jnp.array(a)
            actions_b[ag] = jnp.array(int(np.flatnonzero(act_idx == a)[0]))  # the same move in b's colours
            colour_clues += a in np.asarray(env.color_action_range)
        obs_a, state_a, _, _, _ = step(jax.random.PRNGKey(0), state_a, actions_a)
        obs_b, state_b, _, _, _ = step(jax.random.PRNGKey(0), state_b, actions_b)
    assert bool(state_a.terminal) and colour_clues > 0
