"""OBL fictitious states: valid games, consistent with what the actor knows, drawn from the exact distribution."""

import jax
import jax.numpy as jnp
import numpy as np

import jaxmarl
from hanabirl.obl import resample_hand, unseen_counts


def card_total(state):
    return np.asarray(state.player_hands.sum((0, 1)) + state.deck.sum(0) + state.discard_pile.sum(0)
                      + state.fireworks).ravel()


def random_states(env, seed, n=40):
    """States from random games that rarely play (so they last), at many points of the game."""
    rng = np.random.default_rng(seed)
    step = jax.jit(env.step_env)
    _, state = env.reset(jax.random.PRNGKey(seed))
    out = []
    while len(out) < n:
        if bool(state.terminal):
            _, state = env.reset(jax.random.PRNGKey(int(rng.integers(1 << 30))))
        out.append(state)
        legal = env.get_legal_moves(state)
        acts = {}
        for a in env.agents:
            idx = np.flatnonzero(np.asarray(legal[a]))
            safe = idx[~np.isin(idx, np.asarray(env.play_action_range))]
            acts[a] = jnp.array(int(rng.choice(idx if rng.random() < 0.15 or safe.size == 0 else safe)))
        _, state, _, _, _ = step(jax.random.PRNGKey(0), state, acts)
    return out


def test_fictitious_states_are_valid_and_consistent():
    env = jaxmarl.make("hanabi", num_agents=2)
    resample = jax.jit(lambda k, s: resample_hand(env, k, s))
    full = np.asarray(env.get_full_deck().sum(0)).ravel()
    changed = 0
    for i, state in enumerate(random_states(env, 0, n=80)):
        fict, ok = resample(jax.random.PRNGKey(i), state)
        seat = int(np.argmax(np.asarray(state.cur_player_idx)))
        np.testing.assert_array_equal(card_total(fict), full)  # every card exactly once
        for s in range(env.num_agents):
            if s != seat:
                np.testing.assert_array_equal(np.asarray(fict.player_hands[s]), np.asarray(state.player_hands[s]))
        real, new = np.asarray(state.player_hands[seat]), np.asarray(fict.player_hands[seat])
        np.testing.assert_array_equal(real.any((1, 2)), new.any((1, 2)))  # same occupied slots
        know = np.asarray(state.card_knowledge[seat]).reshape(real.shape)
        assert (know[new.any((1, 2))] >= new[new.any((1, 2))]).all()  # consistent with clues
        # undealt cards stay at the undealt positions; dealt positions stay empty
        ncd = int(state.num_cards_dealt)
        assert not np.asarray(fict.deck)[:ncd].any()
        assert np.asarray(fict.deck)[ncd:].sum() == np.asarray(state.deck)[ncd:].sum()
        # the actor's view is unchanged: legal moves and its observation of the partner
        for a in env.agents:
            np.testing.assert_array_equal(np.asarray(env.get_legal_moves(fict)[a]),
                                          np.asarray(env.get_legal_moves(state)[a]))
        assert bool(ok)
        changed += not np.array_equal(real, new)
        np.testing.assert_array_equal(np.asarray(unseen_counts(env, fict, seat)),
                                      np.asarray(unseen_counts(env, state, seat)))
    assert changed > 40


def test_draw_matches_exact_posterior():
    """All five slots known to be 1s: by exchangeability, P(slots 0 and 1 share a colour) = sum_c n_c(n_c-1) / N(N-1)
    over the unseen 1s. An independent per-slot draw (no rejection) would give sum_c n_c^2 / N^2 instead."""
    env = jaxmarl.make("hanabi", num_agents=2)
    full = np.asarray(env.get_full_deck())
    pairs = np.array([np.argwhere(c)[0] for c in full])
    ones = np.flatnonzero(pairs[:, 1] == 0)
    rest = np.setdiff1d(np.arange(len(pairs)), ones)
    rng = np.random.default_rng(0)
    # seat 0: five 1s of different colours; seat 1 (partner): three 1s + two other cards
    first = list(ones[[0, 3, 6, 9, 12]]) + list(ones[[1, 2, 4]]) + list(rest[:2])
    order = first + list(rng.permutation(np.setdiff1d(np.arange(len(pairs)), first)))
    _, state = env.reset_from_deck_of_pairs(jnp.asarray(pairs[order]))
    mask = np.zeros((env.num_colors, env.num_ranks)); mask[:, 0] = 1
    know = state.card_knowledge.at[0].set(jnp.tile(jnp.asarray(mask.ravel()), (env.hand_size, 1)))
    state = state.replace(card_knowledge=know)

    n = 20000
    fict, ok = jax.jit(jax.vmap(lambda k: resample_hand(env, k, state, tries=64)))(jax.random.split(jax.random.PRNGKey(1), n))
    assert np.asarray(ok).mean() > 0.99
    colours = np.asarray(fict.player_hands[:, 0].sum(-1).argmax(-1))  # [n, hs]
    same = (colours[:, 0] == colours[:, 1]).mean()
    unseen = np.array([3, 3, 3, 3, 3]) - np.bincount(pairs[first[5:8], 0], minlength=5)
    N = unseen.sum()
    exact = (unseen * (unseen - 1)).sum() / (N * (N - 1))
    naive = (unseen ** 2).sum() / N ** 2
    assert abs(same - exact) < 4 * np.sqrt(exact * (1 - exact) / n), (same, exact, naive)
    assert abs(same - naive) > 8 * np.sqrt(exact * (1 - exact) / n)
    assert (np.bincount(colours.ravel(), minlength=5) <= unseen * n).all()
    per_hand = np.stack([(colours == c).sum(1) for c in range(5)], 1)
    assert (per_hand <= unseen).all()  # never more copies than exist
