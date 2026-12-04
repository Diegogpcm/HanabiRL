"""The mirror of a hanab.live game must reproduce the JaxMARL observation and legal moves exactly."""

import jax
import numpy as np
import pytest

import jaxmarl
from hanabirl.live.mirror import GameMirror
from hanabirl.live.sim import simulate


def random_policy(seed):
    rng = np.random.default_rng(seed)

    def choose(seat, obs, legal):
        return int(rng.choice(np.flatnonzero(legal)))

    return choose


def hint_heavy_policy(seed):
    """Prefers clues and plays, so games run long and clue our hand a lot."""
    rng = np.random.default_rng(seed)

    def choose(seat, obs, legal):
        idx = np.flatnonzero(legal)
        w = np.where(idx >= 10, 4.0, np.where(idx >= 5, 0.3, 1.0))
        return int(rng.choice(idx, p=w / w.sum()))

    return choose


def no_play_policy(seed):
    """Only clues and discards: the game runs until the deck is empty (tests the final round)."""
    rng = np.random.default_rng(seed)

    def choose(seat, obs, legal):
        idx = np.flatnonzero(legal)
        idx = idx[(idx < 5) | (idx >= 10)]
        return int(rng.choice(idx))

    return choose


@pytest.mark.parametrize("seed,viewer,policy", [(0, 0, random_policy), (1, 1, random_policy),
                                                (2, 0, hint_heavy_policy), (3, 1, hint_heavy_policy),
                                                (4, 0, hint_heavy_policy), (5, 0, no_play_policy),
                                                (6, 1, no_play_policy)])
def test_mirror_matches_env(seed, viewer, policy):
    env = jaxmarl.make("hanabi", num_agents=2)
    mirror = GameMirror(2, viewer)
    steps = 0
    for step in simulate(env, viewer, policy(seed), jax.random.PRNGKey(seed)):
        if step["actor"] is not None:
            assert mirror.hands == step["orders"], "card orders out of sync"
        if step["actor"] == viewer:
            # what our client would send for this move must be the move the site then reports
            site = mirror.to_site_action(step["action"])
            ev = step["events"][0]
            assert site["type"] == ev["type"] or (site["type"] == "play" and ev["type"] == "misplay")
            if site["type"] == "clue":
                assert site["receiverIndex"] == ev["receiverIndex"] and site["clue"] == ev["clue"]
            else:
                assert site["order"] == ev["order"]
        mirror.apply_events(step["events"])
        obs, legal = mirror.observation()
        np.testing.assert_array_equal(obs, step["obs"], err_msg=f"obs differ after step {steps}")
        np.testing.assert_array_equal(legal, step["legal"], err_msg=f"legal differ after step {steps}")
        steps += 1
    assert mirror.finished
    assert steps > 5
    if policy is no_play_policy:
        assert int(mirror.state.num_cards_dealt) == 50  # the whole deck was drawn: final round reached
