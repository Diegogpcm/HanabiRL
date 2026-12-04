import jax
import numpy as np
import pytest

from hanabirl.ippo import Config, make_evaluate, make_train


@pytest.mark.parametrize("network,hidden,other_play",
                         [("mlp", (32,), False), ("lstm", (32, 32), False), ("mlp", (32,), True), ("lstm", (32, 32), True),
                          ("mlp", (32,), "obl")])
def test_train_chunk_and_eval_run(network, hidden, other_play):
    obl = other_play == "obl"
    other_play = other_play is True
    cfg = Config(num_envs=8, num_steps=8, total_timesteps=8 * 8 * 4, updates_per_chunk=2,
                 num_minibatches=2, update_epochs=1, hidden_sizes=hidden, network=network, other_play=other_play,
                 obl=obl)
    init, train_chunk = make_train(cfg)
    runner = init(jax.random.PRNGKey(0))
    runner, metrics = train_chunk(runner)
    assert int(runner.update) == 2
    perms = np.asarray(runner.sigma_inv)
    assert (np.sort(perms, axis=1) == np.arange(5)).all()
    assert (perms != np.arange(5)).any() == other_play
    assert np.isfinite(np.asarray(metrics["loss"])).all()
    if obl:
        assert (np.asarray(metrics["obl_accept"]) > 0.9).all()

    scores, finished = make_evaluate(cfg, num_games=4)(runner.train_state.params, jax.random.PRNGKey(1))
    scores = np.asarray(scores)
    assert scores.shape == (4,) and (scores >= 0).all() and (scores <= 25).all()
    assert np.asarray(finished).all()


@pytest.mark.parametrize("other_play", [False, True])
def test_recurrent_minibatch_replays_rollout(other_play):
    """With lr=0, the LSTM replayed over the stored sequences must reproduce the rollout's log-probs (KL 0):
    checks hidden-state resets at episode starts and the column minibatching from the rollout's initial state.
    The params are first trained at a high lr so the policy is far from uniform (else any state would pass)."""
    kw = dict(num_envs=8, num_steps=16, updates_per_chunk=5, num_minibatches=4, update_epochs=2,
              hidden_sizes=(32, 32), network="lstm", ent_coef=0.0,
              other_play=other_play)
    cfg_a = Config(total_timesteps=8 * 16 * 1000, lr=1e-2, anneal_lr=False, **kw)
    init_a, train_a = make_train(cfg_a)
    runner = init_a(jax.random.PRNGKey(0))
    for _ in range(4):
        runner, metrics = train_a(runner)
    assert float(metrics["entropy"][-1]) < 2.0  # uniform over the ~13 legal moves would be ~2.5

    cfg_b = Config(total_timesteps=8 * 16 * 1000, lr=0.0, anneal_lr=False, **kw)
    init_b, train_b = make_train(cfg_b)
    runner_b = init_b(jax.random.PRNGKey(1))
    runner_b = runner_b._replace(train_state=runner_b.train_state.replace(params=runner.train_state.params))
    for _ in range(3):  # episodes end and restart inside the 16-step sequences
        runner_b, metrics = train_b(runner_b)
        assert np.abs(np.asarray(metrics["approx_kl"])).max() < 1e-6


def test_lstm_resets_state_at_episode_start():
    """An LSTM step flagged as an episode start must behave exactly like the first step of a fresh sequence."""
    import jax.numpy as jnp

    from hanabirl.networks import ActorCriticLSTM, ScannedLSTM

    net = ActorCriticLSTM(num_actions=21, embed_size=16, lstm_size=16)
    rng = np.random.default_rng(0)
    obs = jnp.asarray(rng.normal(size=(5, 3, 658)), jnp.float32)
    legal = jnp.ones((5, 3, 21))
    carry0 = ScannedLSTM.initialize_carry(3, 16)
    params = net.init(jax.random.PRNGKey(0), carry0, obs, jnp.zeros((5, 3), bool), legal)

    resets = jnp.zeros((5, 3), bool).at[3, 1].set(True)  # column 1 starts a new episode at t = 3
    _, logits, value = net.apply(params, carry0, obs, resets, legal)
    _, logits_fresh, value_fresh = net.apply(params, carry0, obs[3:], jnp.zeros((2, 3), bool), legal[3:])
    np.testing.assert_allclose(logits[3:, 1], logits_fresh[:, 1], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(value[3:, 1], value_fresh[:, 1], rtol=1e-5, atol=1e-6)
    assert not np.allclose(logits[3:, 0], logits_fresh[:, 0])  # columns without a reset keep their memory
