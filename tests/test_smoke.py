import jax
import numpy as np
import pytest

from hanabirl.ippo import Config, make_evaluate, make_train


@pytest.mark.parametrize("network,hidden,other_play",
                         [("mlp", (32,), False), ("lstm", (32, 32), False), ("mlp", (32,), True), ("lstm", (32, 32), True),
                          ("mlp", (32,), "obl"), ("transformer", (32,), False)])
def test_train_chunk_and_eval_run(network, hidden, other_play):
    obl = other_play == "obl"
    other_play = other_play is True
    cfg = Config(num_envs=8, num_steps=8, total_timesteps=8 * 8 * 4, updates_per_chunk=2,
                 num_minibatches=2, update_epochs=1, hidden_sizes=hidden, network=network, other_play=other_play,
                 obl=obl, tf_heads=2, tf_window=4)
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


@pytest.mark.parametrize("network,other_play", [("lstm", False), ("lstm", True), ("transformer", False),
                                                ("lstm2", False)])
def test_recurrent_minibatch_replays_rollout(network, other_play):
    """With lr=0, the LSTM replayed over the stored sequences must reproduce the rollout's log-probs (KL 0):
    checks hidden-state resets at episode starts and the column minibatching from the rollout's initial state.
    The params are first trained at a high lr so the policy is far from uniform (else any state would pass)."""
    kw = dict(num_envs=8, num_steps=16, updates_per_chunk=5, num_minibatches=4, update_epochs=2,
              hidden_sizes=(32, 32), network=network.rstrip("2"), ent_coef=0.0,
              other_play=other_play, tf_heads=2, tf_window=4, lstm_layers=2 if network == "lstm2" else 1)
    cfg_a = Config(total_timesteps=8 * 16 * 1000, lr=1e-2, anneal_lr=False, **kw)
    init_a, train_a = make_train(cfg_a)
    runner = init_a(jax.random.PRNGKey(0))
    for _ in range(12):
        runner, metrics = train_a(runner)
        if float(metrics["entropy"][-1]) < 2.0:
            break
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


def test_transformer_resets_memory_and_attends_within_window():
    """An episode start must behave like a fresh sequence; without one, steps further back than the window must not
    matter, and steps inside it must."""
    import jax.numpy as jnp

    from hanabirl.networks import ActorCriticTransformer, WindowedTransformer

    W = 3
    net = ActorCriticTransformer(num_actions=21, d_model=16, num_layers=2, num_heads=2, window=W)
    rng = np.random.default_rng(0)
    obs = jnp.asarray(rng.normal(size=(8, 3, 658)), jnp.float32)
    legal = jnp.ones((8, 3, 21))
    carry0 = WindowedTransformer.initialize_carry(3, 16, 2, W)
    params = net.init(jax.random.PRNGKey(0), carry0, obs, jnp.zeros((8, 3), bool), legal)
    params = jax.tree.map(lambda p: p + 0.3 * jnp.asarray(rng.normal(size=p.shape), p.dtype), params)  # break symmetry

    resets = jnp.zeros((8, 3), bool).at[3, 1].set(True)
    _, logits, value = net.apply(params, carry0, obs, resets, legal)
    _, logits_fresh, value_fresh = net.apply(params, carry0, obs[3:], jnp.zeros((5, 3), bool), legal[3:])
    np.testing.assert_allclose(logits[3:, 1], logits_fresh[:, 1], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(value[3:, 1], value_fresh[:, 1], rtol=1e-4, atol=1e-5)
    assert not np.allclose(logits[3:, 0], logits_fresh[:, 0])

    # changing step 0 changes steps 1..W (in the window, through layer-2 memory also later), not ones beyond 2W
    _, logits, _ = net.apply(params, carry0, obs, jnp.zeros((8, 3), bool), legal)
    _, logits2, _ = net.apply(params, carry0, obs.at[0].add(1.0), jnp.zeros((8, 3), bool), legal)
    assert not np.allclose(logits[1], logits2[1])
    np.testing.assert_allclose(logits[2 * W + 1:], logits2[2 * W + 1:], rtol=1e-5, atol=1e-6)


def test_transformer_whole_sequence_equals_chunks():
    """Processing a sequence at once must equal processing it in chunks (including single steps) chained through the
    carry, with episode resets anywhere, including at chunk boundaries."""
    import jax.numpy as jnp

    from hanabirl.networks import ActorCriticTransformer, WindowedTransformer

    W, T, B = 4, 13, 3
    net = ActorCriticTransformer(num_actions=21, d_model=16, num_layers=2, num_heads=2, window=W)
    rng = np.random.default_rng(1)
    obs = jnp.asarray(rng.normal(size=(T, B, 658)), jnp.float32)
    legal = jnp.ones((T, B, 21))
    resets = jnp.asarray(rng.random((T, B)) < 0.15).at[0].set(True).at[6, 2].set(True)
    carry0 = WindowedTransformer.initialize_carry(B, 16, 2, W)
    params = net.init(jax.random.PRNGKey(0), carry0, obs, resets, legal)
    params = jax.tree.map(lambda p: p + 0.3 * jnp.asarray(rng.normal(size=p.shape), p.dtype), params)

    carry_full, logits_full, value_full = net.apply(params, carry0, obs, resets, legal)
    carry, outs = carry0, []
    for a, b in [(0, 1), (1, 2), (2, 6), (6, 7), (7, 13)]:
        carry, lg, v = net.apply(params, carry, obs[a:b], resets[a:b], legal[a:b])
        outs.append((lg, v))
    np.testing.assert_allclose(np.concatenate([o[0] for o in outs]), logits_full, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.concatenate([o[1] for o in outs]), value_full, rtol=1e-4, atol=1e-4)
    for x, y in zip(jax.tree.leaves(carry), jax.tree.leaves(carry_full)):
        np.testing.assert_allclose(np.asarray(x, np.float32), np.asarray(y, np.float32), rtol=1e-4, atol=1e-4)
