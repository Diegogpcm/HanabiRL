import jax
import numpy as np

from hanabirl.ippo import Config, make_evaluate, make_train


def test_train_chunk_and_eval_run():
    cfg = Config(num_envs=8, num_steps=8, total_timesteps=8 * 8 * 4, updates_per_chunk=2,
                 num_minibatches=2, update_epochs=1, hidden_sizes=(32,))
    init, train_chunk = make_train(cfg)
    runner = init(jax.random.PRNGKey(0))
    runner, metrics = train_chunk(runner)
    assert int(runner.update) == 2
    assert np.isfinite(np.asarray(metrics["loss"])).all()

    scores, finished = make_evaluate(cfg, num_games=4)(runner.train_state.params, jax.random.PRNGKey(1))
    scores = np.asarray(scores)
    assert scores.shape == (4,) and (scores >= 0).all() and (scores <= 25).all()
    assert np.asarray(finished).all()
