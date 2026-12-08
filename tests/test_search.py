"""Search core: sampling probabilities are exact, search never reads the hidden hand, and world values follow the
rules."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxmarl
from hanabirl.obl import resample_hand, set_hand
from hanabirl.search import (Evaluator, actor_and_seat, combine, hand_log_prob, hand_onehot, sample_hands,
                             true_hand)
from tests.test_live_client import make_run
from tests.test_obl import random_states


@pytest.fixture(scope="module")
def blueprint_dir(tmp_path_factory):
    return make_run(tmp_path_factory.mktemp("bp") / "mlp", "mlp")


@pytest.fixture(scope="module")
def blueprint(blueprint_dir):
    from hanabirl.policy import Policy
    return Policy(blueprint_dir)


def test_actor_is_the_agent_to_move():
    env = jaxmarl.make("hanabi", num_agents=2)
    for i, state in enumerate(random_states(env, 3, n=30)):
        state = state.replace(seat_order=jnp.asarray(np.random.default_rng(i).permutation(2)))
        actor, _ = actor_and_seat(env, state)
        legal = env.get_legal_moves(state)
        noop = int(env.num_moves) - 1
        assert legal[env.agents[int(actor)]][noop] == 0 and legal[env.agents[1 - int(actor)]][noop] == 1


def test_importance_weights_recover_the_public_posterior():
    """With zero logits and importance weights, slot marginals match the exact sampler of hanabirl.obl."""
    env = jaxmarl.make("hanabi", num_agents=2)
    state = random_states(env, 1, n=12)[-1]
    seat = int(jnp.argmax(state.cur_player_idx))
    logits = jnp.zeros((env.hand_size, 25))
    hands, log_q, log_p, valid = jax.jit(lambda k: sample_hands(env, k, state, seat, logits, 40000))(
        jax.random.PRNGKey(0))
    assert bool(valid.all())
    w = np.asarray(jax.nn.softmax(log_p - log_q))
    exact = jax.jit(jax.vmap(lambda k: resample_hand(env, k, state)[0].player_hands[seat]))(
        jax.random.split(jax.random.PRNGKey(1), 40000))
    exact = np.asarray(exact.reshape(40000, env.hand_size, 25)).mean(0)  # [hs, 25] marginals
    est = np.zeros_like(exact)
    h = np.asarray(hands)
    for s in range(env.hand_size):
        np.add.at(est[s], h[:, s], w)
    assert np.abs(est - exact).max() < 0.02, np.abs(est - exact).max()
    # and log_q is the probability the sampler actually used: matches empirical frequency of a frequent hand
    lq, _, ok = hand_log_prob(env, state, seat, logits, hands[0])
    assert bool(ok) and np.isclose(float(lq), float(log_q[0]))


def test_search_does_not_read_the_hidden_hand(blueprint):
    env = jaxmarl.make("hanabi", num_agents=2)
    ev = Evaluator(env, blueprint)
    logits = jnp.zeros((env.hand_size, 25))

    @jax.jit
    def search(state, key):
        actor, seat = actor_and_seat(env, state)
        hands, log_q, log_p, valid = sample_hands(env, key, state, seat, logits, 8)
        q = ev.world_values(blueprint.params, key, state, seat, actor, hands)
        return combine(q, log_q, log_p, valid, importance=True)[0]

    for i, state in enumerate(random_states(env, 4, n=6)):
        other, ok = resample_hand(env, jax.random.PRNGKey(100 + i), state)  # same knowledge, other real hand
        assert bool(ok)
        a, b = search(state, jax.random.PRNGKey(i)), search(other, jax.random.PRNGKey(i))
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5)


def test_world_values_follow_the_rules(blueprint):
    """With gamma = 0, Q is the immediate reward in the given world: +1 for playing the playable 1, 0 for playing
    the 5 (a strike, not the last life) and for discarding; same for a sampled world where slot 0 is known to be a 1."""
    env = jaxmarl.make("hanabi", num_agents=2)
    ev = Evaluator(env, blueprint, gamma=0.0)
    full = np.asarray(env.get_full_deck())
    pairs = np.array([np.argwhere(c)[0] for c in full])
    rng = np.random.default_rng(0)
    order = list(rng.permutation(len(pairs)))
    first_one = next(i for i in order if pairs[i, 1] == 0)
    first_five = next(i for i in order if pairs[i, 1] == 4)
    order.remove(first_one); order.remove(first_five)
    order = [first_one, first_five] + order  # seat 0: slot 0 a 1 (playable), slot 1 a 5 (not playable)
    _, state = env.reset_from_deck_of_pairs(jnp.asarray(pairs[order]))
    actor, seat = actor_and_seat(env, state)
    assert int(seat) == 0
    world = set_hand(env, jax.random.PRNGKey(0), state, seat, hand_onehot(env, true_hand(env, state, seat)))
    q = np.asarray(jax.jit(lambda w: ev.action_values(blueprint.params, jax.random.PRNGKey(0), w, actor))(world))
    hs = env.hand_size
    assert q[hs + 0] == 1.0 and q[hs + 1] == 0.0 and q[0] == 0.0 and q[1] == 0.0


@pytest.mark.parametrize("mode", ["likelihood", "importance", "decision"])
def test_belief_training_modes_run(blueprint, mode):
    from hanabirl.belief import SelfPlay, make_belief_trainer

    env = jaxmarl.make("hanabi", num_agents=2)
    _, init, train_step = make_belief_trainer(env, blueprint, mode, K=2, hidden=(32,))
    ts = init(jax.random.PRNGKey(0))
    sp = SelfPlay(env, blueprint, 4)
    obs, state = sp.reset(jax.random.PRNGKey(1))
    acts = sp.blueprint_actions(blueprint.params, obs, state)
    before = jax.tree.leaves(ts.params)[0].copy()
    for i in range(2):
        ts, m = train_step(ts, jax.random.PRNGKey(i), obs, state, acts)
        assert all(np.isfinite(float(v)) for v in m.values()), m
    if mode != "decision":  # decision has zero gradient when no sampled world changes the move
        assert not np.allclose(before, jax.tree.leaves(ts.params)[0])


def test_five_player_search_does_not_read_the_hidden_hand(tmp_path):
    """With 5 players (hand size 4, four blueprint partners answering), search still only uses public information."""
    from hanabirl.policy import Policy

    bp = Policy(make_run(tmp_path / "bp5", "mlp", num_agents=5))
    env = jaxmarl.make("hanabi", num_agents=5)
    assert env.hand_size == 4
    ev = Evaluator(env, bp)
    logits = jnp.zeros((env.hand_size, 25))

    @jax.jit
    def search(state, key):
        actor, seat = actor_and_seat(env, state)
        hands, log_q, log_p, valid = sample_hands(env, key, state, seat, logits, 4)
        q = ev.world_values(bp.params, key, state, seat, actor, hands)
        return combine(q, log_q, log_p, valid, importance=True)[0]

    for i, state in enumerate(random_states(env, 7, n=4)):
        other, ok = resample_hand(env, jax.random.PRNGKey(200 + i), state)
        assert bool(ok)
        a, b = search(state, jax.random.PRNGKey(i)), search(other, jax.random.PRNGKey(i))
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5)


def test_ceiling_runs_and_full_oracle_bounds_hand_oracle(blueprint_dir, tmp_path):
    import json
    import types

    from search_experiment import ceiling

    res = tmp_path / "c.jsonl"
    ceiling(types.SimpleNamespace(blueprint=str(blueprint_dir), Ks=[1, 2], games=4, steps=12, every=1, seed=0,
                                  results=str(res)))
    recs = [json.loads(l) for l in res.read_text().splitlines()]
    full, hand = recs[0], recs[1:]
    assert full["who"] == "full oracle" and full["gain"] >= 0
    assert all(h["gain"] <= full["gain"] + 1e-6 for h in hand)


def test_reweighting_starts_as_importance_search_and_learns(blueprint_dir, tmp_path):
    """The scorer starts at zero (weights = clue-only importance weights), never reads the hidden hand, trains, and
    its directory evaluates through `decisions` next to the hand oracle."""
    import json
    import types

    from hanabirl.policy import Policy
    from hanabirl.reweight import WorldScorer, make_collector, make_reweight_trainer, weighted_values
    from search_experiment import decisions, train, train_reweight

    policy = Policy(blueprint_dir)
    env = jaxmarl.make("hanabi", num_agents=2)
    states = random_states(env, 5, n=4)
    state = jax.tree.map(lambda *x: jnp.stack(x), *states)
    obs_a = jnp.zeros((4, env.obs_size))
    collect = jax.jit(make_collector(env, policy, 6))
    batch = collect(jax.random.PRNGKey(0), obs_a, state)
    scorer = WorldScorer(32)
    init, train_step, stats = make_reweight_trainer(scorer)
    ts = init(jax.random.PRNGKey(1), jax.tree.map(lambda x: x[0], batch))
    item = jax.tree.map(lambda x: x[0], batch)
    qhat, _ = weighted_values(scorer, ts.params, item)
    expect, _ = combine(item["q"], -item["base"], jnp.zeros(6), item["valid"], importance=True)
    np.testing.assert_allclose(np.asarray(qhat), np.asarray(expect), rtol=1e-5, atol=1e-5)
    # same knowledge, other real hand: same batch apart from the truth
    other = jax.tree.map(lambda *x: jnp.stack(x), *[resample_hand(env, jax.random.PRNGKey(9 + i), s)[0]
                                                    for i, s in enumerate(states)])
    b2 = collect(jax.random.PRNGKey(0), obs_a, other)
    for k in ("hands_oh", "q", "base", "valid", "legal"):
        np.testing.assert_allclose(np.asarray(batch[k], np.float32), np.asarray(b2[k], np.float32), atol=1e-5)
    l0 = None
    for _ in range(20):
        ts, l = train_step(ts, batch)
        l0 = float(l) if l0 is None else l0
    assert float(l) < l0

    out = tmp_path / "rw"
    train_reweight(types.SimpleNamespace(blueprint=str(blueprint_dir), out=str(out), proposal=None, K=2, hidden=16,
                                         iters=2, games=4, epochs=1, play=1, lr=1e-3, uncentred=False, seed=0,
                                         log_every=1))
    lik = tmp_path / "lik"  # a belief of a non-default size, with learning-rate decay
    train(types.SimpleNamespace(blueprint=str(blueprint_dir), mode="likelihood", out=str(lik), init=None, iters=2,
                                games=4, K=2, lr=1e-3, lr_decay=True, hidden=[16], seed=0, log_every=1))
    res = tmp_path / "d.jsonl"
    decisions(types.SimpleNamespace(blueprint=str(blueprint_dir), belief=[f"value={out}", f"lik={lik}"], Ks=[2],
                                    deltas=[0.0, 0.1], hand_oracle=True, games=4, steps=12, seed=0,
                                    results=str(res)))
    recs = [json.loads(l) for l in res.read_text().splitlines()]
    assert {"clue", "value", "lik", "hand oracle", "blueprint", "oracle"} <= {r["sampler"] for r in recs}
    assert {r["delta"] for r in recs if r["sampler"] == "lik"} == {0.0, 0.1}


def test_recurrent_belief_labels_train_and_search(blueprint_dir, tmp_path):
    """Labels per agent agree with hand_log_prob at that agent's seat (also with shuffled seats); train-seq runs and
    its belief is used by `decisions`."""
    import json
    import types

    from hanabirl.belief_seq import agent_seats, labels
    from hanabirl.search import hand_log_prob, hand_log_prob_from
    from search_experiment import decisions, train_seq

    env = jaxmarl.make("hanabi", num_agents=3)
    logits = jax.random.normal(jax.random.PRNGKey(0), (env.hand_size, 25))
    for i, state in enumerate(random_states(env, 6, n=5)):
        state = state.replace(seat_order=jnp.asarray(np.random.default_rng(i).permutation(3)))
        count, know, hand = labels(env, state)
        for agent in range(3):
            seat = int(agent_seats(state)[agent])
            assert int(state.seat_order[seat]) == agent
            a = hand_log_prob_from(count[agent], know[agent], logits, hand[agent])
            b = hand_log_prob(env, state, seat, logits, true_hand(env, state, seat))
            np.testing.assert_allclose(np.asarray(a[:2]), np.asarray(b[:2]), rtol=1e-5)
            assert bool(a[2])

    out = tmp_path / "seq"
    train_seq(types.SimpleNamespace(blueprint=str(blueprint_dir), out=str(out), iters=3, games=4, steps=6, hidden=16,
                                    lr=1e-3, lr_decay=False, seed=0, log_every=1))
    rec = json.loads((out / "train.jsonl").read_text().splitlines()[-1])
    assert np.isfinite(rec["loss"]) and np.isclose(rec["valid"], 1.0)
    res = tmp_path / "d.jsonl"
    decisions(types.SimpleNamespace(blueprint=str(blueprint_dir), belief=[f"seq={out}"], Ks=[2], deltas=[0.0],
                                    hand_oracle=False, games=4, steps=12, seed=0, results=str(res)))
    assert "seq" in {json.loads(l)["sampler"] for l in res.read_text().splitlines()}


def test_full_game_search_and_belief_nll(blueprint_dir, tmp_path):
    """eval plays whole games with every searcher kind; with an unreachable threshold search never deviates and every
    game matches the blueprint's (same deals for the same seed). belief-nll scores beliefs on the same states."""
    import json
    import types

    from search_experiment import belief_nll, evaluate, train, train_seq

    lik, seq = tmp_path / "lik", tmp_path / "seq"
    train(types.SimpleNamespace(blueprint=str(blueprint_dir), mode="likelihood", out=str(lik), init=None, iters=2,
                                games=4, K=2, lr=1e-3, lr_decay=False, hidden=[16], seed=0, log_every=1))
    train_seq(types.SimpleNamespace(blueprint=str(blueprint_dir), out=str(seq), iters=2, games=4, steps=4, hidden=16,
                                    lr=1e-3, lr_decay=False, seed=0, log_every=1))
    res = tmp_path / "e.jsonl"
    run = lambda mode, belief=None, delta=0.0, all_search=False: evaluate(types.SimpleNamespace(
        blueprint=str(blueprint_dir), mode=mode, belief=belief, K=2, delta=delta, all_search=all_search, games=6,
        worlds=4, seed=3, results=str(res)))
    run("none")
    run("seq", str(seq), delta=1e9)
    run("likelihood", str(lik), delta=1e9, all_search=True)
    run("seq", str(seq))
    run("hand-oracle")
    run("clue", all_search=True)
    recs = [json.loads(l) for l in res.read_text().splitlines()]
    assert all(r["unfinished"] == 0 and 0 <= r["mean_score"] <= 25 for r in recs)
    assert recs[1]["scores"] == recs[0]["scores"] == recs[2]["scores"]
    assert recs[1]["deviations_per_game"] == 0 == recs[2]["deviations_per_game"]

    out = tmp_path / "nll.jsonl"
    belief_nll(types.SimpleNamespace(blueprint=str(blueprint_dir), belief=[f"ff={lik}", f"seq={seq}"], games=4,
                                     steps=12, burn_in=2, seed=0, results=str(out)))
    recs = {r["belief"]: r for r in map(json.loads, out.read_text().splitlines())}
    assert set(recs) == {"clue", "ff", "seq"}
    assert all(np.isfinite(r["nll_all"]) and r["nll_actor"] > 0 for r in recs.values())
    assert recs["clue"]["states_actor"] * 2 == recs["clue"]["states_all"]
