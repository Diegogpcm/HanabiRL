"""Train q_phi for search and evaluate search with it (see hanabirl/belief.py and hanabirl/search.py).

    python search_experiment.py train --blueprint outputs/<mlp run> --mode likelihood --out outputs/q/likelihood
    python search_experiment.py eval --blueprint outputs/<mlp run> --mode likelihood --belief outputs/q/likelihood --K 16

Evaluation: one seat searches (alternating between games), its partner is the plain blueprint. Modes for eval:
none (blueprint only), clue (zero logits, importance weights to the public belief), likelihood / decision (q as the
belief), importance (q as a proposal, importance weights to the public belief).
"""

import argparse
import json
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

import jaxmarl
from hanabirl.ippo import make_env
from hanabirl.belief import MODES, BeliefNet, SelfPlay, actor_obs, make_belief_trainer
from hanabirl.policy import Policy
from hanabirl.reweight import WorldScorer, batched_map, make_collector, make_reweight_trainer, weighted_values
from hanabirl.search import Evaluator, actor_and_seat, combine, sample_hands, true_hand


def belief_net(env, path=None, hidden=None):
    """BeliefNet with the hidden sizes of the belief directory `path` (config.json), or `hidden`, or the default."""
    if path is not None and (Path(path) / "config.json").exists():
        hidden = json.loads((Path(path) / "config.json").read_text()).get("hidden")
    return BeliefNet(env.hand_size, env.num_colors * env.num_ranks, tuple(hidden) if hidden else (512, 512))


def load_belief(env, path):
    net = belief_net(env, path)
    template = net.init(jax.random.PRNGKey(0), jnp.zeros((1, env.obs_size)))
    return net, serialization.from_bytes(template, (Path(path) / "belief.msgpack").read_bytes())


def load_reweight(env, policy, path, K):
    """(collect, scorer, params) of a train-reweight directory, collecting K worlds with its proposal."""
    cfg = json.loads((Path(path) / "config.json").read_text())
    proposal = load_belief(env, cfg["proposal"]) if cfg["proposal"] else None
    collect = make_collector(env, policy, K, proposal)
    scorer = WorldScorer(cfg["hidden"])
    hs, ncards, A = env.hand_size, env.num_colors * env.num_ranks, int(env.num_moves)
    template = scorer.init(jax.random.PRNGKey(0), jnp.zeros(env.obs_size), jnp.zeros((K, hs, ncards)),
                           jnp.zeros((K, A)), jnp.ones(A, bool))
    params = serialization.from_bytes(template, (Path(path) / "reweight.msgpack").read_bytes())
    return collect, scorer, params


def load_seq_belief(env, path):
    from hanabirl.belief_seq import SeqBeliefNet
    cfg = json.loads((Path(path) / "config.json").read_text())
    net = SeqBeliefNet(env.hand_size, env.num_colors * env.num_ranks, cfg["hidden"])
    template = net.init(jax.random.PRNGKey(0), net.initial_carry(1), jnp.zeros((1, 1, env.obs_size)),
                        jnp.ones((1, 1), bool))
    return net, serialization.from_bytes(template, (Path(path) / "seq_belief.msgpack").read_bytes())


def train_seq(args):
    """Train the recurrent belief of hanabirl/belief_seq.py."""
    from hanabirl.belief_seq import make_seq_trainer
    policy = Policy(args.blueprint)
    env = make_env(policy.cfg)
    sp = SelfPlay(env, policy, args.games)
    net, init, iterate = make_seq_trainer(env, policy, sp, args.steps, args.hidden, args.lr,
                                          args.iters if args.lr_decay else 0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    ts, runner = init(jax.random.PRNGKey(args.seed))
    t0, log, acc = time.time(), out / "train.jsonl", []
    for it in range(1, args.iters + 1):
        ts, runner, m = iterate(ts, runner)
        acc.append(m)
        if it % args.log_every == 0 or it == args.iters:
            rec = {"iter": it, "secs": round(time.time() - t0, 1),
                   **{k: float(np.mean([float(a[k]) for a in acc])) for k in acc[0]}}
            acc = []
            print(json.dumps(rec), flush=True)
            with open(log, "a") as f:
                f.write(json.dumps(rec) + "\n")
            (out / "seq_belief.msgpack").write_bytes(serialization.to_bytes(ts.params))


def train_reweight(args):
    """Train the world scorer of hanabirl/reweight.py on states from greedy blueprint self-play."""
    policy = Policy(args.blueprint)
    env = make_env(policy.cfg)
    proposal = load_belief(env, args.proposal) if args.proposal else None
    collect = jax.jit(make_collector(env, policy, args.K, proposal))
    scorer = WorldScorer(args.hidden)
    init, train_step, stats = make_reweight_trainer(scorer, args.lr, centred=not args.uncentred)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    sp = SelfPlay(env, policy, args.games)
    play = jax.jit(lambda k, o, s: sp.step(policy.params, k, o, s, sp.blueprint_actions(policy.params, o, s)))
    bp_actions = jax.jit(lambda o, s: sp.blueprint_actions(policy.params, o, s))
    key = jax.random.PRNGKey(args.seed)
    key, k0, k1 = jax.random.split(key, 3)
    obs, state = sp.reset(k1)
    for _ in range(int(np.random.default_rng(args.seed).integers(20, 60))):  # spread the games over turns
        key, k = jax.random.split(key)
        obs, state, _, _ = play(k, obs, state)

    def batch_at(key, obs, state):
        actor, _ = jax.vmap(lambda s: actor_and_seat(env, s))(state)
        a_bp = jnp.take_along_axis(bp_actions(obs, state), actor[:, None], 1)[:, 0]
        return collect(key, actor_obs(env, obs, actor), state), a_bp

    key, k = jax.random.split(key)
    batch, a_bp = batch_at(k, obs, state)
    ts = init(k0, jax.tree.map(lambda x: x[0], batch))
    t0, log, acc = time.time(), out / "train.jsonl", []
    for it in range(1, args.iters + 1):
        # held-out statistics on the fresh batch, before training on it
        acc.append({k: float(v) for k, v in stats(ts.params, batch, a_bp).items()})
        for _ in range(args.epochs):
            ts, _ = train_step(ts, batch)
        for _ in range(args.play):
            key, k = jax.random.split(key)
            obs, state, _, _ = play(k, obs, state)
        key, k = jax.random.split(key)
        batch, a_bp = batch_at(k, obs, state)
        if it % args.log_every == 0 or it == args.iters:
            rec = {"iter": it, "secs": round(time.time() - t0, 1),
                   **{k: float(np.mean([a[k] for a in acc])) for k in acc[0]}}
            acc = []
            print(json.dumps(rec), flush=True)
            with open(log, "a") as f:
                f.write(json.dumps(rec) + "\n")
            (out / "reweight.msgpack").write_bytes(serialization.to_bytes(ts.params))


def train(args):
    policy = Policy(args.blueprint)
    env = make_env(policy.cfg)  # as many players as the blueprint was trained for
    net, init, train_step = make_belief_trainer(env, policy, args.mode, K=args.K, lr=args.lr,
                                                hidden=tuple(args.hidden),
                                                decay_steps=args.iters if args.lr_decay else 0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    init_params = None
    if args.init:
        init_params = load_belief(env, args.init)[1]
    key = jax.random.PRNGKey(args.seed)
    key, k0, k1 = jax.random.split(key, 3)
    ts = init(k0, init_params)
    sp = SelfPlay(env, policy, args.games)
    obs, state = sp.reset(k1)
    play = jax.jit(lambda k, o, s: sp.step(policy.params, k, o, s, sp.blueprint_actions(policy.params, o, s)))
    bp_actions = jax.jit(lambda o, s: sp.blueprint_actions(policy.params, o, s))
    # spread the games over different turns before training
    for _ in range(int(np.random.default_rng(args.seed).integers(20, 60))):
        key, k = jax.random.split(key)
        obs, state, _, _ = play(k, obs, state)
    t0, log = time.time(), out / "train.jsonl"
    for it in range(1, args.iters + 1):
        key, k_train, k_play = jax.random.split(key, 3)
        ts, m = train_step(ts, k_train, obs, state, bp_actions(obs, state))
        obs, state, _, _ = play(k_play, obs, state)
        if it % args.log_every == 0 or it == args.iters:
            rec = {"iter": it, "secs": round(time.time() - t0, 1), **{k: float(v) for k, v in m.items()}}
            print(json.dumps(rec), flush=True)
            with open(log, "a") as f:
                f.write(json.dumps(rec) + "\n")
            (out / "belief.msgpack").write_bytes(serialization.to_bytes(ts.params))
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))


def evaluate(args):
    """Full games in which search picks the moves of one player per game (single-agent search, as in SPARTA): the
    player at seat g mod N in game g; every other player is the plain blueprint. With --all-search every player
    searches (the simulated partners still play the blueprint, so that breaks the search's assumption; use delta > 0).
    Games with the same --seed have the same deals in every mode, so scores can be compared game by game."""
    policy = Policy(args.blueprint)
    env = make_env(policy.cfg)  # as many players as the blueprint was trained for
    ev = Evaluator(env, policy)
    sp = SelfPlay(env, policy, args.games)
    hs, ncards = env.hand_size, env.num_colors * env.num_ranks
    G, N, noop = args.games, env.num_agents, int(env.num_moves) - 1
    mode = args.mode
    ff = load_belief(env, args.belief) if mode in MODES else None
    seq = load_seq_belief(env, args.belief) if mode == "seq" else None
    importance = mode in ("clue", "importance")
    # seat 0 moves first and the games advance in lockstep, so at most ceil(G / N) games have their searcher to move
    M = G if args.all_search else -(-G // N)
    seat_of_searcher = jnp.arange(G) % N

    def search_one(key, obs_a, state, a_bp, logits):
        actor, seat = actor_and_seat(env, state)
        legal = jnp.stack([env.get_legal_moves(state)[a] for a in env.agents])[actor] > 0
        if mode == "hand-oracle":  # knows its own hand (not the deck order): K reshuffled decks
            hands = jnp.broadcast_to(true_hand(env, state, seat), (args.K, hs))
            qhat, ok = ev.world_values(policy.params, key, state, seat, actor, hands).mean(0), jnp.array(True)
        else:
            hands, log_q, log_p, valid = sample_hands(env, key, state, seat, logits, args.K)
            q = ev.world_values(policy.params, key, state, seat, actor, hands)
            qhat, ok = combine(q, log_q, log_p, valid, importance)
        qhat = jnp.where(legal, qhat, -jnp.inf)
        best = jnp.argmax(qhat)
        return jnp.where(ok & (qhat[best] - qhat[a_bp] > args.delta), best, a_bp)

    def seq_step(carry, obs, resets):
        o = jnp.stack([obs[a] for a in env.agents], 1)  # [G, N, D]
        r = jnp.broadcast_to(resets[:, None], (G, N)).reshape(1, G * N)
        carry, logits = seq[0].apply(seq[1], carry, o.reshape(1, G * N, -1), r)
        return carry, logits[0].reshape(G, N, hs, ncards)

    @jax.jit
    def turn(key, obs, state, finished, fireworks, lives, deviations, carry, seq_logits):
        acts = sp.blueprint_actions(policy.params, obs, state)  # [G, N]
        actor, seat = jax.vmap(lambda s: actor_and_seat(env, s))(state)
        a_bp = jnp.take_along_axis(acts, actor[:, None], 1)[:, 0]
        overflow = jnp.array(0)
        if mode != "none":
            k_s, key = jax.random.split(key)
            obs_a = actor_obs(env, obs, actor)
            if ff is not None:
                logits = ff[0].apply(ff[1], obs_a)
            elif seq is not None:
                logits = jnp.take_along_axis(seq_logits, actor[:, None, None, None], 1)[:, 0]
            else:
                logits = jnp.zeros((G, hs, ncards))
            searching = ~finished & ((seat == seat_of_searcher) | args.all_search)
            idx = jnp.nonzero(searching, size=M, fill_value=G)[0]
            overflow = jnp.maximum(searching.sum() - M, 0)
            take = lambda x: jnp.take(x, idx, axis=0, mode="clip")
            xs = (jax.random.split(k_s, M), take(obs_a), jax.tree.map(take, state), take(a_bp), take(logits))
            chosen = a_bp.at[idx].set(batched_map(search_one, xs, args.K, args.worlds), mode="drop")
        else:
            chosen = a_bp
        deviations = deviations + ((chosen != a_bp) & ~finished)
        acts = jnp.where(jnp.arange(N)[None] == actor[:, None], chosen[:, None], noop)
        dict_acts = {a: acts[:, i] for i, a in enumerate(env.agents)}
        obs2, state2, _, done, _ = jax.vmap(env.step_env)(jax.random.split(key, G), state, dict_acts)
        d = done["__all__"]
        newly = d & ~finished
        fireworks = jnp.where(newly, state2.fireworks.sum((1, 2)), fireworks)
        lives = jnp.where(newly, state2.life_tokens.sum(-1), lives)
        keep = lambda n, o: jnp.where(finished.reshape((-1,) + (1,) * (n.ndim - 1)), o, n)
        obs2 = jax.tree.map(keep, obs2, obs)
        state2 = jax.tree.map(keep, state2, state)
        if seq is not None:
            carry, seq_logits = seq_step(carry, obs2, jnp.zeros(G, bool))
        return obs2, state2, finished | d, fireworks, lives, deviations, carry, seq_logits, overflow

    key = jax.random.PRNGKey(args.seed)
    key, k0 = jax.random.split(key)
    obs, state = sp.reset(k0)
    finished = jnp.zeros(G, bool)
    fireworks, lives, deviations = jnp.zeros(G), jnp.zeros(G), jnp.zeros(G)
    if seq is not None:
        carry, seq_logits = jax.jit(seq_step)(seq[0].initial_carry(G * N), obs, jnp.ones(G, bool))
    else:
        carry, seq_logits = jnp.zeros(()), jnp.zeros(())
    t0 = time.time()
    for _ in range(100):
        key, k = jax.random.split(key)
        obs, state, finished, fireworks, lives, deviations, carry, seq_logits, overflow = turn(
            k, obs, state, finished, fireworks, lives, deviations, carry, seq_logits)
        assert int(overflow) == 0, "more searching games than slots: the games are not in lockstep"
        if bool(finished.all()):
            break
    score = np.asarray(jnp.where(lives == 0, 0.0, fireworks))
    rec = {"blueprint": Path(args.blueprint).name, "players": N, "all_search": args.all_search,
           "mode": mode, "belief": args.belief, "K": args.K if mode != "none" else 0,
           "delta": args.delta if mode != "none" else None, "games": G, "seed": args.seed,
           "mean_score": float(score.mean()),
           "sem": float(score.std() / math.sqrt(G)), "perfect_rate": float((score == 25).mean()),
           "bomb_rate": float((score == 0).mean()), "strikes": float(np.asarray(3 - lives).mean()),
           "deviations_per_game": float(np.asarray(deviations).mean()), "unfinished": int((~finished).sum()),
           "secs": round(time.time() - t0, 1)}
    print(json.dumps(rec), flush=True)
    if args.results:
        with open(args.results, "a") as f:
            f.write(json.dumps({**rec, "scores": score.astype(int).tolist()}) + "\n")


def belief_nll(args):
    """How likely each belief finds the true own hand, on the same states (greedy blueprint self-play): mean
    -log q(true hand) over every agent at every turn, and over the acting agent only (what search uses)."""
    from hanabirl.belief_seq import labels
    from hanabirl.search import hand_log_prob_from
    policy = Policy(args.blueprint)
    env = make_env(policy.cfg)
    sp = SelfPlay(env, policy, args.games)
    hs, ncards, G, N = env.hand_size, env.num_colors * env.num_ranks, args.games, env.num_agents
    play = jax.jit(lambda k, o, s: sp.step(policy.params, k, o, s, sp.blueprint_actions(policy.params, o, s)))
    beliefs = {"clue": ("zero", None)}
    for spec in args.belief:
        name, path = spec.split("=")
        beliefs[name] = ("seq", load_seq_belief(env, path)) if (Path(path) / "seq_belief.msgpack").exists() \
            else ("ff", load_belief(env, path))
    carries = {n: b[1][0].initial_carry(G * N) for n, b in beliefs.items() if b[0] == "seq"}

    @jax.jit
    def score(obs, state, carries, resets):
        o = jnp.stack([obs[a] for a in env.agents], 1)  # [G, N, D]
        count, know, hand = jax.vmap(lambda s: labels(env, s))(state)
        actor, _ = jax.vmap(lambda s: actor_and_seat(env, s))(state)
        is_actor = jnp.arange(N)[None] == actor[:, None]  # [G, N]
        nll = lambda lg: jax.vmap(jax.vmap(hand_log_prob_from))(count, know, lg, hand)
        out, new = {}, {}
        for n, (kind, b) in beliefs.items():
            if kind == "zero":
                lg = jnp.zeros((G, N, hs, ncards))
            elif kind == "ff":
                lg = b[0].apply(b[1], o)
            else:
                r = jnp.broadcast_to(resets[:, None], (G, N)).reshape(1, G * N)
                new[n], lg = b[0].apply(b[1], carries[n], o.reshape(1, G * N, -1), r)
                lg = lg[0].reshape(G, N, hs, ncards)
            lq, _, ok = nll(lg)
            out[n] = (-jnp.where(ok, lq, 0.0).sum(), -jnp.where(ok & is_actor, lq, 0.0).sum(), ok.sum(),
                      (ok & is_actor).sum())
        return out, new

    key = jax.random.PRNGKey(args.seed)
    key, k0 = jax.random.split(key)
    obs, state = sp.reset(k0)
    resets = jnp.ones(G, bool)
    tot = {n: np.zeros(4) for n in beliefs}
    for step in range(args.steps):
        out, carries = score(obs, state, carries, resets)
        if step >= args.burn_in:
            for n, v in out.items():
                tot[n] += np.asarray([float(x) for x in v])
        key, k = jax.random.split(key)
        obs, state, _, resets = play(k, obs, state)
    for n, (s_all, s_act, n_all, n_act) in tot.items():
        rec = {"blueprint": Path(args.blueprint).name, "players": N, "belief": n, "path": dict(
            s.split("=") for s in args.belief).get(n), "nll_all": s_all / n_all, "nll_actor": s_act / n_act,
            "states_all": int(n_all), "states_actor": int(n_act)}
        print(json.dumps(rec), flush=True)
        if args.results:
            with open(args.results, "a") as f:
                f.write(json.dumps(rec) + "\n")


def decisions(args):
    """Decision quality on states from greedy blueprint self-play, scored in the true world (real hand and deck):
    gain = R(search's move) - R(blueprint's move) and regret = R(best move) - R(search's move), where R is the
    depth-limited value with the real cards. Much less noisy than game scores; the oracle searches the true world."""
    policy = Policy(args.blueprint)
    env = make_env(policy.cfg)  # as many players as the blueprint was trained for
    ev = Evaluator(env, policy)
    sp = SelfPlay(env, policy, args.games)
    hs, ncards = env.hand_size, env.num_colors * env.num_ranks
    samplers = [("clue", None, True)]
    reweights, seqs = [], []
    for spec in args.belief or []:
        mode, path = spec.split("=")
        if (Path(path) / "reweight.msgpack").exists():  # train-reweight directory, any label
            reweights.append((mode, path))
            continue
        if (Path(path) / "seq_belief.msgpack").exists():  # train-seq directory (recurrent belief), any label
            seqs.append((mode, *load_seq_belief(env, path)))
            continue
        samplers.append((mode, load_belief(env, path), mode == "importance"))
    play = jax.jit(lambda k, o, s: sp.step(policy.params, k, o, s, sp.blueprint_actions(policy.params, o, s)))

    deltas = jnp.asarray(args.deltas)

    def choose(qhat, legal, a_bp, ok=True):
        """The search's move for every threshold [nD]: argmax, unless it beats the blueprint's move by <= delta."""
        qhat = jnp.where(legal, qhat, -jnp.inf)
        best = jnp.argmax(qhat)
        return jnp.where(ok & (qhat[best] - qhat[a_bp] > deltas), best, a_bp)

    def make(belief, importance, K):
        def one(key, obs_a, state, a_bp):
            actor, seat = actor_and_seat(env, state)
            logits = belief[0].apply(belief[1], obs_a) if belief is not None else jnp.zeros((hs, ncards))
            hands, log_q, log_p, valid = sample_hands(env, key, state, seat, logits, K)
            q = ev.world_values(policy.params, key, state, seat, actor, hands)
            qhat, ok = combine(q, log_q, log_p, valid, importance)
            legal = jnp.stack([env.get_legal_moves(state)[a] for a in env.agents])[actor] > 0
            return choose(qhat, legal, a_bp, ok)
        return jax.jit(lambda *xs: batched_map(one, xs, K))

    def make_given(K):
        """Search with a belief whose logits [hs, C*R] are given per game (recurrent beliefs), plain average."""
        def one(key, obs_a, state, a_bp, logits):
            actor, seat = actor_and_seat(env, state)
            hands, log_q, log_p, valid = sample_hands(env, key, state, seat, logits, K)
            q = ev.world_values(policy.params, key, state, seat, actor, hands)
            qhat, ok = combine(q, log_q, log_p, valid, False)
            legal = jnp.stack([env.get_legal_moves(state)[a] for a in env.agents])[actor] > 0
            return choose(qhat, legal, a_bp, ok)
        return jax.jit(lambda *xs: batched_map(one, xs, K))

    def seq_stepper(net):
        """Advance a recurrent belief by one turn for every agent: carry [G*N], obs dict, resets [G] -> carry, logits
        [G, N, hs, C*R]."""
        def step(params, carry, obs, resets):
            o = jnp.stack([obs[a] for a in env.agents], 1)  # [G, N, D]
            G, N = o.shape[:2]
            r = jnp.broadcast_to(resets[:, None], (G, N)).reshape(1, G * N)
            carry, logits = net.apply(params, carry, o.reshape(1, G * N, -1), r)
            return carry, logits[0].reshape(G, N, hs, ncards)
        return jax.jit(step)

    def make_reweight(path, K):
        collect, scorer, params = load_reweight(env, policy, path, K)

        def fn(keys, obs_a, state, a_bp):
            batch = collect(keys[0], obs_a, state, truth=False)

            def one(item, b):
                qhat, _ = weighted_values(scorer, params, item)
                return choose(qhat, item["legal"], b, item["valid"].any())
            return jax.vmap(one)(batch, a_bp)
        return jax.jit(fn)

    def hand_oracle(K):
        """Knows its own hand (not the deck order): K reshuffled decks, plain average."""
        def one(key, obs_a, state, a_bp):
            actor, seat = actor_and_seat(env, state)
            hands = jnp.broadcast_to(true_hand(env, state, seat), (K, hs))
            q = ev.world_values(policy.params, key, state, seat, actor, hands).mean(0)
            legal = jnp.stack([env.get_legal_moves(state)[a] for a in env.agents])[actor] > 0
            return choose(q, legal, a_bp)
        return jax.jit(lambda *xs: batched_map(one, xs, K))

    def truth(key, state):
        actor, _ = actor_and_seat(env, state)
        r = ev.action_values(policy.params, key, state, actor)
        legal = jnp.stack([env.get_legal_moves(state)[a] for a in env.agents])[actor] > 0
        return jnp.where(legal, r, -jnp.inf)
    truth = jax.jit(jax.vmap(truth))
    fns = {(name, K): make(qp, imp, K) for name, qp, imp in samplers for K in args.Ks}
    fns.update({(name, K): make_reweight(path, K) for name, path in reweights for K in args.Ks})
    if args.hand_oracle:
        fns.update({("hand oracle", K): hand_oracle(K) for K in args.Ks})
    given = {K: make_given(K) for K in args.Ks} if seqs else {}
    seq_state = {name: [seq_stepper(net), params, net.initial_carry(args.games * env.num_agents), None]
                 for name, net, params in seqs}

    def advance_seqs(obs, resets):
        for v in seq_state.values():
            v[2], v[3] = v[0](v[1], v[2], obs, resets)

    key = jax.random.PRNGKey(args.seed)
    key, k0 = jax.random.split(key)
    obs, state = sp.reset(k0)
    advance_seqs(obs, jnp.ones(args.games, bool))
    stats = {(n, K, d): [] for n, K in list(fns) + [(n, K) for n in seq_state for K in args.Ks] for d in args.deltas}
    stats.update({("blueprint", 0, None): [], ("oracle", 0, None): []})
    for step in range(args.steps):
        key, k_play, k_eval = jax.random.split(key, 3)
        obs, state, _, done = play(k_play, obs, state)
        advance_seqs(obs, done)
        if step < 10:
            continue  # let the games spread over turns
        acts = sp.blueprint_actions(policy.params, obs, state)
        actor, _ = jax.vmap(lambda s: actor_and_seat(env, s))(state)
        a_bp = jnp.take_along_axis(acts, actor[:, None], 1)[:, 0]
        r = truth(jax.random.split(k_eval, args.games), state)  # [G, A]
        best = r.max(-1)
        r_bp = jnp.take_along_axis(r, a_bp[:, None], 1)[:, 0]
        stats[("blueprint", 0, None)].append(np.stack([np.zeros(args.games), np.asarray(best - r_bp), np.zeros(args.games)]))
        stats[("oracle", 0, None)].append(np.stack([np.asarray(best - r_bp), np.zeros(args.games),
                                              np.asarray(jnp.argmax(r, -1) != a_bp, np.float32)]))
        obs_a = actor_obs(env, obs, actor)
        calls = [((name, K), lambda keys, fn=fn: fn(keys, obs_a, state, a_bp)) for (name, K), fn in fns.items()]
        for name, v in seq_state.items():
            logits = jnp.take_along_axis(v[3], actor[:, None, None, None], 1)[:, 0]  # the actor's belief
            calls += [((name, K), lambda keys, K=K, logits=logits: given[K](keys, obs_a, state, a_bp, logits))
                      for K in args.Ks]
        for (name, K), call in calls:
            chs = call(jax.random.split(k_eval, args.games))  # [G, nD]
            for i, d in enumerate(args.deltas):
                ch = chs[:, i]
                r_ch = jnp.take_along_axis(r, ch[:, None], 1)[:, 0]
                stats[(name, K, d)].append(np.stack([np.asarray(r_ch - r_bp), np.asarray(best - r_ch),
                                                     np.asarray(ch != a_bp, np.float32)]))
    for (name, K, delta), v in stats.items():
        v = np.concatenate(v, 1)  # [3, n]
        rec = {"blueprint": Path(args.blueprint).name, "players": env.num_agents, "sampler": name, "K": K,
               "delta": delta,
               "decisions": v.shape[1], "gain": float(v[0].mean()), "gain_sem": float(v[0].std() / math.sqrt(v.shape[1])),
               "regret": float(v[1].mean()), "deviation_rate": float(v[2].mean())}
        print(json.dumps(rec), flush=True)
        if args.results:
            with open(args.results, "a") as f:
                f.write(json.dumps(rec) + "\n")


def move_type(env, a):
    """0 discard, 1 play, 2 colour clue, 3 rank clue (action ids: discards, plays, colour clues, rank clues, no-op)."""
    hs, n = env.hand_size, env.num_agents
    return jnp.where(a < hs, 0, jnp.where(a < 2 * hs, 1, jnp.where(a < 2 * hs + (n - 1) * env.num_colors, 2, 3)))


TYPES = ("discard", "play", "colour clue", "rank clue")


def ceiling(args):
    """How much any belief about the searcher's own hand could gain over the blueprint, at this search depth.

    On states from greedy blueprint self-play, every legal move is scored in the true world (real hand and real deck
    order): R(a). Then
      - hand oracle (K): searches K worlds with the TRUE hand and the undealt deck reshuffled, i.e. knows its own
        cards but not future draws: the best any belief over the own hand can do with K deck samples;
      - full oracle: argmax R, also knowing future draws (not reachable by any belief; an upper bound only).
    gain = R(choice) - R(blueprint move). Broken down by the type of the blueprint's move and of the chosen move."""
    policy = Policy(args.blueprint)
    env = make_env(policy.cfg)
    ev = Evaluator(env, policy)
    sp = SelfPlay(env, policy, args.games)
    play = jax.jit(lambda k, o, s: sp.step(policy.params, k, o, s, sp.blueprint_actions(policy.params, o, s)))

    def legal_of(state, actor):
        return jnp.stack([env.get_legal_moves(state)[a] for a in env.agents])[actor] > 0

    def pick(values, a_bp):
        """argmax, keeping the blueprint's move when it ties with the best (so deviations are real changes)."""
        best = jnp.argmax(values)
        return jnp.where(values[a_bp] >= values[best] - 1e-6, a_bp, best)

    @jax.jit
    def evaluate(key, state, a_bp):
        def one(k, st, b):
            actor, seat = actor_and_seat(env, st)
            legal = legal_of(st, actor)
            k_true, k_hand = jax.random.split(k)
            r = jnp.where(legal, ev.action_values(policy.params, k_true, st, actor), -jnp.inf)
            hands = jnp.broadcast_to(true_hand(env, st, seat), (max(args.Ks), env.hand_size))
            q = ev.world_values(policy.params, k_hand, st, seat, actor, hands)  # [Kmax, A], reshuffled decks
            choices = [pick(jnp.where(legal, q[:K].mean(0), -jnp.inf), b) for K in args.Ks]
            return r, pick(r, b), jnp.stack(choices)
        return jax.vmap(one)(jax.random.split(key, state.deck.shape[0]), state, a_bp)

    key = jax.random.PRNGKey(args.seed)
    key, k0 = jax.random.split(key)
    obs, state = sp.reset(k0)
    rows = []  # per decision: blueprint type, r_bp, r_best, argmax-R, per K (choice, r_choice)
    t0 = time.time()
    for step in range(args.steps):
        key, k_play, k_eval = jax.random.split(key, 3)
        if step >= 10 and (step - 10) % args.every == 0:
            acts = sp.blueprint_actions(policy.params, obs, state)
            actor, _ = jax.vmap(lambda s: actor_and_seat(env, s))(state)
            a_bp = jnp.take_along_axis(acts, actor[:, None], 1)[:, 0]
            r, best, ch = evaluate(k_eval, state, a_bp)
            take = lambda a: jnp.take_along_axis(r, a[:, None], 1)[:, 0]
            rows.append({"bp": np.asarray(a_bp), "r_bp": np.asarray(take(a_bp)), "best": np.asarray(best),
                         "r_best": np.asarray(r.max(-1)), "ch": np.asarray(ch),
                         "r_ch": np.asarray(jnp.take_along_axis(r, ch, 1))})
            print(f"step {step}: {sum(len(x['bp']) for x in rows)} decisions, {time.time() - t0:.0f}s", flush=True)
        obs, state, _, _ = play(k_play, obs, state)
    cat = {k: np.concatenate([x[k] for x in rows]) for k in rows[0]}
    n = len(cat["bp"])
    mt = lambda a: np.asarray(move_type(env, jnp.asarray(a)))
    bp_type = mt(cat["bp"])
    sem = lambda x: float(x.std() / math.sqrt(len(x)))

    def summary(name, K, choice, r_choice):
        g = r_choice - cat["r_bp"]
        rec = {"blueprint": Path(args.blueprint).name, "players": env.num_agents, "who": name, "K": K, "decisions": n,
               "gain": float(g.mean()), "gain_sem": sem(g), "deviation_rate": float((choice != cat["bp"]).mean()),
               "by_blueprint_move": {}, "deviations": {}}
        for t, tn in enumerate(TYPES):
            m = bp_type == t
            if m.any():
                rec["by_blueprint_move"][tn] = {"share": float(m.mean()), "gain": float(g[m].mean()),
                                                "deviation_rate": float((choice[m] != cat["bp"][m]).mean())}
        dev = choice != cat["bp"]
        ct = mt(choice)
        for t1, n1 in enumerate(TYPES):
            for t2, n2 in enumerate(TYPES):
                m = dev & (bp_type == t1) & (ct == t2)
                if m.sum() >= 1:
                    rec["deviations"][f"{n1} -> {n2}"] = {"share": float(m.mean()), "mean_gain": float(g[m].mean())}
        print(json.dumps(rec), flush=True)
        if args.results:
            with open(args.results, "a") as f:
                f.write(json.dumps(rec) + "\n")

    summary("full oracle", 0, cat["best"], cat["r_best"])
    for i, K in enumerate(args.Ks):
        summary("hand oracle", K, cat["ch"][:, i], cat["r_ch"][:, i])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--blueprint", required=True)
    t.add_argument("--mode", choices=MODES, required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--init", help="start from this belief directory (e.g. likelihood, for decision)")
    t.add_argument("--iters", type=int, default=5000)
    t.add_argument("--games", type=int, default=256)
    t.add_argument("--K", type=int, default=8)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--lr-decay", action="store_true", help="cosine decay of the learning rate to 0")
    t.add_argument("--hidden", type=int, nargs="+", default=[512, 512])
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--log-every", type=int, default=100)
    e = sub.add_parser("eval")
    e.add_argument("--blueprint", required=True)
    e.add_argument("--mode", choices=("none", "clue") + MODES + ("seq", "hand-oracle"), required=True,
                   help="seq: a train-seq belief; hand-oracle: the searcher knows its own hand (a ceiling)")
    e.add_argument("--belief")
    e.add_argument("--worlds", type=int, default=1024, help="sampled worlds evaluated at once (GPU memory)")
    e.add_argument("--K", type=int, default=16)
    e.add_argument("--delta", type=float, default=0.0, help="deviate from the blueprint only if Q gains more")
    e.add_argument("--all-search", action="store_true", help="every player searches (default: one per game)")
    e.add_argument("--games", type=int, default=1000)
    e.add_argument("--seed", type=int, default=1)
    e.add_argument("--results", help="append the result line to this file")
    dq = sub.add_parser("decisions")
    dq.add_argument("--blueprint", required=True)
    dq.add_argument("--belief", nargs="*", help="mode=directory, e.g. likelihood=outputs/q/likelihood")
    dq.add_argument("--Ks", type=int, nargs="+", default=[4, 16, 64])
    dq.add_argument("--delta", "--deltas", dest="deltas", type=float, nargs="+", default=[0.0],
                    help="deviate from the blueprint only if Q gains more; several thresholds share one search")
    dq.add_argument("--hand-oracle", action="store_true", help="also search with the true own hand (upper bound)")
    sq = sub.add_parser("train-seq", help="recurrent belief over the game history (hanabirl/belief_seq.py)")
    sq.add_argument("--blueprint", required=True)
    sq.add_argument("--out", required=True)
    sq.add_argument("--iters", type=int, default=20000)
    sq.add_argument("--games", type=int, default=256)
    sq.add_argument("--steps", type=int, default=32, help="turns per rollout (back-propagation length)")
    sq.add_argument("--hidden", type=int, default=512)
    sq.add_argument("--lr", type=float, default=3e-4)
    sq.add_argument("--lr-decay", action="store_true")
    sq.add_argument("--seed", type=int, default=0)
    sq.add_argument("--log-every", type=int, default=250)
    r = sub.add_parser("train-reweight", help="value-trained reweighting of sampled worlds (hanabirl/reweight.py)")
    r.add_argument("--blueprint", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--proposal", help="belief directory used as the proposal (default: clue-only, importance base)")
    r.add_argument("--K", type=int, default=16)
    r.add_argument("--hidden", type=int, default=256)
    r.add_argument("--iters", type=int, default=3000)
    r.add_argument("--games", type=int, default=256)
    r.add_argument("--epochs", type=int, default=4, help="gradient steps per batch of states")
    r.add_argument("--play", type=int, default=1, help="self-play turns between batches")
    r.add_argument("--lr", type=float, default=3e-4)
    r.add_argument("--uncentred", action="store_true", help="plain squared error (default: centred per state)")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--log-every", type=int, default=50)
    c = sub.add_parser("ceiling", help="gain over the blueprint from knowing the own hand (and the deck)")
    c.add_argument("--blueprint", required=True)
    c.add_argument("--Ks", type=int, nargs="+", default=[1, 4, 16])
    c.add_argument("--games", type=int, default=64)
    c.add_argument("--steps", type=int, default=90, help="self-play turns; decisions taken from turn 10 on")
    c.add_argument("--every", type=int, default=5, help="evaluate every N turns")
    c.add_argument("--seed", type=int, default=3)
    c.add_argument("--results")
    dq.add_argument("--games", type=int, default=256)
    dq.add_argument("--steps", type=int, default=60)
    dq.add_argument("--seed", type=int, default=2)
    dq.add_argument("--results")
    bn = sub.add_parser("belief-nll", help="-log q(true hand) of several beliefs on the same states")
    bn.add_argument("--blueprint", required=True)
    bn.add_argument("--belief", nargs="+", required=True, help="label=directory (belief.msgpack or seq_belief.msgpack)")
    bn.add_argument("--games", type=int, default=256)
    bn.add_argument("--steps", type=int, default=400)
    bn.add_argument("--burn-in", type=int, default=100, help="turns before measuring (games spread over turns)")
    bn.add_argument("--seed", type=int, default=5)
    bn.add_argument("--results")
    args = p.parse_args()
    {"train": train, "eval": evaluate, "decisions": decisions, "ceiling": ceiling,
     "train-reweight": train_reweight, "train-seq": train_seq,
     "belief-nll": belief_nll}[args.cmd](args)


if __name__ == "__main__":
    main()
