"""Cross-play: pair independently trained policies and measure how well they play together.

    python crossplay.py outputs/run_a outputs/run_b ... [--games 1000]

Every ordered pair (row agent in seat 0, column agent in seat 1) plays `--games` greedy 2-player games on the same
decks. The diagonal is self-play; off-diagonal scores show whether the conventions learned in self-play are shared
between runs. Prints score, bomb rate (all lives lost, scored 0) and strikes per game.
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import jaxmarl
from hanabirl.policy import Policy


def make_match(pa: Policy, pb: Policy, num_games: int, max_steps: int = 100):
    env = jaxmarl.make("hanabi", num_agents=2)
    agents = env.agents
    seats = [pa, pb]

    @jax.jit
    def match(params_a, params_b, key):
        params = [params_a, params_b]
        obs, state = jax.vmap(env.reset)(jax.random.split(key, num_games))

        def step(carry, _):
            obs, state, hs, first, finished, fireworks, lives = carry
            legal = jax.vmap(env.get_legal_moves)(state)
            actions, new_hs = {}, []
            for i, (pol, a) in enumerate(zip(seats, agents)):
                h, logits, _ = pol.model.apply(params[i], hs[i], obs[a][None], jnp.full((1, num_games), first),
                                               legal[a][None])
                new_hs.append(h)
                actions[a] = jnp.argmax(logits[0], -1)
            obs, nstate, _, done, _ = jax.vmap(env.step_env)(jax.random.split(key, num_games), state, actions)
            newly = done["__all__"] & ~finished
            fw = jnp.where(newly, nstate.fireworks.sum((1, 2)), fireworks)
            lv = jnp.where(newly, nstate.life_tokens.sum(-1), lives)
            # once a game is over, keep its final state (step_env does not reset)
            state = jax.tree.map(lambda n, o: jnp.where(finished.reshape((-1,) + (1,) * (n.ndim - 1)), o, n),
                                 nstate, state)
            return (obs, state, tuple(new_hs), jnp.array(False), finished | done["__all__"], fw, lv), None

        init = (obs, state, (pa.model.initial_carry(num_games), pb.model.initial_carry(num_games)), jnp.array(True),
                jnp.zeros(num_games, bool), jnp.zeros(num_games), jnp.zeros(num_games))
        (_, _, _, _, finished, fireworks, lives), _ = jax.lax.scan(step, init, None, max_steps)
        score = jnp.where(lives == 0, 0.0, fireworks)
        return score, 3 - lives, finished

    return match


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--games", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    policies = [Policy(r) for r in args.runs]
    names = [Path(r).name for r in args.runs]
    key = jax.random.PRNGKey(args.seed)
    n = len(policies)
    score = np.zeros((n, n))
    rows = []
    for i in range(n):
        for j in range(n):
            s, strikes, fin = make_match(policies[i], policies[j], args.games)(policies[i].params,
                                                                              policies[j].params, key)
            s, strikes = np.asarray(s), np.asarray(strikes)
            assert bool(np.asarray(fin).all()), "some games did not finish"
            score[i, j] = s.mean()
            rows.append((names[i], names[j], s.mean(), s.std() / np.sqrt(len(s)), (s == 0).mean(),
                         strikes.mean(), (s == 25).mean()))

    print(f"{'seat 0':>16} {'seat 1':>16}  score   sem   bomb  strikes  perfect")
    for r in rows:
        print(f"{r[0]:>16} {r[1]:>16}  {r[2]:5.2f}  {r[3]:4.2f}  {r[4]:4.2f}  {r[5]:6.2f}  {r[6]:6.2f}")
    w = max(len(x) for x in names)
    print("\nmean score (row = seat 0, column = seat 1)")
    print(" " * w + "".join(f"{x[-w:]:>{w + 2}}" for x in names))
    for i in range(n):
        print(f"{names[i]:>{w}}" + "".join(f"{score[i, j]:>{w + 2}.2f}" for j in range(n)))
    self_play = np.diag(score).mean()
    cross = score[~np.eye(n, dtype=bool)].mean() if n > 1 else float("nan")
    print(f"\nself-play mean {self_play:.2f}, cross-play mean {cross:.2f}")


if __name__ == "__main__":
    main()
