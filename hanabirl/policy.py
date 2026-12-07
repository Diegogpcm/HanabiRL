"""Load a trained policy from a run directory (config.json + checkpoint.msgpack written by train.py).

The policy is stepped once per game turn for its seat, on every turn (also the partner's), like in training, so a
recurrent network keeps its memory of the game:

    state = policy.initial_state()
    state, probs = policy.step(state, obs, legal, first=True)   # after the deal
    ...
    state, probs = policy.step(state, obs, legal)               # after each turn
    action = policy.choose(probs)                               # when it is our turn
"""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from hanabirl.ippo import Config, make_env, make_network


class Policy:
    def __init__(self, run_dir: str | Path, greedy: bool = True, seed: int = 0):
        """run_dir: a run directory (its latest checkpoint) or one of its snapshots, <run>/snapshots/<steps>.msgpack."""
        run_dir = Path(run_dir)
        ckpt = run_dir / "checkpoint.msgpack"
        if run_dir.suffix == ".msgpack":
            ckpt, run_dir = run_dir, run_dir.parent.parent if run_dir.parent.name == "snapshots" else run_dir.parent
        raw = json.loads((run_dir / "config.json").read_text())
        raw["hidden_sizes"] = tuple(raw["hidden_sizes"])
        self.cfg = Config(**raw)
        env = make_env(self.cfg)
        self.model = make_network(self.cfg, env)
        template = self.model.init(jax.random.PRNGKey(0))
        saved = serialization.msgpack_restore(ckpt.read_bytes())
        self.params = serialization.from_state_dict(template, saved["params"])
        self.update = int(saved["update"])
        self.greedy = greedy
        self.key = jax.random.PRNGKey(seed)

        def _step(params, carry, obs, legal, first):
            carry, logits, _ = self.model.apply(params, carry, obs[None, None], jnp.full((1, 1), first),
                                                legal[None, None])
            return carry, jax.nn.softmax(logits[0, 0])

        self._step = jax.jit(_step)

    def initial_state(self):
        return self.model.initial_carry(1)

    def step(self, state, obs: np.ndarray, legal: np.ndarray, first: bool = False):
        state, probs = self._step(self.params, state, jnp.asarray(obs, jnp.float32), jnp.asarray(legal, jnp.float32),
                                  jnp.asarray(first))
        return state, np.asarray(probs)

    def choose(self, probs: np.ndarray) -> int:
        if self.greedy:
            return int(np.argmax(probs))
        self.key, k = jax.random.split(self.key)
        return int(jax.random.choice(k, len(probs), p=jnp.asarray(probs)))
