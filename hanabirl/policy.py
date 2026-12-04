"""Load a trained policy from a run directory (config.json + checkpoint.msgpack written by train.py)."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from hanabirl.ippo import Config, make_env, make_network


class Policy:
    def __init__(self, run_dir: str | Path, greedy: bool = True, seed: int = 0):
        run_dir = Path(run_dir)
        raw = json.loads((run_dir / "config.json").read_text())
        raw["hidden_sizes"] = tuple(raw["hidden_sizes"])
        self.cfg = Config(**raw)
        env = make_env(self.cfg)
        self.network = make_network(self.cfg, env)
        template = self.network.init(jax.random.PRNGKey(0), jnp.zeros((1, env.obs_size)),
                                     jnp.ones((1, int(env.num_moves))))
        saved = serialization.msgpack_restore((run_dir / "checkpoint.msgpack").read_bytes())
        self.params = serialization.from_state_dict(template, saved["params"])
        self.update = int(saved["update"])
        self.greedy = greedy
        self.key = jax.random.PRNGKey(seed)
        self._apply = jax.jit(self.network.apply)

    def probabilities(self, obs: np.ndarray, legal: np.ndarray) -> np.ndarray:
        logits, _ = self._apply(self.params, jnp.asarray(obs)[None], jnp.asarray(legal)[None])
        return np.asarray(jax.nn.softmax(logits[0]))

    def act(self, obs: np.ndarray, legal: np.ndarray) -> int:
        logits, _ = self._apply(self.params, jnp.asarray(obs)[None], jnp.asarray(legal)[None])
        if self.greedy:
            return int(jnp.argmax(logits[0]))
        self.key, k = jax.random.split(self.key)
        return int(jax.random.categorical(k, logits[0]))
