"""Independent PPO (IPPO) self-play for Hanabi on JaxMARL, with a single network shared by all seats.

The whole rollout + update loop is jitted; training is run in chunks of `updates_per_chunk` PPO updates so the
caller can log and checkpoint between chunks.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, NamedTuple, Tuple

import jax
import jax.numpy as jnp
import jaxmarl
import optax
from flax.training.train_state import TrainState
from jaxmarl.wrappers.baselines import LogWrapper

from hanabirl.networks import ActorCritic


@dataclass
class Config:
    num_agents: int = 2
    num_envs: int = 1024
    num_steps: int = 128
    total_timesteps: int = 1_000_000_000
    updates_per_chunk: int = 50
    lr: float = 5e-4
    anneal_lr: bool = True
    update_epochs: int = 4
    num_minibatches: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden_sizes: Tuple[int, ...] = field(default=(512, 512))
    seed: int = 0

    @property
    def num_updates(self) -> int:
        return self.total_timesteps // (self.num_steps * self.num_envs)

    def to_dict(self) -> dict:
        return asdict(self)


class Transition(NamedTuple):
    obs: jnp.ndarray
    legal: jnp.ndarray
    active: jnp.ndarray  # 1 if this seat was the one acting (its only legal move is not the forced no-op)
    action: jnp.ndarray
    log_prob: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    done: jnp.ndarray
    ep_return: jnp.ndarray
    ep_finished: jnp.ndarray


class RunnerState(NamedTuple):
    train_state: TrainState
    env_state: Any
    obs: jnp.ndarray  # [num_agents * num_envs, obs_dim]
    key: jnp.ndarray
    update: jnp.ndarray


def make_env(cfg: Config):
    return jaxmarl.make("hanabi", num_agents=cfg.num_agents)


def _batchify(x: dict, agents) -> jnp.ndarray:
    """{agent: [E, ...]} -> [A * E, ...] (agent-major)."""
    x = jnp.stack([x[a] for a in agents])
    return x.reshape((-1,) + x.shape[2:])


def _unbatchify(x: jnp.ndarray, agents, num_envs: int) -> dict:
    x = x.reshape((len(agents), num_envs) + x.shape[1:])
    return {a: x[i] for i, a in enumerate(agents)}


def make_network(cfg: Config, env) -> ActorCritic:
    return ActorCritic(num_actions=int(env.num_moves), hidden_sizes=tuple(cfg.hidden_sizes))


def make_train(cfg: Config):
    """Returns (init_fn, train_chunk_fn). init_fn(key) -> RunnerState; train_chunk_fn(RunnerState) -> (RunnerState, metrics)."""
    base_env = make_env(cfg)
    env = LogWrapper(base_env)
    agents = base_env.agents
    num_actions = int(base_env.num_moves)
    noop = num_actions - 1
    batch_size = cfg.num_steps * cfg.num_envs * cfg.num_agents
    assert batch_size % cfg.num_minibatches == 0
    minibatch_size = batch_size // cfg.num_minibatches
    network = make_network(cfg, base_env)

    def lr_schedule(count):
        frac = 1.0 - (count // (cfg.num_minibatches * cfg.update_epochs)) / max(cfg.num_updates, 1)
        return cfg.lr * jnp.maximum(frac, 0.0)

    def legal_moves(env_state):
        return _batchify(jax.vmap(base_env.get_legal_moves)(env_state.env_state), agents).astype(jnp.float32)

    def reset_envs(key):
        obs, env_state = jax.vmap(env.reset)(jax.random.split(key, cfg.num_envs))
        return _batchify(obs, agents), env_state

    def init(key) -> RunnerState:
        key, k_net, k_env = jax.random.split(key, 3)
        dummy_obs = jnp.zeros((1, base_env.obs_size))
        dummy_legal = jnp.ones((1, num_actions))
        params = network.init(k_net, dummy_obs, dummy_legal)
        tx = optax.chain(
            optax.clip_by_global_norm(cfg.max_grad_norm),
            optax.adam(lr_schedule if cfg.anneal_lr else cfg.lr, eps=1e-5),
        )
        train_state = TrainState.create(apply_fn=network.apply, params=params, tx=tx)
        obs, env_state = reset_envs(k_env)
        return RunnerState(train_state, env_state, obs, key, jnp.array(0, dtype=jnp.int32))

    def env_step(carry, _):
        train_state, env_state, obs, key = carry
        key, k_act, k_step = jax.random.split(key, 3)
        legal = legal_moves(env_state)
        logits, value = network.apply(train_state.params, obs, legal)
        action = jax.random.categorical(k_act, logits)
        log_prob = jnp.take_along_axis(jax.nn.log_softmax(logits), action[:, None], axis=-1)[:, 0]

        next_obs, env_state, reward, done, info = jax.vmap(env.step)(
            jax.random.split(k_step, cfg.num_envs), env_state, _unbatchify(action, agents, cfg.num_envs)
        )
        transition = Transition(
            obs=obs,
            legal=legal,
            active=1.0 - legal[:, noop],
            action=action,
            log_prob=log_prob,
            value=value,
            reward=_batchify(reward, agents),
            done=_batchify({a: done[a] for a in agents}, agents).astype(jnp.float32),
            ep_return=info["returned_episode_returns"].T.reshape(-1),  # [E, A] -> agent-major [A * E]
            ep_finished=info["returned_episode"].T.reshape(-1).astype(jnp.float32),
        )
        return (train_state, env_state, _batchify(next_obs, agents), key), transition

    def gae(traj: Transition, last_value):
        def step(carry, t):
            next_adv, next_value = carry
            delta = t.reward + cfg.gamma * next_value * (1 - t.done) - t.value
            adv = delta + cfg.gamma * cfg.gae_lambda * (1 - t.done) * next_adv
            return (adv, t.value), adv

        _, adv = jax.lax.scan(step, (jnp.zeros_like(last_value), last_value), traj, reverse=True)
        return adv, adv + traj.value

    def loss_fn(params, mb: Transition, adv, targets):
        logits, value = network.apply(params, mb.obs, mb.legal)
        log_probs = jax.nn.log_softmax(logits)
        log_prob = jnp.take_along_axis(log_probs, mb.action[:, None], axis=-1)[:, 0]

        v_clipped = mb.value + jnp.clip(value - mb.value, -cfg.clip_eps, cfg.clip_eps)
        v_loss = 0.5 * jnp.maximum((value - targets) ** 2, (v_clipped - targets) ** 2).mean()

        # Policy terms only over the seats that actually chose a move.
        w = mb.active
        n = jnp.maximum(w.sum(), 1.0)
        adv_mean = (adv * w).sum() / n
        adv_std = jnp.sqrt((((adv - adv_mean) ** 2) * w).sum() / n)
        adv_n = (adv - adv_mean) / (adv_std + 1e-8)
        ratio = jnp.exp(log_prob - mb.log_prob)
        pg = -jnp.minimum(ratio * adv_n, jnp.clip(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv_n)
        pg_loss = (pg * w).sum() / n
        probs = jnp.exp(log_probs)
        entropy = -(jnp.where(mb.legal > 0, probs * log_probs, 0.0).sum(-1) * w).sum() / n
        approx_kl = (((ratio - 1) - (log_prob - mb.log_prob)) * w).sum() / n

        total = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * entropy
        return total, (pg_loss, v_loss, entropy, approx_kl)

    def update_step(runner: RunnerState, _):
        (train_state, env_state, obs, key), traj = jax.lax.scan(
            env_step, (runner.train_state, runner.env_state, runner.obs, runner.key), None, cfg.num_steps
        )
        _, last_value = network.apply(train_state.params, obs, legal_moves(env_state))
        adv, targets = gae(traj, last_value)

        def epoch(carry, _):
            train_state, key = carry
            key, k_perm = jax.random.split(key)
            perm = jax.random.permutation(k_perm, batch_size)
            flat = jax.tree.map(lambda x: x.reshape((batch_size,) + x.shape[2:]), (traj, adv, targets))
            mbs = jax.tree.map(
                lambda x: jnp.take(x, perm, axis=0).reshape((cfg.num_minibatches, minibatch_size) + x.shape[1:]),
                flat,
            )

            def minibatch(ts, mb):
                t, a, tg = mb
                (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(ts.params, t, a, tg)
                return ts.apply_gradients(grads=grads), (loss, *aux)

            train_state, losses = jax.lax.scan(minibatch, train_state, mbs)
            return (train_state, key), losses

        (train_state, key), losses = jax.lax.scan(epoch, (train_state, key), None, cfg.update_epochs)
        losses = jax.tree.map(jnp.mean, losses)
        n_eps = traj.ep_finished.sum()
        metrics = {
            "episode_return": jnp.where(n_eps > 0, (traj.ep_return * traj.ep_finished).sum() / jnp.maximum(n_eps, 1), jnp.nan),
            "episodes": n_eps / cfg.num_agents,
            "loss": losses[0],
            "pg_loss": losses[1],
            "v_loss": losses[2],
            "entropy": losses[3],
            "approx_kl": losses[4],
        }
        return RunnerState(train_state, env_state, obs, key, runner.update + 1), metrics

    @jax.jit
    def train_chunk(runner: RunnerState):
        return jax.lax.scan(update_step, runner, None, cfg.updates_per_chunk)

    return init, train_chunk


def make_evaluate(cfg: Config, num_games: int = 1000, max_steps: int = 120, greedy: bool = True):
    """Returns a jitted fn(params, key) -> per-game scores [num_games] (one full game per env)."""
    base_env = make_env(cfg)
    agents = base_env.agents
    network = make_network(cfg, base_env)

    @jax.jit
    def evaluate(params, key):
        key, k_reset = jax.random.split(key)
        obs, state = jax.vmap(base_env.reset)(jax.random.split(k_reset, num_games))

        def step(carry, _):
            obs, state, key, score, finished = carry
            key, k_act, k_step = jax.random.split(key, 3)
            legal = _batchify(jax.vmap(base_env.get_legal_moves)(state), agents)
            logits, _ = network.apply(params, _batchify(obs, agents), legal)
            action = jnp.argmax(logits, -1) if greedy else jax.random.categorical(k_act, logits)
            obs, state, reward, done, _ = jax.vmap(base_env.step)(
                jax.random.split(k_step, num_games), state, _unbatchify(action, agents, num_games)
            )
            score = score + reward["__all__"] * (1 - finished)
            finished = jnp.maximum(finished, done["__all__"].astype(jnp.float32))
            return (obs, state, key, score, finished), None

        init = (obs, state, key, jnp.zeros(num_games), jnp.zeros(num_games))
        (_, _, _, score, finished), _ = jax.lax.scan(step, init, None, max_steps)
        return score, finished

    return evaluate
