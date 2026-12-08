"""Independent PPO (IPPO) self-play for Hanabi on JaxMARL, with a single network shared by all seats.

Three networks: `mlp` (feed-forward), `lstm` (recurrent) and `transformer` (causal attention over a sliding window of
past steps, carried like a recurrent state). All are used through one sequence interface,
`SeqModel.apply(params, carry, obs [T, B, D], resets [T, B], legal [T, B, A]) -> carry, logits, value`; for the
MLP the carry is a dummy and the time axis is just flattened.

With `other_play` (Hu et al. 2020), every seat sees the game through its own random colour permutation, drawn anew
each episode (hanabirl/symmetry.py), so the policy cannot rely on arbitrary colour conventions shared with itself.
Off by default: it uses domain knowledge (that colours are interchangeable) and is kept as a baseline to compare with.

With `obl` (off-belief learning level 1, Hu et al. 2021; hanabirl/obl.py), the games are still played by the
current policy in both seats, but a move's advantage and value target come from a fictitious branch: the actor's
hand is redrawn from public knowledge, the move is made, the partner answers with the current policy, and the value
is read at the actor's next turn (r_t + g r_t+1 + g^2 V). Moves are therefore judged as if the partner's past moves
carried no conventions. Feed-forward network only for now.

Every seat runs its network on every env step (also when it can only no-op), so the LSTM sees the partner's moves.
For the LSTM, PPO minibatches are whole env columns (full 128-step sequences, replayed from the rollout's initial
hidden state); for the MLP they are random sets of transitions.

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

from hanabirl.networks import ActorCritic, ActorCriticLSTM, ActorCriticTransformer, WindowedTransformer
from hanabirl.obl import resample_hand
from hanabirl.symmetry import ColourSymmetry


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
    network: str = "mlp"  # mlp | lstm | transformer (lstm: embed = hidden_sizes[0], LSTM and heads = hidden_sizes[-1];
    #                       transformer: width = hidden_sizes[-1])
    lstm_layers: int = 1  # lstm: stacked LSTM layers
    tf_layers: int = 2  # transformer: blocks
    tf_heads: int = 4  # transformer: attention heads
    tf_window: int = 32  # transformer: past steps each step attends to (both seats step every turn)
    other_play: bool = False  # each seat sees a random colour permutation per episode
    obl: bool = False  # off-belief learning, level 1 (feed-forward network only)

    def __post_init__(self):
        assert self.network in ("mlp", "lstm", "transformer"), self.network
        assert not self.obl or (self.network == "mlp" and not self.other_play), "obl: mlp and no other_play for now"

    @property
    def num_updates(self) -> int:
        return self.total_timesteps // (self.num_steps * self.num_envs)

    def to_dict(self) -> dict:
        return asdict(self)


class Transition(NamedTuple):
    obs: jnp.ndarray
    legal: jnp.ndarray
    reset: jnp.ndarray  # 1 if obs is the first of a new episode (recurrent state starts from zero)
    active: jnp.ndarray  # 1 if this seat was the one acting (its only legal move is not the forced no-op)
    action: jnp.ndarray
    log_prob: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    done: jnp.ndarray
    ep_return: jnp.ndarray
    ep_finished: jnp.ndarray
    obl_target: jnp.ndarray  # OBL value target for the acting seat (0 elsewhere, and without obl)
    obl_ok: jnp.ndarray  # 1 if the fictitious hand was drawn (not the true-hand fallback)


class RunnerState(NamedTuple):
    train_state: TrainState
    env_state: Any
    obs: jnp.ndarray  # [num_agents * num_envs, obs_dim]
    reset: jnp.ndarray  # [num_agents * num_envs]
    carry: Any  # recurrent state, batch [num_agents * num_envs]
    key: jnp.ndarray
    update: jnp.ndarray
    sigma_inv: jnp.ndarray  # [num_agents * num_envs, num_colors] colour permutation of each seat's view (Other-Play)


def make_env(cfg: Config):
    return jaxmarl.make("hanabi", num_agents=cfg.num_agents)


def _batchify(x: dict, agents) -> jnp.ndarray:
    """{agent: [E, ...]} -> [A * E, ...] (agent-major)."""
    x = jnp.stack([x[a] for a in agents])
    return x.reshape((-1,) + x.shape[2:])


def _unbatchify(x: jnp.ndarray, agents, num_envs: int) -> dict:
    x = x.reshape((len(agents), num_envs) + x.shape[1:])
    return {a: x[i] for i, a in enumerate(agents)}


class SeqModel:
    """Uniform sequence interface over the feed-forward and recurrent networks."""

    def __init__(self, cfg: Config, env):
        self.recurrent = cfg.network in ("lstm", "transformer")
        self.transformer = cfg.network == "transformer"
        self.num_actions = int(env.num_moves)
        self.obs_size = env.obs_size
        sizes = tuple(cfg.hidden_sizes)
        if self.transformer:
            self.net = ActorCriticTransformer(self.num_actions, d_model=sizes[-1], num_layers=cfg.tf_layers,
                                              num_heads=cfg.tf_heads, window=cfg.tf_window)
            self.carry_shape = (sizes[-1], cfg.tf_layers, cfg.tf_window)
        elif self.recurrent:
            self.net = ActorCriticLSTM(self.num_actions, embed_size=sizes[0], lstm_size=sizes[-1],
                                       lstm_layers=cfg.lstm_layers)
            self.carry_size = sizes[-1]
            self.lstm_layers = cfg.lstm_layers
        else:
            self.net = ActorCritic(num_actions=self.num_actions, hidden_sizes=sizes)
            self.carry_size = 0

    def initial_carry(self, batch: int):
        if self.transformer:
            d, layers, window = self.carry_shape
            return WindowedTransformer.initialize_carry(batch, d, layers, window)
        if self.recurrent:
            one = lambda: (jnp.zeros((batch, self.carry_size)), jnp.zeros((batch, self.carry_size)))
            return one() if self.lstm_layers == 1 else tuple(one() for _ in range(self.lstm_layers))
        return jnp.zeros((batch, 0))

    def init(self, key):
        obs = jnp.zeros((1, 1, self.obs_size))
        legal = jnp.ones((1, 1, self.num_actions))
        if self.recurrent:
            return self.net.init(key, self.initial_carry(1), obs, jnp.ones((1, 1), dtype=bool), legal)
        return self.net.init(key, obs[0], legal[0])

    def apply(self, params, carry, obs, resets, legal):
        if self.recurrent:
            return self.net.apply(params, carry, obs, resets.astype(bool), legal)
        lead = obs.shape[:2]
        logits, value = self.net.apply(params, obs.reshape((-1,) + obs.shape[2:]),
                                       legal.reshape((-1,) + legal.shape[2:]))
        return carry, logits.reshape(lead + logits.shape[1:]), value.reshape(lead)


def make_network(cfg: Config, env) -> SeqModel:
    return SeqModel(cfg, env)


def make_train(cfg: Config):
    """Returns (init_fn, train_chunk_fn). init_fn(key) -> RunnerState; train_chunk_fn(RunnerState) -> (RunnerState, metrics)."""
    base_env = make_env(cfg)
    env = LogWrapper(base_env)
    agents = base_env.agents
    num_actions = int(base_env.num_moves)
    noop = num_actions - 1
    num_columns = cfg.num_envs * cfg.num_agents
    batch_size = cfg.num_steps * num_columns
    assert batch_size % cfg.num_minibatches == 0 and num_columns % cfg.num_minibatches == 0
    minibatch_size = batch_size // cfg.num_minibatches
    model = make_network(cfg, base_env)
    sym = ColourSymmetry(base_env)
    num_colors = base_env.num_colors

    def draw_perms(key, n):
        if not cfg.other_play:
            return jnp.tile(jnp.arange(num_colors), (n, 1))
        return jax.vmap(lambda k: jax.random.permutation(k, num_colors))(jax.random.split(key, n))

    def view(obs, legal, sigma_inv):
        """Real-frame obs [B, D] and legal [B, A] -> each seat's (colour-permuted) view."""
        if not cfg.other_play:
            return obs, legal
        return (jnp.take_along_axis(obs, sym.obs_index(sigma_inv), axis=-1),
                jnp.take_along_axis(legal, sym.action_index(sigma_inv), axis=-1))

    def real_action(action, sigma_inv):
        if not cfg.other_play:
            return action
        return jnp.take_along_axis(sym.action_index(sigma_inv), action[:, None], axis=-1)[:, 0]

    def obl_targets(params, states, actions, active, key):
        """Fictitious-branch targets r_t + g r_t+1 + ... + g^N V(actor's next turn), per column [A * E]."""
        E = cfg.num_envs
        k_res, k_step, key = jax.random.split(key, 3)
        fict, ok = jax.vmap(lambda k, st: resample_hand(base_env, k, st))(jax.random.split(k_res, E), states)
        obs, st, r, d, _ = jax.vmap(base_env.step_env)(jax.random.split(k_step, E), fict, actions)
        ret, alive, disc = r["__all__"], 1.0 - d["__all__"], cfg.gamma
        nocarry = model.initial_carry(num_columns)
        noreset = jnp.zeros((1, num_columns))
        for _ in range(cfg.num_agents - 1):  # the partners answer with the current policy
            key, k_act, k_step = jax.random.split(key, 3)
            legal = _batchify(jax.vmap(base_env.get_legal_moves)(st), agents).astype(jnp.float32)
            _, logits, _ = model.apply(params, nocarry, _batchify(obs, agents)[None], noreset, legal[None])
            a = jax.random.categorical(k_act, logits[0])
            obs, st, r, d, _ = jax.vmap(base_env.step_env)(jax.random.split(k_step, E), st,
                                                           _unbatchify(a, agents, E))
            ret = ret + alive * disc * r["__all__"]
            alive = alive * (1.0 - d["__all__"])
            disc = disc * cfg.gamma
        legal = _batchify(jax.vmap(base_env.get_legal_moves)(st), agents).astype(jnp.float32)
        _, _, value = model.apply(params, nocarry, _batchify(obs, agents)[None], noreset, legal[None])
        actor = jnp.argmax(active.reshape(cfg.num_agents, E), axis=0)  # [E]
        v_next = value[0].reshape(cfg.num_agents, E)[actor, jnp.arange(E)]
        y = ret + alive * disc * v_next
        cols = jax.nn.one_hot(actor, cfg.num_agents).T  # [A, E]
        return (cols * y[None]).reshape(-1), jnp.tile(ok.astype(jnp.float32), cfg.num_agents)

    def lr_schedule(count):
        frac = 1.0 - (count // (cfg.num_minibatches * cfg.update_epochs)) / max(cfg.num_updates, 1)
        return cfg.lr * jnp.maximum(frac, 0.0)

    def legal_moves(env_state):
        return _batchify(jax.vmap(base_env.get_legal_moves)(env_state.env_state), agents).astype(jnp.float32)

    def reset_envs(key):
        obs, env_state = jax.vmap(env.reset)(jax.random.split(key, cfg.num_envs))
        return _batchify(obs, agents), env_state

    def init(key) -> RunnerState:
        key, k_net, k_env, k_perm = jax.random.split(key, 4)
        params = model.init(k_net)
        tx = optax.chain(
            optax.clip_by_global_norm(cfg.max_grad_norm),
            optax.adam(lr_schedule if cfg.anneal_lr else cfg.lr, eps=1e-5),
        )
        train_state = TrainState.create(apply_fn=model.net.apply, params=params, tx=tx)
        obs, env_state = reset_envs(k_env)
        return RunnerState(train_state, env_state, obs, jnp.ones(num_columns), model.initial_carry(num_columns),
                           key, jnp.array(0, dtype=jnp.int32), draw_perms(k_perm, num_columns))

    def env_step(carry, _):
        train_state, env_state, obs, reset, hstate, key, sigma_inv = carry
        key, k_act, k_step, k_perm, k_obl = jax.random.split(key, 5)
        obs, legal = view(obs, legal_moves(env_state), sigma_inv)
        hstate, logits, value = model.apply(train_state.params, hstate, obs[None], reset[None], legal[None])
        logits, value = logits[0], value[0]
        action = jax.random.categorical(k_act, logits)
        log_prob = jnp.take_along_axis(jax.nn.log_softmax(logits), action[:, None], axis=-1)[:, 0]

        env_actions = _unbatchify(real_action(action, sigma_inv), agents, cfg.num_envs)
        if cfg.obl:
            obl_target, obl_ok = obl_targets(train_state.params, env_state.env_state, env_actions,
                                             1.0 - legal[:, noop], k_obl)
        else:
            obl_target = obl_ok = jnp.zeros(num_columns)
        next_obs, env_state, reward, done, info = jax.vmap(env.step)(
            jax.random.split(k_step, cfg.num_envs), env_state, env_actions
        )
        done = _batchify({a: done[a] for a in agents}, agents).astype(jnp.float32)
        if cfg.other_play:  # a new episode gets new permutations
            sigma_inv = jnp.where(done[:, None] > 0, draw_perms(k_perm, num_columns), sigma_inv)
        transition = Transition(
            obs=obs,
            legal=legal,
            reset=reset,
            active=1.0 - legal[:, noop],
            action=action,
            log_prob=log_prob,
            value=value,
            reward=_batchify(reward, agents),
            done=done,
            ep_return=info["returned_episode_returns"].T.reshape(-1),  # [E, A] -> agent-major [A * E]
            ep_finished=info["returned_episode"].T.reshape(-1).astype(jnp.float32),
            obl_target=obl_target,
            obl_ok=obl_ok,
        )
        return (train_state, env_state, _batchify(next_obs, agents), done, hstate, key, sigma_inv), transition

    def gae(traj: Transition, last_value):
        def step(carry, t):
            next_adv, next_value = carry
            delta = t.reward + cfg.gamma * next_value * (1 - t.done) - t.value
            adv = delta + cfg.gamma * cfg.gae_lambda * (1 - t.done) * next_adv
            return (adv, t.value), adv

        _, adv = jax.lax.scan(step, (jnp.zeros_like(last_value), last_value), traj, reverse=True)
        return adv, adv + traj.value

    def loss_fn(params, carry0, mb: Transition, adv, targets):
        """mb fields are [T, b, ...] (T = 1 for the MLP's random minibatches)."""
        _, logits, value = model.apply(params, carry0, mb.obs, mb.reset, mb.legal)
        log_probs = jax.nn.log_softmax(logits)
        log_prob = jnp.take_along_axis(log_probs, mb.action[..., None], axis=-1)[..., 0]

        v_clipped = mb.value + jnp.clip(value - mb.value, -cfg.clip_eps, cfg.clip_eps)
        # Policy terms only over the seats that actually chose a move.
        w = mb.active
        n = jnp.maximum(w.sum(), 1.0)
        v_err = jnp.maximum((value - targets) ** 2, (v_clipped - targets) ** 2)
        v_loss = 0.5 * ((v_err * w).sum() / n if cfg.obl else v_err.mean())  # OBL targets exist for actors only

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
        carry0 = runner.carry
        (train_state, env_state, obs, reset, hstate, key, sigma_inv), traj = jax.lax.scan(
            env_step, (runner.train_state, runner.env_state, runner.obs, runner.reset, runner.carry, runner.key,
                       runner.sigma_inv),
            None, cfg.num_steps,
        )
        obs_v, legal_v = view(obs, legal_moves(env_state), sigma_inv)
        _, _, last_value = model.apply(train_state.params, hstate, obs_v[None], reset[None], legal_v[None])
        if cfg.obl:
            adv = traj.active * (traj.obl_target - traj.value)
            targets = jnp.where(traj.active > 0, traj.obl_target, traj.value)
        else:
            adv, targets = gae(traj, last_value[0])

        def epoch(carry, _):
            train_state, key = carry
            key, k_perm = jax.random.split(key)
            if model.recurrent:
                # minibatches of whole columns: [T, B, ...] -> [M, T, B / M, ...]
                perm = jax.random.permutation(k_perm, num_columns)
                cols = num_columns // cfg.num_minibatches

                def split_cols(x):
                    x = jnp.take(x, perm, axis=1)
                    x = x.reshape((x.shape[0], cfg.num_minibatches, cols) + x.shape[2:])
                    return jnp.swapaxes(x, 0, 1)

                mbs = jax.tree.map(split_cols, (traj, adv, targets))
                c0 = jax.tree.map(
                    lambda x: jnp.take(x, perm, axis=0).reshape((cfg.num_minibatches, cols) + x.shape[1:]), carry0)
            else:
                # random transitions: [T, B, ...] -> [M, 1, b, ...]
                perm = jax.random.permutation(k_perm, batch_size)
                flat = jax.tree.map(lambda x: x.reshape((batch_size,) + x.shape[2:]), (traj, adv, targets))
                mbs = jax.tree.map(
                    lambda x: jnp.take(x, perm, axis=0).reshape((cfg.num_minibatches, 1, minibatch_size) + x.shape[1:]),
                    flat,
                )
                c0 = jnp.zeros((cfg.num_minibatches, minibatch_size, 0))

            def minibatch(ts, mb):
                c, (t, a, tg) = mb
                (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(ts.params, c, t, a, tg)
                return ts.apply_gradients(grads=grads), (loss, *aux)

            train_state, losses = jax.lax.scan(minibatch, train_state, (c0, mbs))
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
        if cfg.obl:
            metrics["obl_accept"] = (traj.obl_ok * traj.active).sum() / jnp.maximum(traj.active.sum(), 1)
        return RunnerState(train_state, env_state, obs, reset, hstate, key, runner.update + 1, sigma_inv), metrics

    @jax.jit
    def train_chunk(runner: RunnerState):
        return jax.lax.scan(update_step, runner, None, cfg.updates_per_chunk)

    return init, train_chunk


def make_evaluate(cfg: Config, num_games: int = 1000, max_steps: int = 120, greedy: bool = True):
    """Returns a jitted fn(params, key) -> (per-game scores [num_games], finished flags), one full game per env."""
    base_env = make_env(cfg)
    agents = base_env.agents
    model = make_network(cfg, base_env)
    columns = num_games * cfg.num_agents

    @jax.jit
    def evaluate(params, key):
        key, k_reset = jax.random.split(key)
        obs, state = jax.vmap(base_env.reset)(jax.random.split(k_reset, num_games))

        def step(carry, _):
            obs, state, hstate, first, key, score, finished = carry
            key, k_act, k_step = jax.random.split(key, 3)
            legal = _batchify(jax.vmap(base_env.get_legal_moves)(state), agents)
            resets = jnp.full((1, columns), first)
            hstate, logits, _ = model.apply(params, hstate, _batchify(obs, agents)[None], resets, legal[None])
            logits = logits[0]
            action = jnp.argmax(logits, -1) if greedy else jax.random.categorical(k_act, logits)
            obs, state, reward, done, _ = jax.vmap(base_env.step)(
                jax.random.split(k_step, num_games), state, _unbatchify(action, agents, num_games)
            )
            score = score + reward["__all__"] * (1 - finished)
            finished = jnp.maximum(finished, done["__all__"].astype(jnp.float32))
            return (obs, state, hstate, jnp.array(False), key, score, finished), None

        init = (obs, state, model.initial_carry(columns), jnp.array(True), key, jnp.zeros(num_games),
                jnp.zeros(num_games))
        (_, _, _, _, _, score, finished), _ = jax.lax.scan(step, init, None, max_steps)
        return score, finished

    return evaluate
