# HanabiRL

Reinforcement learning agents for the cooperative card game Hanabi.

## Environment

We use the Hanabi environment from [JaxMARL](https://github.com/FLAIROx/JaxMARL), a pure-JAX reimplementation of
DeepMind's Hanabi Learning Environment (same observation encoding and action space, standard rules: 5 colours,
ranks 1-5, 8 hint tokens, 3 lives, losing all lives scores 0). Because the game itself is written in JAX, thousands
of games are vectorised with `vmap` and the whole rollout + PPO update loop compiles into one XLA program on the GPU,
which is far faster than stepping a C++ environment from Python.

2-player defaults: 658-dim observation, 21 actions (5 discards, 5 plays, 5 colour hints, 5 rank hints, no-op for the
seat that is not on turn). Illegal moves are masked in the policy.

## Algorithm

`hanabirl/ippo.py`: IPPO self-play (PPO with one network shared by all seats, à la PureJaxRL / the JaxMARL
baselines), GAE, clipped value loss, linear LR annealing. Two networks (`--network`):
- `mlp` (default): separate MLP torsos for policy and value (`--hidden-sizes 512 512`).
- `lstm`: Dense embedding -> LSTM -> separate policy / value heads (`--hidden-sizes <embed> <lstm>`). Every seat
  steps its LSTM on every turn, so it remembers the partner's moves; PPO replays whole 128-step sequences from the
  rollout's hidden state, resetting it at episode starts. Policy loss,
entropy and advantage normalisation only use the transitions where a seat actually chose a move (the seat off-turn
can only no-op).

`--other-play true` turns on Other-Play (Hu et al., 2020): each seat sees the game through its own random colour
permutation, drawn again every episode (`hanabirl/symmetry.py`). The policy then cannot use arbitrary colour-specific
conventions that only a copy of itself would share. It is off by default: it relies on knowing that colours are
interchangeable (domain knowledge), and is kept as a baseline to compare against.

`--obl true` turns on off-belief learning, level 1 (Hu et al., 2021; `hanabirl/obl.py`), a general alternative that
uses no knowledge of the game's symmetries. The games are still played by the current policy in both seats, but each
move is scored in a fictitious branch: the actor's hand is redrawn from public knowledge only (clues and card
counting: what a partner playing at random would leave you believing), the move is made, the partner answers, and
the value is read at the actor's next turn. A move can only pay off through what clues literally reveal, so
arbitrary conventions are not learned. Feed-forward network only for now; about 1.6x slower than plain self-play.

## Cross-play

Self-play score says nothing about playing with a partner the agent was not trained with. `crossplay.py` pairs
independently trained runs (every ordered pair, the same decks) and prints the score matrix; the diagonal is
self-play:

```bash
python crossplay.py outputs/run-s0 outputs/run-s1 outputs/run-s2 --games 1000
```

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt                          # CPU / macOS
.venv/bin/pip install -r requirements.txt "jax[cuda12]==0.11.2"    # NVIDIA GPU
.venv/bin/python -m pytest -q tests
```

## Training

```bash
# quick smoke run (CPU, seconds)
python train.py --outdir outputs/smoke --num-envs 64 --num-steps 32 --total-timesteps 40960 \
    --updates-per-chunk 5 --hidden-sizes 64 64

# full run (GPU)
python train.py --outdir outputs/ippo-s0 --total-timesteps 10000000000 --seed 0 --max-minutes 2820
```

All `Config` fields in `hanabirl/ippo.py` are command-line flags (`--num-envs`, `--lr`, `--hidden-sizes 512 512`, ...).
Each output directory gets:

| file | contents |
|---|---|
| `config.json` | the run's config (re-running into the same directory with different flags is refused) |
| `metrics.jsonl` | per chunk: timesteps, SPS, training episode return, losses, entropy, KL |
| `eval.jsonl` | greedy self-play over 1000 games: mean score, SEM, perfect-game and bomb rates |
| `checkpoint.msgpack` | latest params + optimiser state; re-running the same command resumes from it |

`--max-minutes` stops cleanly after a checkpoint, so a long run can be split into several time-limited jobs that
each run the same command.

## Playing with the agent on hanab.live

[hanab.live](https://hanab.live) is a community-run, open-source site for playing Hanabi online. `play_live.py` logs in
there as a bot account and plays a trained agent's moves:

```bash
printf 'HANABI_USERNAME=<bot account>\nHANABI_PASSWORD=<password>\n' > .env   # git-ignored
python play_live.py --run outputs/<run> --allow <your username> --create-account   # --create-account: first time only
```

On the site, create a table for 2 players with No Variant and no special options, then send the bot a private
message `/join` (`/pm <bot account> /join` in the lobby chat) and start the game. The bot logs each move it makes
with its top alternatives; `--sample` samples moves instead of playing the most likely one.

How it works (`hanabirl/live/`): the client keeps a copy of the site's game in the JaxMARL environment and replays
every move with the environment's own step function, so the agent sees exactly the observation it was trained on.
Cards the bot cannot see get placeholder identities that agree with every clue it has received.
`tests/test_live_mirror.py` checks this against the environment on simulated games: observations and legal moves
must match exactly, at every turn.

To analyse a finished game, `replay_game.py` fetches it from hanab.live (deck order and moves), replays it in
JaxMARL with the real deck, and prints each move with the hands, plus the policy's choice and top alternatives at the
bot's turns:

```bash
python replay_game.py <game id> --run outputs/<run> --seat <bot's seat>
```

If the policy's choice ever differs from the move the bot made, the live client fed it a wrong observation.
Game ids are listed at `https://hanab.live/api/v1/history/<user>`.
