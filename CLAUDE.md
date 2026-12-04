# HanabiRL

RL agents for Hanabi. See README.md for setup, the training CLI and output files.

- Environment: JaxMARL `hanabi` (pure JAX). Keep everything inside the jitted loop JAX-native (no Python-side env
  stepping, no host callbacks in the hot path).
- `hanabirl/ippo.py`: IPPO self-play with a shared network; `train.py`: CLI, chunked training, checkpoints/resume,
  greedy eval. `tests/test_smoke.py` must pass before pushing (`.venv/bin/python -m pytest -q tests`).
- Local venv: `.venv` (Python 3.12). JaxMARL prints "Submoduled environments not found" on import: harmless.
- Outputs go in `outputs*/` (git-ignored). Report scores as greedy-eval mean ± SEM over 1000 games.
- This repo is public: machine- or cluster-specific details (hostnames, accounts, paths, job scripts) go in
  `CLAUDE.local.md` or `local/`, both git-ignored, never in tracked files.
