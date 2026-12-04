"""Train an IPPO self-play agent on Hanabi.

Writes into --outdir: config.json, metrics.jsonl (one line per chunk), checkpoint.msgpack (latest) and eval.jsonl.
Re-running with the same --outdir resumes from the checkpoint, so long runs can be split over several jobs.

Example (quick local smoke run):
    python train.py --outdir outputs/smoke --num-envs 16 --num-steps 16 --total-timesteps 20000 --updates-per-chunk 5
"""

import argparse
import json
import math
import time
from dataclasses import fields
from pathlib import Path

import jax
import numpy as np
from flax import serialization

from hanabirl.ippo import Config, make_evaluate, make_train


def parse_args() -> tuple[Config, argparse.Namespace]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--eval-every", type=int, default=10, help="evaluate every N chunks (0 = only at the end)")
    p.add_argument("--eval-games", type=int, default=1000)
    p.add_argument("--max-minutes", type=float, default=0, help="stop cleanly (after a checkpoint) after this long")
    for f in fields(Config):
        flag = "--" + f.name.replace("_", "-")
        if f.name == "hidden_sizes":
            p.add_argument(flag, type=int, nargs="+", default=list(f.default))
        elif f.type in (bool, "bool"):
            p.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=f.default)
        else:
            p.add_argument(flag, type=type(f.default), default=f.default)
    args = p.parse_args()
    cfg = Config(**{f.name: getattr(args, f.name) for f in fields(Config)})
    cfg.hidden_sizes = tuple(cfg.hidden_sizes)
    return cfg, args


def main():
    cfg, args = parse_args()
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "checkpoint.msgpack"
    cfg_path = out / "config.json"

    if cfg_path.exists():
        saved = json.loads(cfg_path.read_text())
        saved["hidden_sizes"] = tuple(saved["hidden_sizes"])
        saved = Config(**saved).to_dict()  # fields added since the run started take their defaults
        if saved != cfg.to_dict():
            raise SystemExit(f"{cfg_path} differs from the given arguments; use a new --outdir.\nsaved: {saved}")
    else:
        cfg_path.write_text(json.dumps(cfg.to_dict(), indent=2))

    print(f"devices: {jax.devices()}", flush=True)
    print(f"config: {cfg.to_dict()}", flush=True)
    init, train_chunk = make_train(cfg)
    evaluate = make_evaluate(cfg, num_games=args.eval_games)
    runner = init(jax.random.PRNGKey(cfg.seed))

    if ckpt_path.exists():
        saved = serialization.from_bytes(
            {"params": runner.train_state.params, "opt_state": runner.train_state.opt_state,
             "step": runner.train_state.step, "update": runner.update, "key": runner.key},
            ckpt_path.read_bytes(),
        )
        ts = runner.train_state.replace(params=saved["params"], opt_state=saved["opt_state"], step=saved["step"])
        runner = runner._replace(train_state=ts, update=saved["update"], key=saved["key"])
        print(f"resumed from {ckpt_path} at update {int(runner.update)}", flush=True)

    def save():
        ts = runner.train_state
        state = {"params": ts.params, "opt_state": ts.opt_state, "step": ts.step, "update": runner.update, "key": runner.key}
        tmp = ckpt_path.with_suffix(".tmp")
        tmp.write_bytes(serialization.to_bytes(state))
        tmp.replace(ckpt_path)

    def run_eval():
        scores, finished = evaluate(runner.train_state.params, jax.random.PRNGKey(12345))
        scores, finished = np.asarray(scores), np.asarray(finished)
        rec = {"update": int(runner.update), "timesteps": int(runner.update) * cfg.num_steps * cfg.num_envs,
               "mean_score": float(scores.mean()), "sem": float(scores.std() / math.sqrt(len(scores))),
               "perfect_rate": float((scores == 25).mean()), "bomb_rate": float((scores == 0).mean()),
               "unfinished": int((finished == 0).sum())}
        with open(out / "eval.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[eval] {rec}", flush=True)

    t_start = time.time()
    evaluated_at = -1
    while int(runner.update) < cfg.num_updates:
        t0 = time.time()
        runner, metrics = train_chunk(runner)
        metrics = jax.tree.map(np.asarray, metrics)
        dt = time.time() - t0
        update = int(runner.update)
        rec = {"update": update, "timesteps": update * cfg.num_steps * cfg.num_envs,
               "sps": cfg.updates_per_chunk * cfg.num_steps * cfg.num_envs / dt}
        rec.update({k: float(np.nanmean(v)) if np.isfinite(v).any() else None for k, v in metrics.items()})
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)
        save()
        if args.eval_every and (update // cfg.updates_per_chunk) % args.eval_every == 0:
            run_eval()
            evaluated_at = update
        if args.max_minutes and time.time() - t_start > args.max_minutes * 60:
            print("time budget reached; checkpoint saved, exiting for resubmission", flush=True)
            return

    if evaluated_at != int(runner.update):
        run_eval()
    print("done", flush=True)


if __name__ == "__main__":
    main()
