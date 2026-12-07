"""train.py: resuming with a new total, refusing other changes, and stopping on a plateau."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TINY = ["--num-envs", "8", "--num-steps", "8", "--updates-per-chunk", "2", "--num-minibatches", "2",
        "--update-epochs", "1", "--hidden-sizes", "16", "--eval-games", "4"]


def run(outdir, *extra):
    return subprocess.run([sys.executable, "train.py", "--outdir", str(outdir), *TINY, *extra], cwd=ROOT,
                          capture_output=True, text=True, timeout=600)


def updates(outdir):
    return [json.loads(l)["update"] for l in (outdir / "metrics.jsonl").read_text().splitlines()]


def test_resume_with_new_total_and_refuse_other_changes(tmp_path):
    out = tmp_path / "run"
    r = run(out, "--total-timesteps", str(8 * 8 * 8), "--eval-every", "0")  # 8 updates
    assert r.returncode == 0, r.stderr
    assert updates(out)[-1] == 8
    r = run(out, "--total-timesteps", str(8 * 8 * 12), "--eval-every", "0")  # extend to 12
    assert r.returncode == 0, r.stderr
    assert "total_timesteps changed" in r.stdout and updates(out)[-1] == 12
    assert json.loads((out / "config.json").read_text())["total_timesteps"] == 8 * 8 * 12
    r = run(out, "--total-timesteps", str(8 * 8 * 12), "--eval-every", "0", "--lr", "0.1")
    assert r.returncode != 0 and "differs" in (r.stdout + r.stderr)


def test_stop_after_flat(tmp_path):
    out = tmp_path / "run"
    r = run(out, "--total-timesteps", str(8 * 8 * 40), "--eval-every", "1", "--stop-after-flat", "2",
            "--flat-tol", "100")  # nothing can improve by 100 points: stop at the 3rd evaluation
    assert r.returncode == 0, r.stderr
    assert "stopping" in r.stdout
    assert len((out / "eval.jsonl").read_text().splitlines()) == 3 and updates(out)[-1] == 6


def test_snapshots_load_as_policies(tmp_path):
    from hanabirl.policy import Policy

    out = tmp_path / "run"
    per_chunk = 8 * 8 * 2
    r = run(out, "--total-timesteps", str(per_chunk * 4), "--eval-every", "0", "--snapshot-every", str(per_chunk * 2))
    assert r.returncode == 0, r.stderr
    snaps = sorted((out / "snapshots").iterdir())
    assert [s.name for s in snaps] == [f"{per_chunk * 2}.msgpack", f"{per_chunk * 4}.msgpack"]
    p = Policy(snaps[0])
    assert p.update == 4 and p.cfg.hidden_sizes == (16,)
