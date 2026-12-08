#!/usr/bin/env bash
# Everything search needs for one blueprint, then whole-game scores (run_eval.sh): a feed-forward likelihood belief
# (as lik-long in run_belief.sh) and a recurrent one (as in run_seq.sh), trained on this blueprint's self-play.
#   bash run_search_pipeline.sh <outdir> <blueprint run dir (mlp)> [python]
set -euo pipefail
out=$1; bp=$2; py=${3:-python}
mkdir -p "$out"
run() { echo "+ $*"; "$py" search_experiment.py "$@"; }
# sizes (override for a quick check, e.g. FF_ITERS=4 FF_GAMES=8 SEQ_ITERS=4 SEQ_GAMES=4 plus run_eval.sh's)
FF_ITERS=${FF_ITERS:-400000}; FF_GAMES=${FF_GAMES:-1024}; SEQ_ITERS=${SEQ_ITERS:-100000}; SEQ_GAMES=${SEQ_GAMES:-256}

[[ -f "$out/ff/done" ]] || {
  run train --blueprint "$bp" --mode likelihood --out "$out/ff" --iters "$FF_ITERS" --games "$FF_GAMES" --lr-decay \
      --log-every $(( FF_ITERS / 80 > 0 ? FF_ITERS / 80 : 1 )); touch "$out/ff/done"; }
[[ -f "$out/seq/done" ]] || {
  run train-seq --blueprint "$bp" --out "$out/seq" --iters "$SEQ_ITERS" --games "$SEQ_GAMES" --lr-decay \
      --log-every $(( SEQ_ITERS / 100 > 0 ? SEQ_ITERS / 100 : 1 )); touch "$out/seq/done"; }
bash "$(dirname "$0")/run_eval.sh" "$out" "$bp" "$out/ff" "$out/seq" "$py"
