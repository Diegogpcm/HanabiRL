#!/usr/bin/env bash
# Does a belief that reads the game history (hanabirl/belief_seq.py) close more of the gap to the hand oracle than
# one that sees only the current observation?
#   bash run_seq.sh <outdir> <blueprint run dir (mlp)> <feed-forward belief dir to compare> [python]
set -euo pipefail
out=$1; bp=$2; ref=$3; py=${4:-python}
mkdir -p "$out"
run() { echo "+ $*"; "$py" search_experiment.py "$@"; }
# sizes (override for a quick check, e.g. ITERS=4 GAMES=8 DQ_GAMES=4 DQ_STEPS=12 KS="2")
ITERS=${ITERS:-100000}; GAMES=${GAMES:-256}; STEPS=${STEPS:-32}; HIDDEN=${HIDDEN:-512}
DQ_GAMES=${DQ_GAMES:-64}; DQ_STEPS=${DQ_STEPS:-90}; KS=${KS:-"4 16 64"}; DELTAS=${DELTAS:-"0 0.1"}

[[ -f "$out/seq/done" ]] || {
  run train-seq --blueprint "$bp" --out "$out/seq" --iters "$ITERS" --games "$GAMES" --steps "$STEPS" \
      --hidden "$HIDDEN" --lr-decay --log-every $(( ITERS / 100 > 0 ? ITERS / 100 : 1 )); touch "$out/seq/done"; }
run decisions --blueprint "$bp" --belief seq="$out/seq" feedforward="$ref" --Ks $KS --deltas $DELTAS --hand-oracle \
    --games "$DQ_GAMES" --steps "$DQ_STEPS" --results "$out/decisions.jsonl"
echo "done"
