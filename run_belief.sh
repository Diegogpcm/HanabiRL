#!/usr/bin/env bash
# How much of the gap between search with a learned belief and the hand oracle does a better belief close?
#   bash run_belief.sh <outdir> <blueprint run dir (mlp)> [python]
# Trains likelihood beliefs (hanabirl/belief.py) of growing budget: the short one used so far (lik-20k), 20x longer
# on 4x more games with learning-rate decay (lik-long), and the same with a wider, deeper network (lik-big). Then
# decision quality versus K and the deviation threshold delta, with clue-only search and the hand oracle.
set -euo pipefail
out=$1; bp=$2; py=${3:-python}
mkdir -p "$out"
run() { echo "+ $*"; "$py" search_experiment.py "$@"; }
# sizes (override for a quick check, e.g. SHORT=4 LONG=8 GAMES=16 DQ_GAMES=4 DQ_STEPS=12 KS="2")
SHORT=${SHORT:-20000}; LONG=${LONG:-400000}; GAMES=${GAMES:-1024}
DQ_GAMES=${DQ_GAMES:-64}; DQ_STEPS=${DQ_STEPS:-90}; KS=${KS:-"4 16 64"}; DELTAS=${DELTAS:-"0 0.05 0.1 0.2"}
every=$(( LONG / 80 > 0 ? LONG / 80 : 1 ))

[[ -f "$out/lik-20k/belief.msgpack" ]] || \
  run train --blueprint "$bp" --mode likelihood --out "$out/lik-20k" --iters "$SHORT" --log-every 1000
[[ -f "$out/lik-long/config.json" && -f "$out/lik-long/done" ]] || {
  run train --blueprint "$bp" --mode likelihood --out "$out/lik-long" --iters "$LONG" --games "$GAMES" --lr-decay \
      --log-every "$every"; touch "$out/lik-long/done"; }
[[ -f "$out/lik-big/config.json" && -f "$out/lik-big/done" ]] || {
  run train --blueprint "$bp" --mode likelihood --out "$out/lik-big" --iters "$LONG" --games "$GAMES" --lr-decay \
      --hidden 1024 1024 1024 --log-every "$every"; touch "$out/lik-big/done"; }
run decisions --blueprint "$bp" --belief lik-20k="$out/lik-20k" lik-long="$out/lik-long" lik-big="$out/lik-big" \
    --Ks $KS --deltas $DELTAS --hand-oracle --games "$DQ_GAMES" --steps "$DQ_STEPS" --results "$out/decisions.jsonl"
echo "done"
