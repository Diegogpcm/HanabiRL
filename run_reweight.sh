#!/usr/bin/env bash
# Value-trained reweighting (hanabirl/reweight.py) against clue-only and likelihood search, by decision quality.
#   bash run_reweight.sh <outdir> <blueprint run dir (mlp)> [train-reweight options...] [python]
# (a last argument naming a python interpreter is used to run everything; the options go to both train-reweight runs)
# Trains a likelihood belief, then the world scorer on the clue-only proposal (value-clue) and on the likelihood
# proposal (value-lik), then measures gain per decision over the blueprint versus K, with the hand oracle as ceiling.
set -euo pipefail
out=$1; bp=$2; shift 2
py=python
if [[ $# -gt 0 && ${!#} == *python* ]]; then py=${!#}; set -- "${@:1:$#-1}"; fi
rw_opts=("$@")
mkdir -p "$out"
run() { echo "+ $*"; "$py" search_experiment.py "$@"; }
# sizes (override for a quick check, e.g. LIK_ITERS=20 RW_ITERS=4 RW_GAMES=16 DQ_GAMES=8 DQ_STEPS=12 KS="4")
LIK_ITERS=${LIK_ITERS:-20000}; RW_ITERS=${RW_ITERS:-3000}; RW_GAMES=${RW_GAMES:-256}; RW_K=${RW_K:-16}
DQ_GAMES=${DQ_GAMES:-64}; DQ_STEPS=${DQ_STEPS:-90}; KS=${KS:-"1 4 16 64"}

[[ -f "$out/likelihood/belief.msgpack" ]] || \
  run train --blueprint "$bp" --mode likelihood --out "$out/likelihood" --iters "$LIK_ITERS" --log-every 1000
[[ -f "$out/value-clue/reweight.msgpack" ]] || \
  run train-reweight --blueprint "$bp" --out "$out/value-clue" --K "$RW_K" --iters "$RW_ITERS" --games "$RW_GAMES" \
      ${rw_opts[@]+"${rw_opts[@]}"}
[[ -f "$out/value-lik/reweight.msgpack" ]] || \
  run train-reweight --blueprint "$bp" --out "$out/value-lik" --proposal "$out/likelihood" --K "$RW_K" \
      --iters "$RW_ITERS" --games "$RW_GAMES" ${rw_opts[@]+"${rw_opts[@]}"}
run decisions --blueprint "$bp" --belief likelihood="$out/likelihood" value-clue="$out/value-clue" \
    value-lik="$out/value-lik" --Ks $KS --hand-oracle --games "$DQ_GAMES" --steps "$DQ_STEPS" \
    --results "$out/decisions.jsonl"
echo "done"
