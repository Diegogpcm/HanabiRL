#!/usr/bin/env bash
# Whole games with search, for comparison with published scores (single-agent search: one player per game searches
# at every turn, the others play the blueprint), and how well each belief predicts the own hand on the same states.
#   bash run_eval.sh <outdir> <blueprint run dir (mlp)> <feed-forward belief dir> <recurrent belief dir> [eval options] [python]
# Extra options go to every eval, e.g. --all-search (every player searches). An argument containing "python" is the
# interpreter.
set -euo pipefail
out=$1; bp=$2; ff=$3; seq=$4; shift 4
py=python; extra=()
for a in "$@"; do if [[ $a == *python* ]]; then py=$a; else extra+=("$a"); fi; done
mkdir -p "$out"
run() { echo "+ $*"; "$py" search_experiment.py "$@"; }
# sizes (override for a quick check, e.g. GAMES=8 KS="2" DELTAS="0" NLL_GAMES=4 NLL_STEPS=12 NLL_BURN=2)
GAMES=${GAMES:-1000}; KS=${KS:-"16 64"}; DELTAS=${DELTAS:-"0 0.1"}; NLL_GAMES=${NLL_GAMES:-256}; NLL_STEPS=${NLL_STEPS:-400}; NLL_BURN=${NLL_BURN:-100}

run belief-nll --blueprint "$bp" --belief feedforward="$ff" seq="$seq" --games "$NLL_GAMES" --steps "$NLL_STEPS" --burn-in "$NLL_BURN" \
    --results "$out/belief_nll.jsonl"
ev() { run eval --blueprint "$bp" --games "$GAMES" --results "$out/games.jsonl" ${extra[@]+"${extra[@]}"} "$@"; }
ev --mode none
for K in $KS; do
  for d in $DELTAS; do
    ev --mode likelihood --belief "$ff" --K "$K" --delta "$d"
    ev --mode seq --belief "$seq" --K "$K" --delta "$d"
  done
done
ev --mode hand-oracle --K "${KS%% *}"
echo "done"
