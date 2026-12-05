#!/usr/bin/env bash
# Train q_phi three ways and compare search with each (see hanabirl/belief.py, search_experiment.py).
#   bash run_search_comparison.sh <outdir> <blueprint run dir> [python]
set -euo pipefail
out=$1; bp=$2; py=${3:-python}
mkdir -p "$out"
run() { echo "+ $*"; "$py" search_experiment.py "$@"; }
# sizes (override for a quick check, e.g. LIK_ITERS=20 Q_ITERS=4 GAMES=16 DQ_GAMES=8 DQ_STEPS=12 KS="4")
LIK_ITERS=${LIK_ITERS:-40000}; Q_ITERS=${Q_ITERS:-4000}; GAMES=${GAMES:-2000}
DQ_GAMES=${DQ_GAMES:-256}; DQ_STEPS=${DQ_STEPS:-60}; KS=${KS:-"4 16 64 256"}; EVAL_KS=${EVAL_KS:-"16 64"}
# extra eval options, e.g. EVAL_EXTRA=--all-search (every player searches; useful with more than 2 players)
read -r -a EVAL_EXTRA <<< "${EVAL_EXTRA:-}"

run train --blueprint "$bp" --mode likelihood --out "$out/likelihood" --iters "$LIK_ITERS" --log-every 2000
run train --blueprint "$bp" --mode importance --out "$out/importance" --iters "$Q_ITERS" --log-every 200
run train --blueprint "$bp" --mode decision --out "$out/decision" --iters "$Q_ITERS" --log-every 200
run train --blueprint "$bp" --mode decision --out "$out/decision-warm" --init "$out/likelihood" --iters "$Q_ITERS" --log-every 200

beliefs=(likelihood="$out/likelihood" importance="$out/importance" decision="$out/decision" decision-warm="$out/decision-warm")
for delta in 0 0.1; do
  run decisions --blueprint "$bp" --belief "${beliefs[@]}" --Ks $KS --delta "$delta" --games "$DQ_GAMES" --steps "$DQ_STEPS" \
      --results "$out/decisions.jsonl"
done
run eval --blueprint "$bp" --mode none --games "$GAMES" ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"} --results "$out/games.jsonl"
for K in $EVAL_KS; do
  run eval --blueprint "$bp" --mode clue --K "$K" --delta 0.1 --games "$GAMES" ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"} --results "$out/games.jsonl"
  for m in likelihood importance decision; do
    run eval --blueprint "$bp" --mode "$m" --belief "$out/$m" --K "$K" --delta 0.1 --games "$GAMES" ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"} --results "$out/games.jsonl"
  done
  run eval --blueprint "$bp" --mode decision --belief "$out/decision-warm" --K "$K" --delta 0.1 --games "$GAMES" \
      ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"} --results "$out/games.jsonl"
done
echo "done"
