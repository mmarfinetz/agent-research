#!/usr/bin/env bash
# Step 4 Phase A: several lineage runs side by side on one GPU. Finished runs are skipped; each is copied to Drive when done.
#   VARIANT=copy SEEDS="4000 4001 ..." JOBS=4 PY=.venv-llm/bin/python DEST=/content/drive/... bash scripts/step4_phase_a_batch.sh
set -uo pipefail
cd "$(dirname "$0")/.."
OUT="${OUT:-runs/step4_phase_a}"; JOBS="${JOBS:-4}"; MEM="${MEM:-0.2}"; STEPS="${STEPS:-2000}"
export OUT MEM STEPS VARIANT PY DEST
mkdir -p "$OUT"
one() {
  d="$OUT/seed$1"; mkdir -p "$d"
  "$PY" analysis/step4_phase_a.py --seed "$1" --steps "$STEPS" --variant "$VARIANT" --gpu-mem "$MEM" --out "$d" > "$d.log" 2>&1 < /dev/null
  if [[ -f "$d/run_summary.json" ]]; then
    echo "$(date -u +%H:%M:%S) seed $1 done: $(tr -d '\n' < "$d/run_summary.json" | cut -c1-420)"
    [[ -n "${DEST:-}" ]] && rm -rf "$d/adapters" && mkdir -p "$DEST" && cp -r "$d" "$d.log" "$DEST/" && echo "  copied seed $1"
  else
    echo "$(date -u +%H:%M:%S) seed $1 FAILED, last lines:"; tail -n 15 "$d.log"
  fi
}
export -f one
n=0
for s in $SEEDS; do  # start the first engines a little apart, so each finds its share of memory free
  echo "$s $(( n < JOBS ? n * ${STAGGER:-75} : 0 ))"; n=$((n + 1))
done | xargs -P "$JOBS" -L 1 bash -c 'sleep "$1"; one "$0"'
echo "BATCH ENDED"
