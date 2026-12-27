#!/usr/bin/env bash
# Step 4 Phase A, the whole Colab session without anyone watching. In Colab's terminal:
#   cd /content/agent-research && git pull -q && bash scripts/step4_phase_a_session.sh
# Waits for the libraries and for Google Drive, tests the note form, makes one trial run, then the full runs and the
# report. Everything is copied to Drive as it is made; status.txt there says where it is. Then the runtime is released.
# After a lost runtime: STAMP=<Drive folder name> bash scripts/step4_phase_a_session.sh   (finished runs are kept)
set -uo pipefail
cd "$(dirname "$0")/.."
if [[ "${1:-}" != "inside" ]]; then
  if pgrep -f "step4_phase_a_session.sh inside" >/dev/null; then echo "already running: tail -f /tmp/session.log"; exit 0; fi
  setsid nohup bash "$0" inside > /tmp/session.log 2>&1 < /dev/null &
  echo "started. Progress: tail -f /tmp/session.log   (safe to close this panel; keep the Colab tab open)"
  exit 0
fi
DRIVE="${DRIVE:-/content/drive/MyDrive}"; RUNS="$DRIVE/agent-research-runs"
STAMP="${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)_$(git rev-parse --short HEAD)_phaseA}"; DEST="$RUNS/$STAMP"
export PY="${PY:-$PWD/.venv-llm/bin/python}"
JOBS="${JOBS:-3}"; ADAPTER=runs/llm_gpu/bc_adapter_msg; ADAPTER_SHA="${ADAPTER_SHA:-eb696674dc3064be1dfc}"
say() { echo "$(date -u +%H:%M:%S) $*"; [[ -d "$DEST" ]] && echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$DEST/status.txt"; return 0; }
release() {  # only after the logs are on Drive
  [[ -d "$DEST" ]] && cp /tmp/session.log "$DEST/" && sync
  if [[ "${KEEP_RUNTIME:-0}" != "1" && -f "$DEST/session.log" ]]; then
    say "releasing the runtime"; sleep 20
    python3 -c "from google.colab import runtime; runtime.unassign()" || say "could not release the runtime: delete it by hand"
  fi
}
stop() { say "STOPPED: $*"; release; exit 1; }

say "waiting for the libraries"
ready() { "$PY" -c "import vllm, torch, transformers, peft; assert torch.cuda.is_available()" >/dev/null 2>&1; }
for _ in $(seq 180); do pgrep -f gpu_runbook.sh >/dev/null || break; sleep 5; done
if ! ready; then DRIVE_DIR="" STEPS=env bash scripts/gpu_runbook.sh > /tmp/env.log 2>&1; fi
ready || { export PY=python3; ready; } || { DRIVE_DIR="" VENV=system STEPS=env bash scripts/gpu_runbook.sh > /tmp/env.log 2>&1; ready; } || { tail -n 20 /tmp/env.log; stop "libraries failed"; }
say "libraries ready ($PY)"

[[ -d "$DRIVE" ]] || say "WAITING FOR GOOGLE DRIVE: run the cell '2. Mount Google Drive' and approve it"
for _ in $(seq "${DRIVE_WAIT:-360}"); do [[ -d "$DRIVE" ]] && break; sleep 5; done
[[ -d "$DRIVE" ]] || {
  echo "no Drive after the wait; nothing was run, so there is nothing to keep"
  [[ "${KEEP_RUNTIME:-0}" == "1" ]] || python3 -c "from google.colab import runtime; runtime.unassign()"
  exit 1
}
mkdir -p "$DEST" "$ADAPTER"; say "session $STAMP, commit $(git rev-parse --short HEAD), $(nvidia-smi --query-gpu=name --format=csv,noheader)"
cp /tmp/env.log "$DEST/" 2>/dev/null
[[ -d "$DEST/step4_phase_a" ]] && mkdir -p runs/step4_phase_a && cp -r "$DEST/step4_phase_a/." runs/step4_phase_a/ && say "restored $(ls -d runs/step4_phase_a/seed????/ | wc -l) runs"

cp "$RUNS/20261226_step4_gates/bc_adapter_msg/"* "$ADAPTER/" || stop "taught adapter not found"
[[ "$(sha256sum $ADAPTER/adapter_model.safetensors)" == "$ADAPTER_SHA"* ]] || stop "taught adapter differs from the tested one"
for t in tests/test_step4_write_hint.py tests/test_step4_phase_a.py; do "$PY" "$t" > /tmp/test.log 2>&1 || { tail -n 30 /tmp/test.log; stop "$t failed"; }; done
say "adapter and tests OK"

if [[ ! -f "$DEST/step4_write_copy/write_hint.json" ]]; then
  "$PY" analysis/step4_write_hint.py --adapters msg=$ADAPTER --variants list copy copy_last --out runs/step4_write_copy > /tmp/copy.log 2>&1 || { tail -n 30 /tmp/copy.log; stop "note form test failed"; }
  "$PY" analysis/step4_write_hint.py --sample --adapters msg=$ADAPTER --variants copy copy_last --out runs/step4_write_copy_sampled >> /tmp/copy.log 2>&1
  cp -r runs/step4_write_copy runs/step4_write_copy_sampled /tmp/copy.log "$DEST/"
fi
# The rule from docs/V2_PARENT_CHILD_MEDIA.md: better form for the taught adapter, greedy; >= 0.90: 8 runs, >= 0.65: 12.
read -r VARIANT N EXACT < <("$PY" - "$DEST/step4_write_copy/write_hint.json" <<'P'
import json, sys
t = json.load(open(sys.argv[1]))["table"]
best = max(("copy", "copy_last"), key=lambda v: t[f"msg/{v}"]["exact"])
e = t[f"msg/{best}"]["exact"]
print(best, 8 if e >= 0.90 else 12 if e >= 0.65 else 0, round(e, 3))
P
)
say "note form: $VARIANT names a true place in $EXACT of notes -> $N runs"
[[ "$N" -gt 0 ]] || stop "the note form is worse than before; the rule says no runs"
export VARIANT

if [[ ! -f "$DEST/step4_phase_a_trial/seed3999/run_summary.json" ]]; then
  OUT=runs/step4_phase_a_trial DEST="$DEST/step4_phase_a_trial" SEEDS=3999 STEPS=400 JOBS=1 MEM=0.2 bash scripts/step4_phase_a_batch.sh > /tmp/trial.log 2>&1
  cat /tmp/trial.log; cp /tmp/trial.log "$DEST/"
fi
[[ -f "$DEST/step4_phase_a_trial/seed3999/run_summary.json" ]] || stop "the trial run failed"
say "trial run OK: $(tr -d '\n' < "$DEST/step4_phase_a_trial/seed3999/run_summary.json")"

SEEDS="$(seq 4000 $((3999 + N)) | tr '\n' ' ')"; export SEEDS
say "starting $N runs, $JOBS side by side"
JOBS=$JOBS MEM=0.2 DEST="$DEST/step4_phase_a" bash scripts/step4_phase_a_batch.sh 2>&1 | while read -r line; do say "$line"; done
left=0; for s in $SEEDS; do [[ -f runs/step4_phase_a/seed$s/run_summary.json ]] || left=$((left + 1)); done
if [[ $left -gt 0 ]]; then  # most likely memory: once more, one at a time
  say "$left runs failed; trying them again one at a time"
  JOBS=1 MEM=0.5 DEST="$DEST/step4_phase_a" bash scripts/step4_phase_a_batch.sh 2>&1 | while read -r line; do say "$line"; done
fi
dirs=(); for s in $SEEDS; do [[ -f runs/step4_phase_a/seed$s/run_summary.json ]] && dirs+=("runs/step4_phase_a/seed$s"); done
[[ ${#dirs[@]} -ge 2 ]] || stop "fewer than 2 runs finished"
"$PY" analysis/step4_phase_a_report.py "${dirs[@]}" --out runs/step4_phase_a_report 2>&1 | tee /tmp/report.log
cp -r runs/step4_phase_a_report /tmp/report.log "$DEST/"
say "FINISHED: ${#dirs[@]} of $N runs; report copied"
release
