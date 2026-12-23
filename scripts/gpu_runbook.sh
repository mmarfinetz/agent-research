#!/usr/bin/env bash
# GPU runbook for the Viability World II LLM policy (docs/V2_LLM_POLICY.md).
#
# Phase 2 steps were run on Colab on 2026-12-13. On Colab, mount Drive first (see "copy results to Google
# Drive" below) so results survive the runtime. Run on a Linux machine with one NVIDIA GPU, from the repo root:
#   bash scripts/gpu_runbook.sh            # all steps
#   STEPS="tests bench" bash scripts/gpu_runbook.sh
#
# Writes under runs/llm_gpu/, runs/bc_data/, runs/v2_2/llm_lora_smoke/ and runs/v2_2/llm_lora_bc_smoke/.
# Warm start: bc_data -> bc_train -> bc_probe -> bc_sigma -> choose BC_FOUNDER_SIGMA -> bc_lineage -> bc_summary.
set -euo pipefail

STEPS="${STEPS:-env cpu_tests tests bench probe bc_timing smoke summary bc_data bc_train bc_probe bc_sigma bc_lineage bc_summary heredity_runs heredity_score heredity_report llm_vs_proxy bc_epochs}"
BC_FOUNDER_SIGMA="${BC_FOUNDER_SIGMA:-0.02}"   # set from the bc_sigma re-sweep before bc_lineage
PROBE_DIR="${PROBE_DIR:-analysis/llm_probe_c134}"   # fixed probe states (states.json, states_reproduce.json)
VENV="${VENV:-.venv-llm}"
MODEL="${V2_LLM_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
OUT=runs/llm_gpu
mkdir -p "$OUT"
PY="$VENV/bin/python"
[[ "$VENV" == "system" ]] && PY=python3   # VENV=system: use the machine's python3 (fallback if venv creation fails)

has_step() { [[ " $STEPS " == *" $1 "* ]]; }

# ---------------------------------------------------------------- copy results to Google Drive
# Colab's local disk is lost when the runtime ends (Phase 2 files were lost this way), so after every step,
# after every heredity lineage and every scored lineage, and on exit (including a failing step), runs/ is copied
# to Drive. Mount Drive first, in a notebook cell:
#   from google.colab import drive; drive.mount('/content/drive')
# DRIVE_DIR: destination root (default /content/drive/MyDrive/agent-research-runs). Set DRIVE_DIR="" to turn
# copying off. Each invocation gets its own folder <UTC start>_<commit>, so runs never overwrite each other.
# Per-genome adapters (<run>/adapters/, 4.4 MB for each agent alive at the end) are not copied: scoring rebuilds
# them from the seed chains in genomes.csv. The BC adapters (bc_adapter*) are copied. COPY_ADAPTERS=1 copies
# everything; use it for genomes that seed chains cannot rebuild.
# To resume after a lost runtime, copy the old folder's lineages back before heredity_runs. Finished lineages and
# finished scores are skipped:
#   mkdir -p runs/v2_2 && cp -r /content/drive/MyDrive/agent-research-runs/<old folder>/runs/v2_2/. runs/v2_2/
DRIVE_DIR="${DRIVE_DIR-/content/drive/MyDrive/agent-research-runs}"
RUN_STAMP="${RUN_STAMP:-$(date -u +%Y%m%dT%H%M%SZ)_$(git rev-parse --short HEAD 2>/dev/null || echo nogit)}"  # set once to share a folder
DRIVE_DEST=""
if [[ -n "$DRIVE_DIR" ]]; then
  if [[ -d "$(dirname "$DRIVE_DIR")" ]]; then
    DRIVE_DEST="$DRIVE_DIR/$RUN_STAMP"
    mkdir -p "$DRIVE_DEST"
    echo "== results will be copied to $DRIVE_DEST after every step =="
  else
    echo "WARNING: $(dirname "$DRIVE_DIR") not found (Drive not mounted?); results stay on local disk only." >&2
    echo "         Mount it in a notebook cell, or set DRIVE_DIR=\"\" to silence this." >&2
  fi
fi
COMPLETED_STEPS=""
COPY_ADAPTERS="${COPY_ADAPTERS:-0}"

copy_runs() {
  local skip=()
  [[ "$COPY_ADAPTERS" == "1" ]] || skip=(--exclude='*/adapters')
  mkdir -p "$DRIVE_DEST/runs" || return 1
  if command -v rsync >/dev/null 2>&1; then
    rsync -a ${skip[@]+"${skip[@]}"} runs/ "$DRIVE_DEST/runs/"
  else
    tar -C runs ${skip[@]+"${skip[@]}"} -cf - . | tar -C "$DRIVE_DEST/runs" -xf -
  fi
}

sync_to_drive() {  # $1: step name (or "exit"); $2: "partial" if the step is not finished yet
  [[ -z "$DRIVE_DEST" ]] && return 0
  [[ "$1" != "exit" && "${2:-}" != "partial" ]] && COMPLETED_STEPS="$COMPLETED_STEPS $1"
  mkdir -p runs
  {
    echo "commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "uncommitted changes: $(git status --porcelain 2>/dev/null | wc -l)"
    echo "steps requested: $STEPS"
    echo "steps completed:$COMPLETED_STEPS"
    echo "last sync: $(date -u +%Y-%m-%dT%H:%M:%SZ) after: $1"
  } > runs/drive_manifest.txt
  if copy_runs; then echo "== copied runs/ to $DRIVE_DEST (after $1) =="
  else echo "WARNING: copy to Drive failed after $1" >&2; fi
}
trap 'sync_to_drive exit' EXIT

# Used as `command || finished <file>`: accept a failed command if it wrote the file it writes last. A process that
# hangs while exiting stops itself with status 1 after 2 minutes (agents/runner.py, finish_process).
finished() {
  [[ -f "$1" ]] || return 1
  echo "WARNING: the last command failed after writing $1; its results are complete, continuing" >&2
}

# Pre-flight: every step except env needs the LLM environment. Stop at once with a clear message instead of
# letting each step fail on an import (2026-12-22: an empty venv made notebook cells 7-10 all fail on "import numpy").
if [[ " $STEPS " != *" env "* && "${SKIP_PREFLIGHT:-0}" != "1" ]]; then
  if ! "$PY" -c "import numpy, pandas, torch, transformers, peft, safetensors" >/dev/null 2>&1; then
    echo "ERROR: $PY cannot import the LLM environment (numpy/pandas/torch/transformers/peft/safetensors)." >&2
    echo "       Run STEPS=env first and check its output and $OUT/env.log (or use VENV=system)." >&2
    exit 1
  fi
fi


# GNU time (/usr/bin/time -v: wall clock and peak memory) is used by the lineage steps; install it up front.
if [[ ! -x /usr/bin/time ]]; then
  echo "== installing GNU time =="
  if [[ $(id -u) -eq 0 ]]; then apt-get update -qq && apt-get install -y -qq time
  else sudo apt-get update -qq && sudo apt-get install -y -qq time; fi
fi
/usr/bin/time --version 2>&1 | head -n 1

if has_step env; then
  echo "== environment (full log: $OUT/env.log) =="
  : > "$OUT/env.log"
  if [[ "$VENV" == "system" ]]; then
    python3 -m pip install -r requirements-llm.txt 2>&1 | tee -a "$OUT/env.log"
  else
    venv_ok() { [[ -x "$VENV/bin/python" ]] && "$VENV/bin/python" -m pip --version >/dev/null 2>&1; }
    if ! venv_ok; then
      rm -rf "$VENV"
      python3 -m venv "$VENV" 2>&1 | tee -a "$OUT/env.log" || true
    fi
    if ! venv_ok; then
      # Some images (Colab) lack ensurepip: venv then creates bin/python but no pip. Bootstrap pip instead.
      echo "venv has no pip (ensurepip unavailable); rebuilding it without pip and bootstrapping get-pip.py" | tee -a "$OUT/env.log"
      rm -rf "$VENV"
      python3 -m venv --without-pip "$VENV" 2>&1 | tee -a "$OUT/env.log"
      curl -fsSL https://bootstrap.pypa.io/get-pip.py -o "$OUT/get-pip.py"
      "$VENV/bin/python" "$OUT/get-pip.py" 2>&1 | tee -a "$OUT/env.log"
    fi
    if ! venv_ok; then
      echo "ERROR: could not make a working venv at $VENV (see $OUT/env.log). Rerun with VENV=system." >&2
      exit 1
    fi
    "$VENV/bin/python" -m pip install --upgrade pip 2>&1 | tee -a "$OUT/env.log"
    "$VENV/bin/python" -m pip install -r requirements-llm.txt 2>&1 | tee -a "$OUT/env.log"
  fi
  "$PY" -c 'import json, platform, numpy, pandas, torch, transformers, peft, safetensors, vllm; print(json.dumps({"python": platform.python_version(), "numpy": numpy.__version__, "pandas": pandas.__version__, "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__, "peft": peft.__version__, "safetensors": safetensors.__version__, "vllm": vllm.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}, indent=1))' | tee "$OUT/versions.json"
  nvidia-smi | tee "$OUT/nvidia_smi.txt"
  # Download model once (also confirms the name resolves).
  "$PY" -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL'))"
  echo "== environment OK =="
  sync_to_drive env
fi

if has_step cpu_tests; then
  echo "== full unittest suite (CPU tests + GPU tests) in the LLM env =="
  "$PY" -m unittest discover -s tests -v 2>&1 | tee "$OUT/unittest_all.log" | tail -n 5
  sync_to_drive cpu_tests
fi

if has_step tests; then
  echo "== GPU tests only =="
  "$PY" -m unittest discover -s tests -p "test_v2_llm_gpu.py" -v 2>&1 | tee "$OUT/unittest_gpu.log" | tail -n 5
  cat "$OUT/agreement.json" "$OUT/lifecycle.json" || true
  sync_to_drive tests
fi

if has_step bench; then
  echo "== benchmark =="
  "$PY" analysis/bench_llm_policy.py --backend both --pops 4,8,16 --steps 60 --warmup 5 \
      --out "$OUT/bench.json" 2>&1 | tee "$OUT/bench.log"
  "$PY" analysis/bench_llm_policy.py --backend vllm --pops 16 --steps 60 --warmup 5 \
      --section-order observation_first --out "$OUT/bench_vllm_obs_first.json" 2>&1 | tee "$OUT/bench_obs_first.log"
  sync_to_drive bench
fi

if has_step probe; then
  echo "== competence probe on GPU (bf16; the 200 states in $PROBE_DIR/states.json) =="
  mkdir -p "$OUT/probe"
  cp "$PROBE_DIR/states.json" "$OUT/probe/states.json"
  "$PY" analysis/llm_competence_probe.py --stage score --dtype bfloat16 --device cuda --tag gpu_qwen15_bf16 \
      --out-dir "$OUT/probe" 2>&1 | tee "$OUT/probe.log"
  sync_to_drive probe
fi

if has_step bc_timing; then
  echo "== behaviour-cloning step timing (LoRA r8 q,v; bf16; batch 1) =="
  "$PY" analysis/llm_bc_step_timing.py --device cuda --dtypes bfloat16 --n 8 --out "$OUT/bc_step_timing.json" \
      2>&1 | tee "$OUT/bc_timing.log"
  sync_to_drive bc_timing
fi

if has_step smoke; then
  echo "== smoke lineage run (vLLM + LoRA genomes) =="
  /usr/bin/time -v "$PY" -m agents.runner --config configs/v2_2_llm_lora_smoke.yaml \
      2>&1 | tee "$OUT/smoke.log"
  sync_to_drive smoke
fi

if has_step summary; then
  echo "== smoke-run log summary =="
  "$PY" scripts/summarize_llm_smoke.py runs/v2_2/llm_lora_smoke | tee "$OUT/smoke_summary.json"
  sync_to_drive summary
fi

if has_step bc_data; then
  echo "== behaviour-cloning data: 20k train / 2k val, CalibrationPolicy at ceilings 0.8-1.5 (CPU) =="
  "$PY" analysis/llm_bc_data.py --out runs/bc_data --manifest-copy "$OUT/bc_data_manifest.json" 2>&1 | tee "$OUT/bc_data.log"
  # analysis/llm_bc/manifest.json (committed) records the SHA-256 of the files generated by the author.
  "$PY" -c 'import json; a=json.load(open("analysis/llm_bc/manifest.json")); b=json.load(open("runs/llm_gpu/bc_data_manifest.json")); [print(s, "sha256 matches committed manifest:", a["splits"][s]["sha256"]==b["splits"][s]["sha256"]) for s in ("train","val")]'
  sync_to_drive bc_data
fi

if has_step bc_train; then
  echo "== behaviour-cloning training (one shared LoRA, bf16, 1 epoch) =="
  "$PY" analysis/llm_bc_train.py --data runs/bc_data --out "$OUT/bc_adapter" --device cuda 2>&1 | tee "$OUT/bc_train.log"
  sync_to_drive bc_train
fi

if has_step bc_probe; then
  echo "== competence probe: base, BC adapter, 3 founders and 2 children around it (sigma $BC_FOUNDER_SIGMA) =="
  mkdir -p "$OUT/probe_bc"
  cp "$PROBE_DIR/states.json" "$PROBE_DIR/states_reproduce.json" "$OUT/probe_bc/"
  for f in states.json states_reproduce.json; do
    "$PY" analysis/llm_competence_probe.py --stage score --dtype bfloat16 --device cuda --out-dir "$OUT/probe_bc" \
        --states-file "$f" --tag "bc_${f%.json}" --founder-base "$OUT/bc_adapter" --founder-sigma "$BC_FOUNDER_SIGMA" \
        2>&1 | tee -a "$OUT/bc_probe.log"
  done
  sync_to_drive bc_probe
fi

if has_step bc_sigma; then
  echo "== founder_sigma re-sweep around the BC adapter (TV vs BC, between founders, label mass, competence) =="
  mkdir -p "$OUT/probe_bc_sigma"
  cp "$PROBE_DIR/states.json" "$OUT/probe_bc_sigma/"
  for s in 0.005 0.01 0.02 0.04; do
    "$PY" analysis/llm_competence_probe.py --stage score --dtype bfloat16 --device cuda --out-dir "$OUT/probe_bc_sigma" \
        --tag "bc_sigma_$s" --founder-base "$OUT/bc_adapter" --founder-sigma "$s" --n-founders 3 --n-children 2 \
        2>&1 | tee -a "$OUT/bc_sigma.log"
  done
  sync_to_drive bc_sigma
fi

if has_step bc_lineage; then
  echo "== short lineage run from BC founders (founder_sigma $BC_FOUNDER_SIGMA, 1 episode = 400 steps on c134_r00) =="
  "$PY" -c "import json; c=json.load(open('configs/v2_2_llm_lora_bc_smoke.yaml')); c['harness']['genome']['founder_base']='$OUT/bc_adapter'; c['harness']['genome']['founder_sigma']=float('$BC_FOUNDER_SIGMA'); json.dump(c, open('$OUT/bc_lineage_config.json','w'), indent=2)"
  /usr/bin/time -v "$PY" -m agents.runner --config "$OUT/bc_lineage_config.json" 2>&1 | tee "$OUT/bc_lineage.log"
  sync_to_drive bc_lineage
fi

if has_step bc_summary; then
  echo "== BC lineage-run log summary =="
  "$PY" scripts/summarize_llm_smoke.py runs/v2_2/llm_lora_bc_smoke | tee "$OUT/bc_lineage_summary.json"
  sync_to_drive bc_summary
fi

# ---------------------------------------------------------------- heredity measurement (needs bc_adapter)
# 2,000-step lineages on the working baseline (c134_r00 since 2026-12-22; episodes = 2000 // max_steps) from BC
# founders: founder_sigma 0.02 (seeds 1000-1004) and 0.01 (seeds 1000-1002). Each run dir gets config.json (the
# exact config) for rebuilding genomes and reports. Phase 2 (c044_r08) used HER=runs/v2_2/heredity,
# PROBE_DIR=analysis/llm_probe and configs/v2_2_llm_lora_smoke_c044.yaml's ecology.
HEREDITY_RUNS="${HEREDITY_RUNS:-0.02:1000 0.02:1001 0.02:1002 0.02:1003 0.02:1004 0.01:1000 0.01:1001 0.01:1002}"
HER="${HER:-runs/v2_2/heredity_c134}"
PROXY_RUNS="${PROXY_RUNS:-analysis/calibration_v2/round3_teacher/heldout_runs.csv}"
PROXY_CONFIG="${PROXY_CONFIG:-c134_r00}"

if has_step heredity_runs; then
  echo "== heredity lineage runs (vLLM + BC founders), 2,000 steps each =="
  for spec in $HEREDITY_RUNS; do
    sigma="${spec%%:*}"; seed="${spec##*:}"; dir="$HER/sigma${sigma}_seed${seed}"
    if [[ -f "$dir/run_summary.json" ]]; then echo "skip $dir (done)"; continue; fi
    mkdir -p "$dir"
    "$PY" -c "import json; c=json.load(open('configs/v2_2_llm_lora_bc_smoke.yaml')); c['seed']=int('$seed'); c['output_dir']='$dir'; c['run']={'episodes': max(1, 2000 // int(c['env']['max_steps']))}; g=c['harness']['genome']; g['founder_base']='$OUT/bc_adapter'; g['founder_sigma']=float('$sigma'); g['keep_adapter_files']=False; json.dump(c, open('$dir/config.json','w'), indent=2)"
    /usr/bin/time -v "$PY" -m agents.runner --config "$dir/config.json" 2>&1 | tee "$dir/runner.log" \
        || finished "$dir/run_summary.json"
    sync_to_drive "heredity_runs: $(basename "$dir")" partial
  done
  sync_to_drive heredity_runs
fi

if has_step heredity_score; then
  echo "== rebuild every genome from its seed chain and score it on the 200 probe states ($PROBE_DIR) =="
  : > "$OUT/heredity_score.log"
  for dir in "$HER"/sigma*_seed*; do  # one engine start per lineage, so each one's scores are copied when done
    if [[ -f "$dir/genome_probs.npz" ]]; then echo "skip $dir (scored)"; continue; fi
    "$PY" analysis/llm_heredity_tv.py --stage score --runs "$dir" --backend vllm --dtype bfloat16 \
        --states "$PROBE_DIR/states.json" --batch-adapters 16 2>&1 | tee -a "$OUT/heredity_score.log" \
        || finished "$dir/genome_scoring.json"
    sync_to_drive "heredity_score: $(basename "$dir")" partial
  done
  sync_to_drive heredity_score
fi

if has_step heredity_report; then
  echo "== heredity TV (bootstrap 95% CI across seeds) and per-run ecology =="
  g02=$(ls -d $HER/sigma0.02_seed* 2>/dev/null | paste -sd, -); g01=$(ls -d $HER/sigma0.01_seed* 2>/dev/null | paste -sd, -)
  groups=(); [[ -n "$g02" ]] && groups+=("sigma0.02=$g02"); [[ -n "$g01" ]] && groups+=("sigma0.01=$g01")
  "$PY" analysis/llm_heredity_tv.py --stage analyze --groups "${groups[@]}" --out "$OUT/heredity" \
      2>&1 | tee "$OUT/heredity_tv.log"
  "$PY" analysis/lineage_run_report.py $(ls -d $HER/sigma*_seed*) --out "$OUT/heredity/lineage_report.csv" \
      | tee "$OUT/heredity/lineage_report.json"
  for d in $HER/sigma*_seed*; do echo "$d $(cat $d/genome_scoring.json | tr -d '\n ')"; done | tee "$OUT/heredity/scoring_times.txt"
  sync_to_drive heredity_report
fi

if has_step llm_vs_proxy; then
  echo "== LLM lineage ecology vs the BC-teacher proxy on the same config ($PROXY_CONFIG) =="
  mkdir -p "$OUT/heredity"
  "$PY" analysis/compare_llm_vs_proxy.py $(ls -d $HER/sigma*_seed*) --proxy-runs "$PROXY_RUNS" --config-id "$PROXY_CONFIG" \
      --out "$OUT/heredity/llm_vs_proxy" 2>&1 | tee "$OUT/heredity/llm_vs_proxy.txt"
  sync_to_drive llm_vs_proxy
fi

# ---------------------------------------------------------------- BC epochs (the 1-epoch adapter is not touched)
if has_step bc_epochs; then
  echo "== BC adapters trained for 2 and 3 epochs (same data; separate dirs), probed as model 'bc' =="
  mkdir -p "$OUT/probe_bc_epochs"
  cp "$PROBE_DIR/states.json" "$PROBE_DIR/states_reproduce.json" "$OUT/probe_bc_epochs/"
  for e in 2 3; do
    if [[ ! -f "$OUT/bc_adapter_e$e/bc_metrics.json" ]]; then
      "$PY" analysis/llm_bc_train.py --data runs/bc_data --out "$OUT/bc_adapter_e$e" --epochs "$e" --device cuda \
          2>&1 | tee "$OUT/bc_train_e$e.log"
    fi
  done
  for a in bc_adapter bc_adapter_e2 bc_adapter_e3; do
    for f in states states_reproduce; do
      "$PY" analysis/llm_competence_probe.py --stage score --dtype bfloat16 --device cuda --out-dir "$OUT/probe_bc_epochs" \
          --states-file "$f.json" --tag "${a}_$f" --founder-base "$OUT/$a" --n-founders 0 --n-children 0 \
          2>&1 | tee -a "$OUT/bc_epochs_probe.log"
    done
  done
  P="$OUT/probe_bc_epochs"
  "$PY" analysis/bc_epochs_report.py "e1=$OUT/bc_adapter:$P/bc_adapter_states_summary.json:$P/bc_adapter_states_reproduce_summary.json" \
      "e2=$OUT/bc_adapter_e2:$P/bc_adapter_e2_states_summary.json:$P/bc_adapter_e2_states_reproduce_summary.json" \
      "e3=$OUT/bc_adapter_e3:$P/bc_adapter_e3_states_summary.json:$P/bc_adapter_e3_states_reproduce_summary.json" \
      --out "$OUT/bc_epochs_report.csv" | tee "$OUT/bc_epochs_report.json"
  sync_to_drive bc_epochs
fi
