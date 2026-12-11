#!/usr/bin/env bash
# GPU runbook for the Viability World II LLM policy (docs/V2_LLM_POLICY.md).
#
# Not yet run on a GPU by its author. Run on a Linux machine with one NVIDIA GPU, from the repo root:
#   bash scripts/gpu_runbook.sh            # all steps
#   STEPS="tests bench" bash scripts/gpu_runbook.sh
#
# Writes everything under runs/llm_gpu/ (logs, JSON results) and runs/v2_2/llm_lora_smoke/.
set -euo pipefail

STEPS="${STEPS:-env cpu_tests tests bench probe bc_timing smoke summary}"
VENV="${VENV:-.venv-llm}"
MODEL="${V2_LLM_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
OUT=runs/llm_gpu
mkdir -p "$OUT"
PY="$VENV/bin/python"

has_step() { [[ " $STEPS " == *" $1 "* ]]; }

if has_step env; then
  echo "== environment =="
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install --upgrade pip
  "$VENV/bin/pip" install -r requirements-llm.txt
  "$PY" - <<'EOF' | tee "$OUT/versions.json"
import json, platform, torch, transformers, peft, safetensors, vllm
print(json.dumps({"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                  "transformers": transformers.__version__, "peft": peft.__version__,
                  "safetensors": safetensors.__version__, "vllm": vllm.__version__,
                  "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}, indent=1))
EOF
  nvidia-smi | tee "$OUT/nvidia_smi.txt"
  # Download model once (also confirms the name resolves).
  "$PY" -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL'))"
fi

if has_step cpu_tests; then
  echo "== full unittest suite (CPU tests + GPU tests) in the LLM env =="
  "$PY" -m unittest discover -s tests -v 2>&1 | tee "$OUT/unittest_all.log" | tail -n 5
fi

if has_step tests; then
  echo "== GPU tests only =="
  "$PY" -m unittest discover -s tests -p "test_v2_llm_gpu.py" -v 2>&1 | tee "$OUT/unittest_gpu.log" | tail -n 5
  cat "$OUT/agreement.json" "$OUT/lifecycle.json" || true
fi

if has_step bench; then
  echo "== benchmark =="
  "$PY" analysis/bench_llm_policy.py --backend both --pops 4,8,16 --steps 60 --warmup 5 \
      --out "$OUT/bench.json" 2>&1 | tee "$OUT/bench.log"
  "$PY" analysis/bench_llm_policy.py --backend vllm --pops 16 --steps 60 --warmup 5 \
      --section-order observation_first --out "$OUT/bench_vllm_obs_first.json" 2>&1 | tee "$OUT/bench_obs_first.log"
fi

if has_step probe; then
  echo "== competence probe on GPU (bf16; the same 200 states as analysis/llm_probe/states.json) =="
  mkdir -p "$OUT/probe"
  cp analysis/llm_probe/states.json "$OUT/probe/states.json"
  "$PY" analysis/llm_competence_probe.py --stage score --dtype bfloat16 --device cuda --tag gpu_qwen15_bf16 \
      --out-dir "$OUT/probe" 2>&1 | tee "$OUT/probe.log"
fi

if has_step bc_timing; then
  echo "== behaviour-cloning step timing (LoRA r8 q,v; bf16; batch 1) =="
  "$PY" analysis/llm_bc_step_timing.py --device cuda --dtypes bfloat16 --n 8 --out "$OUT/bc_step_timing.json" \
      2>&1 | tee "$OUT/bc_timing.log"
fi

if has_step smoke; then
  echo "== smoke lineage run (vLLM + LoRA genomes) =="
  /usr/bin/time -v "$PY" -m agents.runner --config configs/v2_2_llm_lora_smoke.yaml \
      2>&1 | tee "$OUT/smoke.log"
fi

if has_step summary; then
  echo "== smoke-run log summary =="
  "$PY" scripts/summarize_llm_smoke.py runs/v2_2/llm_lora_smoke | tee "$OUT/smoke_summary.json"
fi
