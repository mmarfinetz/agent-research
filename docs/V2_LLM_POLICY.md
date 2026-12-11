# Viability World II: LLM policy and LoRA genomes

Code: `agents/genome_lora.py`, `agents/llm_policy.py`, `agents/policy.py` (`LLMLogitPolicy`),
`agents/runner.py` (wiring), `analysis/llm_cpu_checks.py`, `analysis/bench_llm_policy.py`,
`scripts/gpu_runbook.sh`, `scripts/summarize_llm_smoke.py`, `configs/v2_2_llm_lora_smoke.yaml`.
Optional dependencies: `requirements-llm.txt`.

**Verification status.** The machine this was built on has no GPU. The reference
(`transformers`) backend, the genome backend, the runner wiring and hidden-state
capture were run on CPU with the real Qwen2.5-1.5B-Instruct weights. Every GPU path
(vLLM on CUDA, the GPU agreement and lifecycle tests, the benchmark table and the smoke
run) is **unverified** until `scripts/gpu_runbook.sh` is run. Sections that need it say
"pending GPU run". No GPU speed, memory or agreement figure appears in this document.

<!-- SECTIONS BELOW ARE FILLED IN FROM MEASURED RUNS -->
