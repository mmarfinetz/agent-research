# Viability World II: LLM policy and LoRA genomes

Code: `agents/genome_lora.py`, `agents/llm_policy.py`, `agents/policy.py` (`LLMLogitPolicy`),
`agents/runner.py` (wiring), `analysis/llm_cpu_checks.py`, `analysis/llm_vllm_cpu_check.py`,
`analysis/llm_competence_probe.py`, `analysis/llm_bc_step_timing.py`, `analysis/bench_llm_policy.py`,
`scripts/gpu_runbook.sh`, `scripts/summarize_llm_smoke.py`, `configs/v2_2_llm_lora_smoke.yaml`.
Optional dependencies: `requirements-llm.txt`.

**Verification status.** The machine this was built on has no GPU. Everything below marked *measured*
was run on CPU, an Intel Xeon @ 2.10 GHz with 4 threads, AVX-512 and AMX-bf16, and 15.7 GB RAM, with the
real Qwen2.5-1.5B-Instruct weights. Every GPU path is **unverified** until `scripts/gpu_runbook.sh` is run:
vLLM on CUDA, the GPU agreement/lifecycle/smoke tests, the benchmark table, GPU timing of the probe and of
BC training, and the smoke run. Those sections say "pending GPU run". No GPU speed, memory or agreement figure
appears here.

**Hardware change.** All CPU timings in this document were measured on the first VM: Xeon @ 2.10 GHz with
AMX-bf16. This session's VM was later replaced by a Xeon @ 2.80 GHz with AVX-512 but no AMX and no
AVX-512-bf16. On it, bf16 scoring of the 1.5B model took 26–29 s per state (8-state code-path check with
`--founder-base`), against 2.0 s on the first VM. Timings are machine-specific. Neither machine is a GPU.

## Versions (measured environments)

| Environment | torch | transformers | peft | vllm | safetensors |
|---|---|---|---|---|---|
| reference (`llm_cpu_checks`, probe, BC timing) | 2.15.0+cpu | 5.27.1 | 0.22.0 | — | 0.8.0 |
| vLLM CPU (`llm_vllm_cpu_check`) | 2.14.0+cpu | 5.25.1 | 0.22.0 | 0.35.0 (official CPU wheel) | — |

`requirements-llm.txt` pins vllm 0.35.0, transformers 5.25.1 and peft 0.22.0 (the vLLM environment's set).

## Design

- **Policy.** `LLMLogitPolicy` sees only the rendered text prompt. It never reads views (tested). The
  prompt is wrapped in the model's chat template, with the assistant turn opened by `Action:`. The policy is
  the softmax over the label tokens' next-token log-probabilities, renormalised over legal actions, at
  temperature 1. Label mass (total probability on the label tokens) is logged every step and never hidden.
- **Labels (Qwen2.5 tokenizer, measured).** `" N"` 451, `" E"` 468, `" S"` 328, `" W"` 467, `" F"` 434,
  `" G"` 479, `" Z"` 1863, `" R"` 431, `"0"`–`"3"` 15–18. The digits have no leading-space form as a single
  token (`" 0"` = [220, 15]), so `label_mode=auto_space` uses the leading-space form where it is a single
  token. The bare-space token 220 is logged as a diagnostic.
- **Genomes.** Each genome is a LoRA adapter: rank 8, alpha 16, on q_proj and v_proj, 1,089,536 parameters
  for Qwen2.5-1.5B. It is stored as a seed chain and rebuilt deterministically by replaying PCG64 draws.
  Founder: A and B ~ N(0, founder_sigma²). Child: parent + N(0, mutation_sigma²). Adapters are written as
  PEFT folders only while their genome is alive. Their keys and shapes match PEFT's own save exactly
  (112 tensors).
- **Backends.** `TransformersScorer` is the reference. It runs PEFT mixed-adapter batches via
  `adapter_names`, with left padding and explicit position ids, and computes logits for the last position
  only. `VLLMScorer` is the production backend: one engine with LoRA and prefix caching. Adapters are added
  and removed through `llm_engine.add_lora`/`remove_lora` as genomes are born and die, with no engine restart.
- **Log-prob method (vLLM 0.35, verified in the installed source and by agreement below).**
  `SamplingParams(max_tokens=1, logprob_token_ids=<label + extra ids>)` with `logprobs_mode="raw_logprobs"`
  returns `log_softmax(raw logits)` over the full vocabulary, at exactly the requested ids (up to 256 ids, not
  limited by `max_logprobs`).
- **Hidden-state capture.** Every captured layer is the last-token residual stream **before the final norm**
  (`HIDDEN_CONVENTION = "pre_final_norm_residual"`; 0 = embeddings, l = output of decoder layer l). Measured:
  Hugging Face's `hidden_states[-1]` is the final norm's *output*. `lm_head` applied to it reproduces the
  logits exactly (max abs diff 0.0), and it differs from `norm(hidden_states[-2])` by up to 130.4, so the scorer
  takes the final norm's *input* with a pre-hook for the last layer. Unit test: every captured layer equals the
  pre-norm stream, and norm(captured last layer) = HF `hidden_states[-1]`. Each `.npz` file stores
  `convention` per layer. Capture is in the reference backend only; vLLM does not expose it.

## CPU measurements (Qwen2.5-1.5B-Instruct, measured)

### Correctness

| Check | Result |
|---|---|
| Adapter round trip (seed-chain replay vs weights PEFT loaded) | max abs err 0.0 |
| Mixed-adapter batch vs one prompt at a time (fp32, 8 prompts) | max |Δ log-prob| 2.3e-5, max |Δ prob| 1.6e-6 |
| **vLLM vs transformers** (fp32, CPU, 8 prompts, base + 5 adapters mixed) | max |Δ prob| **4.2e-6**, max |Δ label log-prob| 6.5e-5, max |Δ label mass| 1.5e-6; all finite |
| Label mass, leading-space labels (base, 8 prompts) | mean 0.998, min 0.997 |
| Label mass, no-space labels | mean 3.7e-7 (no-space labels are unusable) |
| Last-position-only logits vs full logits (tiny model, padded batch) | max |Δ log-prob| 2.6e-7 |

### vLLM adapter lifecycle on the real runner (CPU, fp32; `analysis/llm_cpu_checks/vllm_cpu_lifecycle.json`)

Forced-turnover harness: 3 founders, max_age 12, extra food. Actions come from CalibrationPolicy so that
births happen. With the base model's own actions there were 0 births in 9 steps. vLLM still scores every
agent every step, so adapters are synced and used exactly as in a real run.

| Steps | Births | Deaths | Adapters added | Adapters removed | Registry = live genomes every step | Max adapters in engine | After final release | Prefix-cache hit rate |
|---|---|---|---|---|---|---|---|---|
| 30 | 14 | 12 | 17 | 11 | yes (30/30) | 6 | 0 | 0.384 |

The one death not yet released at the end occurred on the last step. Release happens on the next policy call.
Wall clock 1,290 s.

### Founder and mutation scale (8 prompts from a round-1 homeostatic run; TV = total variation of the policy)

| founder_sigma | TV founder vs base | TV between founders | min label mass | adapter L2 norm |
|---|---|---|---|---|
| 0.005 | 0.007 | 0.013 | 0.997 | 5.2 |
| 0.01 | 0.029 | 0.051 | 0.997 | 10.4 |
| **0.02** | 0.114 | 0.192 | 0.996 | 20.9 |
| 0.04 | 0.330 | 0.304 | 0.852 | 41.7 |

| mutation_sigma (founder 0.02) | TV child vs parent | parent–child L2 distance (expected σ√n) |
|---|---|---|
| 0.001 | 0.005 | 1.0435 (1.0438) |
| **0.002** | 0.010 | 2.0871 (2.0876) |
| 0.005 | 0.026 | 5.2177 (5.2190) |

Defaults: founder_sigma 0.02, the largest tested value that keeps label mass ≥ 0.996, and mutation_sigma
0.002, about 5% of between-founder TV. Re-measured on the probe states below.

### Speed and storage on this CPU (not a GPU figure)

| Measurement | Value |
|---|---|
| Reference scorer, fp32, batch 1, ~826-token prompts (first CPU-check run) | 22.6 s / agent-step |
| Reference scorer, fp32, batch 1 (vLLM-check reference subprocess, 8 prompts) | 6.7 s / agent-step |
| Reference scorer, fp32, batches of 4 (first CPU-check run) | 79.5 s / agent-step |
| vLLM CPU, fp32 (8 prompts incl. adapter load) | 9.2 s / agent-step |
| Forward, ~1,090-token probe prompt, bf16 / fp32 (`bc_step_timing.json`) | 1.94 s / 6.47 s |
| LoRA training step (fwd + bwd + AdamW, batch 1), bf16 / fp32 | 4.31 s / 15.85 s (2.2× / 2.5× forward) |
| Hidden capture, 4 layers, float16, compressed | 11,624 bytes / agent-step |

The two fp32 batch-1 figures (22.6 s and 6.7 s) differ by 3.4×. The cause is not established: other jobs
shared the CPU at times, and the first run predates the last-position-only change. The batch-4 slowdown is
also unexplained. At the fastest measured CPU rate, 1.94 s per agent-step in bf16, one c044_r08 run of 23,464.2 agent-steps
(held-out mean) would take 12.6 CPU-hours. CPU is not a practical way to run lineages.

## Competence probe (blocker check before any GPU run)

Code: `analysis/llm_competence_probe.py`; data and results in `analysis/llm_probe/`. All values measured on CPU.

**States.**
- 200 states from 5 CalibrationPolicy lineage runs of the smoke config: c044_r08 ecology, `memory_first`,
  memory 8. Seeds 5000–5004, 10 episodes each, every live agent every 10th step, a pool of 11,287.
- Stratified 25 per cell: energy bin [0,0.4), [0.4,0.8), [0.8,1.2), [1.2,1.5] × food on own cell yes/no. The
  smallest pool cell had 515 states.
- R is legal in only 7 of the 200, so 25 more reproduce-legal states were drawn from the same pool, which held
  344 such states. P(reproduce | legal) below uses those 25.

**Probabilities.** The policy's own: label log-probabilities, renormalised over legal actions, at temperature
1, from `TransformersScorer`. Founders are drawn at founder_sigma 0.02 and children of founder 0 at
mutation_sigma 0.002, genome seed 0. Prompts average 1,091 tokens (max 1,136).

**Prompt check (item 2).** All 11,287 pooled prompts contain the forage rule ("F: if there is food on your
cell, eat it and gain 0.5163 energy …") and the "Food on your cell:" line. In every one the line matches the
true state. No rules gap was found, so the rules were not changed and no re-run was needed.

| Model | P(F \| food on own cell) | P(F \| no food on own cell) | P(toward nearest food) ¹ | P(toward \| move) ¹ | P(R \| R legal) ² | Label mass mean (min) |
|---|---|---|---|---|---|---|
| *chance (uniform over legal actions)* | *0.096* | — | *0.152* | *0.394 (uniform over legal moves)* | *0.087* | — |
| 1.5B base, bf16 | 0.004 | 0.008 | 0.390 | 0.397 | 0.016 | 0.9989 (0.9979) |
| 1.5B base, fp32 | 0.004 | 0.007 | 0.391 | — | 0.010 ³ | 0.9990 |
| 1.5B founder 0 / 1 / 2 | 0.009 / 0.012 / 0.003 | 0.014 / 0.023 / 0.005 | 0.388 / 0.366 / 0.387 | 0.399 / 0.379 / 0.391 | 0.036 / 0.038 / 0.016 | ≥ 0.9987 (≥ 0.9976) |
| 1.5B child 0 / 1 of founder 0 | 0.009 / 0.010 | 0.014 / 0.016 | 0.386 / 0.384 | 0.397 / 0.397 | 0.038 / 0.042 | ≥ 0.9986 |
| **3B base, bf16** | **0.662** | 0.182 | 0.154 | 0.361 | 0.092 | 0.99997 (0.9998) |
| 3B founder 0 / 1 / 2 | 0.648 / 0.679 / 0.552 | 0.196 / 0.169 / 0.204 | 0.206 / 0.166 / 0.197 | 0.347 / 0.361 / 0.362 | 0.039 / 0.060 / 0.068 | ≥ 0.99995 |

¹ States with no food on the own cell and at least one visible food cell (92 of 200). "Toward" counts legal
moves that reduce the Manhattan distance to a nearest visible food cell. The move-conditional value is
compared with uniform over legal moves.
² On the 25 reproduce-legal states.
³ fp32 was run on the 200-state set only, where R is legal in 7 states.

Mean action probabilities over the 200 states, in the order N E S W F G Z R:
- 1.5B base: 0.25, 0.24, 0.33, 0.16, 0.006, 0.006, 0.002, 0.0004. It almost always moves.
- 3B base: 0.08, 0.04, 0.04, 0.14, 0.42, 0.17, 0.12, 0.002. It forages often, and spends 17% on share (G).

By energy bin:
- 1.5B base, P(F | food): 0.002, 0.003, 0.007, 0.005 (lowest to highest energy).
- 3B base, P(F | food): 0.57, 0.68, 0.71, 0.69. The hungriest agents forage least.

**TV on these 200 states (re-measured).**
- 1.5B: founder vs base 0.076, between founders 0.108, child vs parent 0.023.
- 3B, at the same sigma: founder vs base 0.220, between founders 0.266.
- On the earlier 8 round-1 prompts, 1.5B gave 0.114, 0.192 and 0.010. The state set matters, and so does model
  size: the same sigma moves 3B much further.
- dtype: TV between bf16 and fp32 for the 1.5B base is 0.017 mean (0.041 max). The fp32 competence numbers
  match bf16.

**Speed (CPU, 4 threads, batch 1).**
- 1.5B: 2.0 s/state in bf16, 6.9 s in fp32.
- 3B: 3.4–3.7 s/state in bf16.

**Reading (measured).**
- 1.5B does not forage, does not reproduce and does not navigate.
  - P(F | food) is 0.004 against 0.096 for uniform-random over legal actions, and lower than P(F | no food).
  - P(toward | move) equals random movement (0.397 vs 0.394).
  - Founder noise at σ 0.02 leaves all three unchanged.
  - Founders would starve, as RandomPolicy does: 0.95 extinction on c044_r08 held-out seeds.
- 3B forages on food two-thirds of the time.
  - It also forages on empty cells (0.18) and shares (G) often.
  - It does not move toward food better than random (0.36 vs 0.39).
  - It reproduces at about chance (0.09 vs 0.087). Its founders are lower (0.04–0.07).
  - A scripted surrogate matched to these numbers was run on c044_r08: P(F) 0.66 on food and 0.18 off,
    P(G) 0.17, the rest random moves (see V2_CALIBRATION_MEMO.md, "Follow-ups").
    - With reproduce = 0 it went extinct in 20/20 runs at step 262, the age limit.
    - With the measured P(R | legal) = 0.092 it survived in 20/20 runs (median 15 generations, mean live
      19.4).
    - The 3B model itself was not run in a lineage.
- Neither model is competent enough to be a credible founder population without help. The warm start below
  addresses this.


## Behaviour-cloning warm start (trained on Colab; results under "Phase 2 results")

Goal: founders that forage, move toward food and reproduce from generation 0, with heritable variation
around that competence. Model: Qwen2.5-1.5B-Instruct. Data are generated and checked. Training, probing
and the lineage run are GPU runbook steps and have **not** been run.

| Piece | File | Status |
|---|---|---|
| Data generation | `analysis/llm_bc_data.py` → `runs/bc_data/{train,val}.jsonl`; manifest committed as `analysis/llm_bc/manifest.json` | **run on CPU** (423.9 s); deterministic (two small repeated runs gave identical bytes) |
| Training | `analysis/llm_bc_train.py` → `runs/llm_gpu/bc_adapter/` + `bc_metrics.json` | code-path unit test only (tiny random model, 2 steps); refuses CPU without `--allow-cpu` |
| Founders = BC + noise | `LoRAGenomeBackend(founder_base=…)` (`harness.genome.founder_base`) | implemented and tested: founder = BC + seed-chain noise; σ = 0 gives exactly BC; SHA-256 in each founder payload; rank, alpha, keys or shape mismatch raises |
| Probe of BC adapter and founders | `analysis/llm_competence_probe.py --founder-base` (scores `base`, `bc`, founders, children; TV vs BC) | pending GPU run |
| founder_sigma re-sweep | runbook `bc_sigma`: σ ∈ {0.005, 0.01, 0.02, 0.04}, 3 founders + 2 children each | pending GPU run |
| Short lineage run | `configs/v2_2_llm_lora_bc_smoke.yaml` (2 episodes = 400 steps); runbook `bc_lineage` sets `BC_FOUNDER_SIGMA` | pending GPU run; config checked on CPU with a fake adapter and a scripted policy (founders built from the adapter; births occur) |

Runbook order: `bc_data → bc_train → bc_probe → bc_sigma → choose BC_FOUNDER_SIGMA → bc_lineage → bc_summary`.

**Data (measured, `analysis/llm_bc/manifest.json`).**
- CalibrationPolicy lineage runs of the smoke config: c044_r08 ecology, `memory_first`, memory 8, rules
  on.
- Ceilings 0.8, 0.9, …, 1.5, 10 episodes (2,000 steps) per run.
- Train: 5 runs per ceiling, seeds 7000 + 100·i + k (40 runs, 1,497,979 agent-steps simulated).
- Val: 2 runs per ceiling, seeds 7500 + 100·i + k (16 runs, 599,801 agent-steps).
- These seeds are disjoint from search (0–9), held-out (1000–1019) and probe (5000–5004) seeds. The
  competence probe's states are therefore held out from BC training.
- Each prompt is rendered exactly as the runner renders it, and the label is the action the runner took.

**Sampling.**
- 2,000 successful reproduce actions first (10%; ones followed by a birth), spread evenly over ceilings.
- Then an even stratified draw over ceiling × energy bin × food on own cell, from the every-10th-step pool.
- **Failed reproduce attempts are dropped (`--failed-reproduce drop`, the default).** CalibrationPolicy
  attempts R whenever it is legal. At a full population the attempt fails and no cooldown starts. Measured:
  failed attempts were 81,322 of the regular pooled agent-steps (55%), and with them kept R made up 37% of the
  training labels (7,441 of 20,000, only 2,044 followed by a birth). `--failed-reproduce keep` restores them.

| Split | Examples | Forage on food | Move toward food | Wait | Reproduce (birth followed) | Signal | Move elsewhere | Food on own cell | File |
|---|---|---|---|---|---|---|---|---|---|
| train | 20,000 | 5,759 (28.8%) | 5,856 (29.3%) | 4,816 (24.1%) | 2,117 (10.6%) | 813 (4.1%) | 639 (3.2%) | 9,391 | 67.2 MB |
| val | 2,000 | 615 | 541 | 478 | 216 | 89 | 61 | 992 | 6.7 MB |

By ceiling, train has 2,197–2,634 examples per ceiling. By energy bin (low to high): 4,176, 4,514, 5,466,
5,844. Wait comes from ceilings below the agent's energy. It is the graded restraint described below.

**Target and loss.**
- Cross-entropy on the scripted action's label token, over the full vocabulary, at the position after
  `Action:`. The full-vocabulary loss keeps label mass high, unlike a loss renormalised over labels.
- The ceiling is not in the prompt. So for energy in (0.8, 1.5], identical prompts carry *wait* from some
  ceilings and *forage/seek* from others.
- The model therefore learns P(wait | energy) graded by the share of ceilings below that energy. This is
  deliberate: the population starts between restrained and greedy, and genome noise and selection can push
  it either way.
- The invasion test found selection on this trait to be weak (see V2_CALIBRATION_MEMO.md, "Commons tests").

**Adapter.**
- Same shape as the genomes (rank 8, alpha 16, q_proj and v_proj, 1,089,536 parameters), so it can serve
  as the founder mean.
- AdamW, lr 1e-4, 1 epoch, effective batch 16 by gradient accumulation, bf16.
- One shared adapter, trained once.

**Founders = BC adapter + noise (implemented).**
- `LoRAGenomeBackend(founder_base=<adapter dir>)` loads the BC tensors. Founder A and B = BC +
  N(0, founder_sigma²) from the seed chain.
- The payload records the BC adapter's SHA-256 and the distance to it. Children are unchanged
  (parent + N(0, mutation_sigma²)).
- `analysis/llm_bc_train.py` saves the adapter in float32 and checks that it loads as a founder base.
- founder_sigma must be re-swept around the BC adapter. Noise on a trained, non-zero adapter need not give
  the TV that 0.02 gives around the base model.

**Acceptance checks before any lineage run.**
- The competence probe on held-out states, from seeds disjoint from training:
  - P(forage | food on own cell) close to the rate in the BC labels. In the validation set, 615 of the 992
    examples with food on the agent's cell are forage (0.62). The mix of ceilings makes the rest mostly
    wait, so ≈ 0.98, CalibrationPolicy's rate at ceiling 1.5, is not the target. Also compare by energy bin.
  - P(toward food | move) above the uniform-move baseline.
  - P(reproduce | legal) well above chance.
  - Label mass ≥ 0.99.
- Then founder and mutation TV re-measured around the BC adapter.
- Then one GPU lineage run with the BC adapter alone (no noise), compared with CalibrationPolicy's held-out
  outcomes: extinction, lifespan, generations.

**Caveat.** BC copies a scripted heuristic. Later heredity results would then measure change away from a
scripted prior, not the model's own competence. That should be stated in any paper.

**Cost (inputs measured on this CPU; GPU time not measured).**

| Item | Basis | Cost |
|---|---|---|
| Data generation (56 runs, prompts rendered every agent-step) | measured | 423.9 s on 4 CPU workers |
| Training, CPU bf16, 20,000 examples, 1 epoch | 4.31 s / example measured (batch 1, ~1,090 tokens) | 86,200 s ≈ **23.9 CPU-hours** (4 threads) |
| Training, CPU fp32 | 15.85 s / example measured | ≈ 88 CPU-hours |
| Validation forward, 2,000 examples, bf16 | 1.94 s / example measured | ≈ 1.1 CPU-hours |
| Probe of the BC adapter + 3 founders, 200 states, bf16 | about 2.0 s / state / model, measured in the probe | 4 × 200 × 2.0 s ≈ 0.45 CPU-hours |
| Training on GPU | arithmetic, not a measurement: 2 × 1.31e9 non-embedding params × 1,090 tokens × 2.2 (train/forward ratio measured on CPU) ≈ 6.3e12 FLOP / example, ≈ 1.3e17 FLOP for 20,000 | GPU-hours = 20,000 × (s / example from the runbook's `bc_timing` step) / 3600; **pending GPU run** |


## Heredity measurement and BC epochs (runbook steps; run on Colab 2026-12-13, results below)

Warm-start part 1 was run on Colab (A100) by the researcher. Its outputs are not in this repository. The steps
below are in `scripts/gpu_runbook.sh` and need `runs/llm_gpu/bc_adapter` (the 1-epoch adapter). It stays the
founder base; the epoch study writes to separate directories.

| Runbook step | What it does | Output |
|---|---|---|
| `heredity_runs` | 2,000-step (10-episode) lineages on c044_r08 from BC founders. founder_sigma 0.02 with seeds 1000–1004 and 0.01 with seeds 1000–1002 (`HEREDITY_RUNS`). Each run dir gets `config.json`, and the runner runs under `/usr/bin/time -v`. | `runs/v2_2/heredity/sigma<σ>_seed<s>/` (+ `runner.log`, `run_summary.json` with `wall_seconds`, `agent_steps`, `seconds_per_agent_step`) |
| `heredity_score` | Rebuilds every genome from its seed chain (with the run's founder base and sigmas) and scores it on the fixed 200 probe states (vLLM, bf16, 16 adapters per batch; run-unique adapter ids) | `<run>/genome_probs.npz`, `<run>/genome_scoring.json` (GPU seconds) |
| `heredity_report` | Mean TV for parent–child, siblings, grandparent–grandchild and unrelated same-generation pairs (different founders; up to 2,000 sampled per run). Per run, and per σ group with a bootstrap 95% CI across seeds (10,000 resamples). Also the per-run ecology report. | `runs/llm_gpu/heredity/heredity_tv_{runs,summary}.csv`, `lineage_report.csv` |
| `bc_epochs` | Trains 2- and 3-epoch adapters (same data) into `bc_adapter_e2`, `bc_adapter_e3`. Probes the 1-, 2- and 3-epoch adapters (model `bc`) and compares validation accuracy by category (`move_toward_food` first) and probe P(toward \| move) | `runs/llm_gpu/bc_epochs_report.{csv,json}` |

Per-run ecology report (`analysis/lineage_run_report.py`):
- fraction of steps at the cap and mean live;
- births per 1,000 steps;
- birth failures by reason: `low_energy`, `cooldown`, `insufficient_after_costs`, `no_slot`,
  `no_free_cell`. The runner now writes `birth_failures.csv`; it is logging only, with no change to the
  mechanics;
- deaths by cause (starvation, age), highest generation and timing.

The runbook installs GNU time before any step if `/usr/bin/time` is missing.

**Results are copied to Google Drive after every step.** After each step, and on exit including a failed
step, the runbook copies `runs/` to `$DRIVE_DIR/<UTC start>_<commit>/runs/`. The default `DRIVE_DIR` is
`/content/drive/MyDrive/agent-research-runs`, and it writes a `drive_manifest.txt` with the commit, the
count of uncommitted changes, and the steps requested and completed. This was added because the Phase 2
output files were lost with the Colab runtime.

Drive must be mounted in a notebook cell first: `from google.colab import drive;
drive.mount('/content/drive')`. If Drive is not mounted, the runbook warns and carries on;
`DRIVE_DIR=""` turns copying off. Tested here with a stand-in folder, not on Colab.

**Checked on CPU.**
- The heredity pipeline ran end to end with the transformers backend in fp32: a 60-step LoRA lineage with a
  fake founder base and a scripted policy, 17 genomes rebuilt and scored on 2 states, all four pair types
  formed, bootstrap summary written. The numbers are not meaningful.
- Pair construction, TV and bootstrap have unit tests.
- **Not checked here:** the script's vLLM path, the heredity runs themselves, and the epoch training.

The scripted comparison for the LLM runs' cap occupancy and births (BC-teacher proxy, CPU) is in
V2_CALIBRATION_MEMO.md: 0.887 of steps at the cap and 89.9 births per 1,000 steps, on 20 held-out seeds.

## Phase 2 results (GPU on Colab; recovered from displayed outputs; superseded by "Phase 2 from the run files" below)

**Provenance.** Run on Colab on 2026-12-13 at commit `6583dcf`, on an A100 according to the researcher's
report (the recovered text does not name the GPU) (cell 3 finished 22:13 UTC, cell 4
23:08 UTC). The files these cells wrote were not found on Drive. On 2026-12-21 the values were copied from
the displayed outputs of the unsaved Colab tab. They are as displayed: rounded to 6 decimals, and some
columns were hidden in the display (`...`). The copy is committed verbatim as
`analysis/llm_gpu_results/phase2_recovered_2026-12-13.txt` (SHA-256 `98c7bf52…4490b80`).

These values cannot be recomputed from files in this repository. The per-run TV values behind the bootstrap
CIs, the per-genome probabilities and the `insufficient_after_costs` failure column were not displayed.

**Consistency checks (done here on the recovered values).**
- In all 8 runs, agents logged = genomes scored = births + 7 founders.
- Births per 1,000 steps = births / 2.
- Seconds per agent-step = wall seconds / agent-steps (to the displayed precision).
- Deaths plus agents alive at the end account for every agent (20 alive at the end in 7 runs, 19 in one).

### Heredity: mean TV over the 200 probe states (bootstrap 95% CI across seeds)

| founder_sigma (runs) | Parent–child | Siblings | Grandparent–grandchild | Unrelated, same generation | Unrelated ÷ parent–child |
|---|---|---|---|---|---|
| 0.02 (5) | 0.0271 [0.0255, 0.0286], n = 899 | 0.0345 [0.0320, 0.0365], n = 301 | 0.0344 [0.0321, 0.0363], n = 844 | 0.2081 [0.1864, 0.2326], n = 2,742 | 7.7 |
| 0.01 (3) | 0.0148 [0.0140, 0.0153], n = 488 | 0.0176 [0.0163, 0.0183], n = 105 | 0.0175 [0.0165, 0.0186], n = 462 | 0.0713 [0.0579, 0.0820], n = 1,881 | 4.8 |

- n is the number of pairs pooled over runs. The CIs resample runs, so with 3 runs (σ 0.01) they are
  coarse.
- Unrelated minus parent–child TV, paired by seed (seeds 1000–1002 were run at both σ):
  - σ 0.01: 0.044, 0.067, 0.059.
  - σ 0.02: 0.153, 0.186, 0.186.
  - Positive in every run.
- Relatives are much more alike than unrelated agents of the same generation, at both σ. TV rises from
  parent–child to the two-step relations, siblings and grandparent–grandchild, which are equal within
  their CIs.
- Halving founder_sigma from 0.02 to 0.01 cut unrelated TV from 0.208 to 0.071 and parent–child TV from
  0.027 to 0.015. The mutation sigma was 0.002 in both.
- Pilot (cell 2: one 400-step run, 42 genomes): parent–child 0.0143 (35 pairs), siblings 0.0175 (6),
  grandparent–grandchild 0.0169 (26), unrelated 0.0613 (165). Its founder_sigma is not stated in the
  recovered text.

### Ecology of the LLM runs (c044_r08, 2,000 steps, seeds 1000–1004 / 1000–1002)

| Run | Frac. steps at cap | Mean live | Births / 1000 steps | Birth failures: no_slot / no_free_cell / low_energy / cooldown | Deaths: starvation / age | Highest gen. | Wall s (runner) | s / agent-step | Scoring s (genomes) |
|---|---|---|---|---|---|---|---|---|---|
| σ0.01 seed1000 | 0.8915 | 19.72 | 84.0 | 16,044 / 93 / 0 / 0 | 15 / 140 | 17 | 1,039.6 | 0.02636 | 579.4 (175) |
| σ0.01 seed1001 | 0.8935 | 19.70 | 81.0 | 18,388 / 73 / 0 / 0 | 9 / 140 | 18 | 1,031.8 | 0.02619 | 557.2 (169) |
| σ0.01 seed1002 | 0.8925 | 19.68 | 79.0 | 18,342 / 67 / 0 / 0 | 5 / 140 | 14 | 1,034.6 | 0.02629 | 544.1 (165) |
| σ0.02 seed1000 | 0.8785 | 19.64 | 90.0 | 13,451 / 135 / 0 / 0 | 41 / 126 | 15 | 1,018.1 | 0.02592 | 617.1 (187) |
| σ0.02 seed1001 | 0.8680 | 19.66 | 87.0 | 16,268 / 154 / 0 / 0 | 25 / 136 | 16 | 1,038.9 | 0.02642 | 596.4 (181) |
| σ0.02 seed1002 | 0.9145 | 19.76 | 84.0 | 15,521 / 35 / 0 / 0 | 16 / 139 | 17 | 1,026.7 | 0.02598 | 578.4 (175) |
| σ0.02 seed1003 | 0.8670 | 19.71 | 101.0 | 13,241 / 136 / 0 / 0 | 71 / 118 | 17 | 1,031.0 | 0.02615 | 689.8 (209) |
| σ0.02 seed1004 | 0.9075 | 19.74 | 87.5 | 14,603 / 37 / 0 / 0 | 33 / 130 | 16 | 1,033.1 | 0.02616 | 601.1 (182) |

No run went extinct.

Means (computed here from the rows above), with the CPU proxy for comparison:

| | Frac. steps at cap | Births / 1000 steps | Starvation share of deaths |
|---|---|---|---|
| LLM σ0.02 (5 runs) | 0.887 | 89.9 | 0.22 |
| LLM σ0.01 (3 runs) | 0.893 | 81.3 | 0.07 |
| BC-teacher proxy (CPU, 20 seeds) | 0.887 | 89.9 | 0.20 |

- Like its scripted teacher, the LLM population sits at the cap for about 89% of steps. It would miss
  T4/T5 for the same reason the proxy does.
- Almost all birth failures are `no_slot`: 13,241–18,388 per run, from reproduce attempts while the
  population is full.
- Nothing was retuned.

**Cost (measured on the Colab GPU).**
- Lineage runner: 0.0259–0.0264 s per agent-step, 1,018–1,039 s per 2,000-step run (about 39,300–39,500
  agent-steps).
- Scoring: about 3.3 s per genome (200 states each), 544–690 s per run.
- Totals over the 8 runs: 8,253.9 s runner + 4,763.5 s scoring ≈ 3.6 GPU-hours.

### BC epochs (cell 4; validation set and the 200 probe states)

| | 1 epoch (founder base) | 2 epochs | 3 epochs |
|---|---|---|---|
| train seconds | 1,070.1 | 2,139.5 | 3,209.1 |
| val cross-entropy | 0.674 | 0.636 | 0.577 |
| val accuracy (legal argmax) | 0.754 | 0.760 | 0.785 |
| val accuracy: move_toward_food | **0.355** | **0.320** | **0.431** |
| val accuracy: forage_on_food / reproduce / wait | 1.000 / 1.000 / 0.946 | 1.000 / 1.000 / 0.958 | 1.000 / 0.972 / 0.950 |
| val accuracy: move_other / signal | 0.541 / 0.000 | 0.934 / 0.000 | 0.836 / 0.079 |
| val label mass | 0.9988 | 0.9994 | 0.9994 |
| probe P(forage \| food) | 0.924 | 0.928 | 0.921 |
| probe P(toward \| move) (uniform-move baseline 0.394) | 0.442 | 0.429 | **0.532** |
| probe P(reproduce \| legal) ¹ | 0.726 | 0.790 | 0.532 |
| probe label mass | 0.9988 | 0.9993 | 0.9993 |

¹ The `bc_epochs` step probes `states.json` only. R is legal in 7 of its 200 states, so this column rests on 7
states; the 25-state reproduce set was not used.

- After 1 epoch the adapter forages on food (0.92 on the probe, against 0.004 for the base model) and
  reproduces when legal (0.73, against 0.016).
- Movement toward food is weak after 1 epoch: 0.355 validation accuracy, and 0.442 probe P(toward | move)
  against 0.394 for random moves.
- 3 epochs raise both, to 0.431 and 0.532. 2 epochs did not.
- The 1-epoch adapter stayed the founder base for the heredity runs, as instructed.
- BC training cost on the Colab GPU: 1,070.1 s per epoch over 20,000 examples, about 0.054 s per example
  (train seconds ÷ examples). The CPU-based estimate earlier in this document was about 24 CPU-hours per
  epoch.

## Phase 2 from the run files (recovered from Drive, 2026-12-23)

**Data.** The files of all eight Phase 2 lineages are on Drive under `runs/v2_2/heredity/`:
- σ 0.01 seeds 1000–1002 and σ 0.02 seeds 1000–1002 were run on 2026-12-13;
- σ 0.02 seeds 1003 and 1004 were rerun on 2026-12-21;
- every genome was scored on 2026-12-21/22, on an NVIDIA A100-SXM4-80GB.

Copied into `analysis/llm_gpu_results/phase2_c044/<run>/`: `lineage.csv`, `genomes.csv`, `genome_probs.npz`,
`config.json`, `run_summary.json` and `genome_scoring.json`. The large `steps.csv`, `policy.csv` and `messages.csv`
were left on Drive.

**Checks.**
- Each config's seed and founder σ match its folder.
- Agent counts match the run summaries, and every lineage genome has scores.
- Genome parents in `genomes.csv` equal the genomes of the agents' parents in `lineage.csv`.
- The scores were made on the c044_r08 probe states (`analysis/llm_probe/states.json`): the zero pattern of every
  genome's probabilities equals that set's illegal-action masks, and matches no genome on the c134 set.
- Live agents per step, rebuilt from `lineage.csv` (an agent acts from its birth step if a founder, else from the
  next step, through its death step), give exactly the run summaries' agent-step totals in all 8 runs. They
  reproduce the screen-recovered cap fraction and mean live exactly for the six runs that were not rerun.

**Heredity, recomputed from the files** (`phase2_c044/heredity/`; identical to the `heredity_tv_summary.csv`
written on Colab on 2026-12-22):

| founder σ (runs) | Parent–child | Siblings | Grandparent–grandchild | Unrelated, same generation |
|---|---|---|---|---|
| 0.02 (5) | 0.0255 [0.0230, 0.0277], n = 889 | 0.0319 [0.0280, 0.0352], n = 268 | 0.0324 [0.0289, 0.0355], n = 835 | 0.1962 [0.1682, 0.2184], n = 2,652 |
| 0.01 (3) | 0.0148 [0.0141, 0.0154], n = 488 | 0.0176 [0.0162, 0.0186], n = 105 | 0.0177 [0.0166, 0.0187], n = 462 | 0.0714 [0.0580, 0.0821], n = 1,881 |

- The σ 0.01 values equal the screen-recovered ones to the 4th decimal, with identical pair counts.
- The σ 0.02 values differ slightly from the screen copy (parent–child 0.0271, unrelated 0.2081), because seeds
  1003 and 1004 are the 2026-12-21 reruns, not the lost 2026-12-13 runs. The conclusion is unchanged.

**Ecology from the files** (`phase2_c044/ecology_from_lineage.csv`):

| | Frac. steps at cap | Births / 1000 steps | Starvation share of deaths | Mean live |
|---|---|---|---|---|
| σ 0.02 (5 runs) | 0.885 | 88.9 | 0.20 | 19.7 |
| σ 0.01 (3 runs) | 0.893 | 81.3 | 0.07 | 19.7 |

The two reruns (σ 0.02 seeds 1003 and 1004) give cap 0.859 and 0.905, births 99.5 and 84.0, and highest
generations 20 and 14.

### Selection on probe-measured behaviour (Phase 2, c044_r08)

Code: `analysis/llm_selection_analysis.py` (tests in `tests/test_selection_analysis.py`, including a planted
effect and a family-only effect). Outputs: `phase2_c044/selection/`.

**Method.**
- **Traits:** each genome's behaviour on the 200 c044 probe states.
- **Fitness:** offspring count, for the 1,273 agents whose lives ended within their run.
- **Pooled S:** the covariance of the standardized trait with relative fitness, per run, averaged over runs, with a
  bootstrap CI over runs.
- **Why a family split is needed:** each run starts from 7 founders and descendants inherit almost exactly
  (parent–offspring slope ≈ 1 for every trait), so 66–86% of trait variance lies between founder families.
  Pooled S therefore mixes two levels.
- **Between families:** Spearman ρ of each founder's trait with its family's descendant count (56 families),
  with founders shuffled within runs for the p-value.
- **Within families:** the trait relative to its family mean, with offspring shuffled within families for the
  p-value.
- The opportunity for selection (variance of relative fitness) was 0.35–0.75 per run.

| Trait | Mean (SD) | Share of variance between families | Parent–offspring slope | Between families: ρ (p) | Within families: S (p) | Pooled S [95% CI] | Change per generation [95% CI] |
|---|---|---|---|---|---|---|---|
| forage on food | 0.879 (0.054) | 0.75 | 1.013 | +0.154 (0.300) | **+0.060 (0.004)** | +0.048 [+0.021, +0.074] | −0.0001 [−0.0009, +0.0006] |
| forage on food, energy ≥ 1.2 | 0.831 (0.045) | 0.74 | 1.029 | +0.197 (0.174) | **+0.063 (0.0015)** | +0.048 [+0.029, +0.067] | +0.0000 [−0.0002, +0.0003] |
| wait, energy ≥ 1.2 | 0.030 (0.025) | 0.79 | 1.006 | +0.089 (0.529) | −0.027 (0.184) | −0.011 [−0.038, +0.015] | −0.0002 [−0.0010, +0.0004] |
| toward food \| move | 0.442 (0.017) | 0.86 | 0.990 | −0.088 (0.535) | +0.001 (0.950) | +0.003 [−0.024, +0.030] | +0.0001 [−0.0004, +0.0008] |
| reproduce \| legal (7 states) | 0.757 (0.075) | 0.80 | 0.987 | +0.033 (0.831) | +0.015 (0.474) | +0.013 [−0.017, +0.038] | +0.0004 [−0.0023, +0.0022] |
| share | 0.0005 (0.0010) | 0.66 | 0.973 | −0.053 (0.718) | −0.055 (0.008) | −0.050 [−0.076, −0.024] | −0.00003 [−0.00006, −0.00001] |
| move | 0.439 (0.057) | 0.76 | 1.023 | −0.033 (0.827) | +0.031 (0.110) | +0.031 [+0.004, +0.053] | +0.0012 [−0.0001, +0.0029] |

By founder σ:
- Within-family forage selection is +0.073 (p = 0.0045) at σ 0.02 and +0.039 (p = 0.19) at σ 0.01.
- The high-energy variant is +0.074 (p = 0.003) and +0.043 (p = 0.16).
- Sharing is −0.060 (p = 0.03) and −0.048 (p = 0.12).

**Diagnostics of the within-family forage signal** (pooled over the 8 runs, completed lives).
- Agents that forage more than their family average:
  - live longer (mean per-run r = +0.08);
  - starve less often (r = −0.08);
  - have more offspring (r = +0.09; positive in 7 of 8 runs).
- Lifespan predicts offspring (r = +0.44).
- Forage and sharing deviations are nearly uncorrelated (r = −0.09). Fitted jointly, both gradients remain:
  forage +0.052, sharing −0.048.
- The within-family forage deviation does not rise across generations (mean slope −0.0004 per generation;
  positive in 3 of 8 runs). The rise expected from S, h² ≈ 1 and the within-family SD (0.016) is about +0.001 per
  generation, which is inside the run-to-run noise. So no response was detected, and none was ruled out.

**Reading (measured).**
- In Phase 2 (c044_r08), behaviour is heritable but **no selection was detected between founder families** on
  any of the seven traits.
- **Within families** there is weak positive selection on foraging: about +0.06 relative fitness per SD. The p
  values (0.004, and 0.0015 for the high-energy variant) pass a 7-trait Bonferroni threshold of 0.007. The two
  forage traits overlap, so they are one signal, not two.
- The signal is consistent with a mechanism: more foraging means fewer starvation deaths, longer lives and more
  offspring.
- The negative within-family selection on sharing (p = 0.008) misses that threshold narrowly. The model almost
  never shares (mean P = 0.0005).
- This ecology sits at the population cap and most deaths come from age, so weak selection was expected. The
  scripted invasion test on c044_r08 found the same.
- The comparison that matters is the same analysis on c134_r00, where the scripted test found selection beating
  drift.

**Limits.**
- 8 runs, 7 traits; p-values are not corrected beyond the Bonferroni note above.
- Fitness is offspring count over completed lives only; agents alive at the end are excluded.
- The traits are probe behaviour on fixed c044 states, not behaviour along each agent's actual trajectory.
- The reproduce trait rests on 7 states.

## Working baseline switched to c134_r00 (2026-12-22); Phase 3 notebook

**What changed.**
- `configs/v2_2_llm_lora_smoke.yaml` and `configs/v2_2_llm_lora_bc_smoke.yaml` now use the c134_r00 ecology
  (`configs/v2_1r3_calibrated_teacher.yaml`; see V2_CALIBRATION_MEMO.md, round 3).
- The c044_r08 version is archived as `configs/v2_2_llm_lora_smoke_c044.yaml`. Its env and harness are
  identical to the config that generated the BC data, checked against commit `9984086`.
- `analysis/llm_bc_data.py` now defaults to the archived config, so the committed BC manifest and the
  1-epoch adapter stay reproducible. **The BC adapter was trained on c044_r08 prompts.** The rules text in
  the prompts quotes the ecology's values, so on c134_r00 the adapter sees different numbers. Notebook cell 7
  checks whether its behaviour still matches the proxy there.
- c134_r00 episodes are 400 steps, not 200. The runbook computes episodes as 2000 // max_steps, so heredity
  runs stay at 2,000 steps. The smoke config now runs 3 episodes (1,200 steps) and the BC smoke config
  1 episode (400 steps).
- **New probe states for c134_r00:** `analysis/llm_probe_c134/`. Same method as before: seeds 5000–5004,
  2,000 steps, 25 states per energy-bin × food cell, plus 25 reproduce-legal states (95 in the pool).
  All 4,341 pooled prompts pass the prompt check.
- The runbook defaults to `PROBE_DIR=analysis/llm_probe_c134` and `HER=runs/v2_2/heredity_c134`. For
  Phase 2 (c044_r08), set `HER=runs/v2_2/heredity` and `PROBE_DIR=analysis/llm_probe`.
- **New step `llm_vs_proxy`** (`analysis/compare_llm_vs_proxy.py`): the LLM runs' extinction, cap fraction,
  mean live, births per 1,000 steps, starvation share and highest generation, next to the proxy's same-seed
  value and its 20-seed mean and min–max on c134_r00.
- `bc_epochs` now also probes the 25 reproduce-legal states. The 200-state set had only 7.
- `bench_llm_policy.py` GPU-hour constants now use c134_r00's proxy live agent-steps: mean 24,529.7,
  max 27,773.

**Notebook:** `notebooks/colab_phase3_c134.ipynb`, to be run on an A100.

| Cells | What | Estimate |
|---|---|---|
| 1–5 | Setup and adapter restore from Drive (with an identity check against the Phase 2 validation accuracies) | ~10–15 min |
| 6 | Only if no adapter was found: BC data and 1-epoch retrain | ~25 min |
| 7 | Pilot lineage plus proxy comparison, then a decision point | ~13 min |
| 8 | The other 7 lineages | ~75 min |
| 9 | Genome scoring and heredity report | ~2.4 h |
| 10 | Epoch comparison | ~10 min, or ~1.8 h if e2/e3 must be retrained (includes regenerating the BC data) |

The estimates are arithmetic, not measurements: Phase 2 A100 rates (0.026 s per agent-step, 3.3 s per genome,
1,070 s per BC epoch) times the proxy's c134 run sizes (24,530 agent-steps and 326 agents per run).

### Phase 3 attempt on 2026-12-22 (no results)

The notebook was run at commit `612b716`, Drive folder `agent-research-runs/20261222T173003Z_612b716/`. It
produced **no lineage data**:
- Cell 4 restored the 1-epoch adapter.
- Cell 5 left `.venv-llm` with a Python binary but no packages: no `versions.json` was written.
- Cells 7–10 (pilot lineage, scoring, epoch training) each stopped within seconds on
  `ModuleNotFoundError: No module named 'numpy'`. Their logs are in the Drive folder.

The likely cause is a known Colab problem: `python3 -m venv` fails without `ensurepip` after creating
`bin/python`. Cell 5's own output was not saved, so this is not confirmed.

Fixes (commit after `612b716`):
- the env step bootstraps pip with `get-pip.py` when the venv has none, and logs the full install to
  `runs/llm_gpu/env.log`;
- `requirements-llm.txt` lists numpy and pandas;
- every non-env step runs a pre-flight import check and stops with a clear message;
- notebook cell 5 prints ENVIRONMENT OK or FAILED, and a new cell 5b falls back to Colab's system Python.

Tested here: the pre-flight check stops on an empty venv, and the `get-pip.py` bootstrap installs pip and
then numpy and pandas into a pip-less venv. The full vLLM install was not tested here.

### Runbook reliability fixes (2026-12-22)

**Why.** On 2026-12-21 the two Phase 2 lineages missing from Drive (σ 0.02, seeds 1003 and 1004) were rerun on
Colab and all eight were scored. Seed 1003 wrote its results at 22:44:59 UTC, but its process did not exit. The
notebook waited about 12 minutes, until the vLLM engine was stopped by hand.

**What the log shows** (`runner.log` of that run). vLLM normally stops its engine from a cleanup hook while
Python exits; seed 1004 did this right after its last output. For seed 1003 the hook had not run after
12 minutes. It ran 2 s after the engine was stopped, and Python then exited with status 0.
What Python was waiting for is **not known**. vLLM 0.35.0's client code with a stand-in engine did not hang on CPU.

**Changes.**
- `VLLMScorer.close()` stops the engine as soon as the work is done, before Python starts to exit. The runner,
  `llm_heredity_tv.py` and the GPU tests call it, also after an error.
- `agents.runner.finish_process()` is a safety net. It stops leftover child processes. If Python has still not
  exited after 2 minutes, it prints every thread's stack and exits with status 1. The runbook accepts that if the
  results are complete.
- The runbook copies `runs/` to Drive after every lineage and every scored lineage, not only when all are done.
- Per-genome adapters are no longer copied (4.4 MB for each agent alive at the end). Scoring rebuilds them from
  the seed chains. `COPY_ADAPTERS=1` copies them, for genomes that a seed chain cannot rebuild.
- A failed copy no longer reports "copied".
- Notebook cell 4b restores finished lineages and scores after a lost runtime.

**Cost.** Scoring now starts vLLM once per lineage. Start-up took about 75 s for seed 1004, so eight lineages need
about 9 minutes more than before.

**Tested on CPU only** (`tests/test_engine_shutdown.py`, `tests/test_gpu_runbook.py`), with stand-ins for vLLM's
engine, the lineage runner and the scorer. Not yet run on a GPU.

### Notebook cell 10 fix (2026-12-23)

**Problem.** The 2- and 3-epoch adapters are not on Drive, so cell 10 has to retrain them. That needs
`runs/bc_data`, which only cell 6 creates, and cell 6 skips it when the 1-epoch adapter was restored. Cell 10
would have stopped on the missing file. It had not been reached in a working environment, so no run was lost.

**Change.** Cell 10 now regenerates the data first, but only if an adapter is missing and the data are not already
there. It stops before training if the files differ from the committed manifest, because the three adapters can
only be compared if they were trained on the same data.

**Tested on CPU** (`tests/test_phase3_notebook.py`): the cell's real source with a stand-in runbook. The
generator was also run in full on CPU. Both files have the committed SHA-256, as did the 2026-12-13 Colab copy
(its `manifest.json` on Drive; 489 s there). The retraining and the probe have not been run through this cell.

## Benchmark table — pending GPU run

`analysis/bench_llm_policy.py --backend both --pops 4,8,16` measures steps/s, s per agent-step, peak GPU
memory, prefix-cache hit rate and label mass for both backends. That is the runbook's `bench` step. No GPU
numbers exist yet.

## GPU-hour estimate — inputs measured, throughput pending

GPU-hours per lineage run = (live agent-steps per run) × (s per agent-step on the GPU) / 3600.
- Live agent-steps per run (measured, CalibrationPolicy on c044_r08, held-out seeds 1000–1019, 2,000
  steps): mean 23,464.2, max 27,845.
- s per agent-step on the GPU: **not measured.** The bench writes `gpu_hours_per_run_at_mean_agent_steps`
  and `_at_max_agent_steps` from its own measurement.
- An LLM population need not match CalibrationPolicy's agent-steps. A population that starves early runs
  fewer; one held at the cap of 20 runs up to 40,000.

## Smoke run — pending GPU run

`configs/v2_2_llm_lora_smoke.yaml`: c044_r08 ecology, LoRA genomes, `memory_first`, vLLM bf16,
`max_loras` = `max_population` = 20, 5 episodes (1,000 steps). `scripts/summarize_llm_smoke.py` reports
births, deaths, generations, label mass, entropy, adapter counts and wall clock. Given the probe below, expect
founders to starve unless a warm start is used.

## Limitations and unverified paths

- Unverified: everything on CUDA, including vLLM bf16 agreement (GPU test tolerance 0.02 in probability against
  a same-dtype reference), engine memory at `max_loras` 20, throughput, and the smoke run.
- vLLM gives no hidden-state capture. Capture uses the reference backend.
- CPU agreement was measured in fp32 only. bf16 agreement will be looser.
- The competence probe uses 200 + 25 states from CalibrationPolicy runs. LLM-driven states may differ:
  an LLM population visits states CalibrationPolicy does not.
- Founder sigma 0.02 was chosen on 1.5B. For 3B it gives about 3× the founder TV and would need its own sweep.
