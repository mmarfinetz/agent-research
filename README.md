# Viability World

A small grid world where agents have to keep their own energy up to survive. Two studies use it:

1. **Viability World (Paper 1).** Multi-agent RL. Can a shared, regrowing food supply couple agents' policies to each other's condition, when they can't see that condition and aren't rewarded for helping?
2. **Viability World II (in progress).** LLM agents that reproduce. Each agent is Qwen2.5-1.5B-Instruct with its own LoRA adapter, and children inherit a mutated copy of the parent's adapter. What passes from parent to child, and through which channel?

## Viability World II

### How it works

- **Agents.** The model reads a text description of its surroundings. Its action is sampled from the model's probabilities over the legal action labels.
- **Genomes.** Each agent's genome is a rank 8 LoRA adapter (1,089,536 parameters). A child gets the parent's adapter plus small Gaussian noise.
- **Serving.** One vLLM engine serves the whole population. Adapters are added and removed as agents are born and die, with no engine restart.
- **World.** Paper 1's grid world plus births, ageing, symbol messages, inherited memory and lineage tracking. With the new features switched off, it reproduces the Paper 1 environment exactly, and tests check this.

### Results so far

**The base model could not play.** With food on its own cell, it chose to eat 0.4% of the time. Picking a legal action at random would give 9.6%. After one epoch of behaviour cloning on 20,000 examples from a scripted policy, that rose to 92% on held-out states. Movement toward food is still weak.

**Relatives behave alike.** Eight lineages of 2,000 steps each were run from the cloned adapter. Every agent was then scored on the same 200 states. The table shows mean total variation distance between two agents' action probabilities, so lower means more alike.

| Founder noise | Runs | Parent and child | Siblings | Grandparent and grandchild | Unrelated, same generation |
|---|---|---|---|---|---|
| 0.01 | 3 | 0.015 | 0.018 | 0.018 | 0.071 |
| 0.02 | 5 | 0.027 | 0.034 | 0.034 | 0.208 |

This is mostly expected from the design, because a child starts as a near copy of its parent. It shows that the pipeline works. It does not show that agents pass on anything beyond their weights.

**The ecology was retuned.** In those runs the population sat at its cap for about 89% of steps, which leaves little room for selection. A new setting, `c134_r00`, meets all seven calibration targets on held-out seeds. In a test there with scripted agents, a restrained feeding strategy took over in 17 of 20 populations that started half restrained and half greedy.

### Limits

- The founders copy a scripted policy, so heredity results measure change away from that script.
- The adapter was trained on the earlier setting, `c044_r08`. No LLM lineage results on `c134_r00` are recorded here yet.
- The GPU numbers were copied from a Colab notebook's displayed output, because the original files were lost. They can't be recomputed from this repo.
- Agreement between vLLM and the reference scorer has been measured on CPU only.

### Next

- Run the LLM lineages on `c134_r00` with `notebooks/colab_phase3_c134.ipynb`.
- Test whether a parent can pass useful information to its child, against shuffled messages and no message. This is not implemented yet.

### Where to read more

| File | What it covers |
|---|---|
| [`docs/SPEC_v2_messages_births_memory.md`](docs/SPEC_v2_messages_births_memory.md) | Environment and agent mechanics |
| [`docs/V2_LLM_POLICY.md`](docs/V2_LLM_POLICY.md) | LLM policy, LoRA genomes, behaviour cloning, GPU results |
| [`docs/V2_CALIBRATION_MEMO.md`](docs/V2_CALIBRATION_MEMO.md) | Ecology calibration and selection tests |

## Paper 1

*Ecological Partner-Condition Coupling From Shared Resource Regeneration in Minimal Agents*: [SSRN 6966280](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6966280), [PDF](paper_arxiv/main.pdf), [source](paper_arxiv/).

- Shared food regrowth raised policy coupling over the independent condition on 9 of 10 held-out seeds. The mean margin was +0.0115 (95% bootstrap interval 0.0060 to 0.0166).
- A reward-shaped sharing control was tried in 108 variants. No single setting beat shared regrowth on all the difficult seeds.
- Policy coupling is a covariance measure. It is not evidence of targeted helping.

The paper cites commit `ebacc5093aed`.

## Quickstart

Run everything from the repo root.

```bash
pip install numpy pandas matplotlib
```

Run the tests. They need no GPU, and the LLM tests skip themselves when their packages are missing:

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
```

### Viability World II

A short run with births, messages and memory. It uses a scripted policy, so it takes seconds on a CPU:

```bash
python3 -m agents.runner --config configs/v2_0_symbol_births_memory_smoke.yaml
```

The LLM runs need one NVIDIA GPU. The packages are pinned in `requirements-llm.txt`, and `scripts/gpu_runbook.sh` lists every step:

```bash
STEPS="env tests" bash scripts/gpu_runbook.sh
```

### Paper 1

Train the independent condition, evaluate it and compute coupling. `configs/independent.yaml` is a one-update example, so expect a working pipeline and not the paper's numbers:

```bash
python3 train/train_ippo.py --config configs/independent.yaml

python3 train/evaluate.py \
  --config configs/independent.yaml \
  --checkpoint runs/independent/latest_checkpoint.pkl \
  --output-dir runs/independent/eval

python3 metrics/coupling.py \
  --pairwise-csv runs/independent/eval/pairwise_rollouts.csv \
  --episode-csv runs/independent/eval/episode_metrics.csv \
  --output-csv runs/independent/eval/coupling_summary.csv
```

Run the counterfactual interventions and plot the training log:

```bash
python3 metrics/interventions.py \
  --config configs/independent.yaml \
  --checkpoint runs/independent/latest_checkpoint.pkl \
  --output-dir runs/independent/interventions

python3 analysis/make_figures.py \
  --figures-dir runs/independent/figures \
  --training-csv runs/independent/training_log.csv
```

The coupling figure needs all three conditions. `analysis/run_main_suite.py` runs them together.

## Layout

| Folder | Contents |
|---|---|
| `envs/` | Paper 1 environment, its PettingZoo wrapper, and the Viability World II environment |
| `agents/` | Viability World II: genomes, LLM policy, memory, prompts, lineage runner |
| `train/`, `metrics/` | Paper 1 training, evaluation and coupling metrics |
| `analysis/` | Searches, calibration, probes, behaviour cloning, reports and saved results |
| `configs/` | `v0_*` for Paper 1, `v2_*` for Viability World II |
| `scripts/`, `notebooks/` | GPU runbook and Colab notebook |
| `docs/` | Specs, decision memos and results |
| `paper_arxiv/` | Paper 1 source and PDF |

## Notes

- Config files use JSON-compatible YAML, so PyYAML is optional.
- Agents never observe a partner's internal energy, by design.
- `hardcoded` configs change the reward only. The action and observation spaces stay the same.
