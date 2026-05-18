# Viability World

Minimal v0.1 scaffold for the Paper 1 kill-switch sprint:

> Can shared ecological viability alone create measurable functional coupling in selfish homeostatic agents?

## Layout

```text
viability-world/
  envs/
  configs/
  train/
  metrics/
  tests/
  analysis/
  docs/
```

## Quickstart

Run tests:

```bash
PYTHONPYCACHEPREFIX=/tmp/pycache python3 -m unittest discover -s viability-world/tests -p 'test_*.py'
```

Train the independent floor:

```bash
python3 viability-world/train/train_ippo.py --config viability-world/configs/independent.yaml
```

Evaluate a checkpoint:

```bash
python3 viability-world/train/evaluate.py \
  --config viability-world/configs/independent.yaml \
  --checkpoint viability-world/runs/independent/latest_checkpoint.pkl \
  --output-dir viability-world/runs/independent/eval
```

Compute coupling metrics:

```bash
python3 viability-world/metrics/coupling.py \
  --pairwise-csv viability-world/runs/independent/eval/pairwise_rollouts.csv \
  --episode-csv viability-world/runs/independent/eval/episode_metrics.csv \
  --output-csv viability-world/runs/independent/eval/coupling_summary.csv
```

Run interventional counterfactuals:

```bash
python3 viability-world/metrics/interventions.py \
  --config viability-world/configs/independent.yaml \
  --checkpoint viability-world/runs/independent/latest_checkpoint.pkl \
  --output-dir viability-world/runs/independent/interventions
```

Generate figures:

```bash
python3 viability-world/analysis/make_figures.py \
  --figures-dir viability-world/figures \
  --training-csv viability-world/runs/independent/training_log.csv \
  --coupling-csv viability-world/runs/independent/eval/coupling_summary.csv
```

## Notes

- Config files use JSON-compatible YAML so the project runs without a mandatory PyYAML install.
- The current implementation is dependency-light: `numpy`, `pandas`, and `matplotlib`.
- Observations exclude partner internal energy by design.
- `hardcoded` changes reward composition only; it does not change the action or observation spaces.
