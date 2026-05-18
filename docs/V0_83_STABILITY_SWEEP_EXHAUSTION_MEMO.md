# v0.83 Stability Sweep Exhaustion Memo

## Purpose

Test whether the best surviving 5-seed hardcoded ceiling branch, `v0.82`, could be repaired by tuning only stability and direct share-credit knobs while keeping the ecology, split actor, shared-checkpoint initialization, `alpha=16`, `total_updates=20`, and `share_credit_update_epochs=8` fixed.

## Sweep

Base config:

- `configs/v0_82_hardcoded_contextsplit_sharedinit_alpha16_u20_e8_sharebranchtrunk.yaml`

Repair-set seeds:

- candidate/evaluation seeds: `0,3,4`
- objective seeds: `0,4`
- guardrail seed: `3`
- evaluation episodes: `100`

Grid:

- `learning_rate`: `0.0001`, `0.00015`, `0.0002`
- `share_credit_update_learning_rate`: `0.003`, `0.005`, `0.0075`, `0.01`
- `share_credit_stride`: `1`, `2`, `3`
- `entropy_coef`: `0.0`, `0.0005`, `0.001`

Total candidates: `108`.

## Artifacts

- `runs/v0_83_stability_sweep_v0_82_repair034/search_history.csv`
- `runs/v0_83_stability_sweep_v0_82_repair034/best_candidate.json`
- `runs/v0_83_stability_sweep_v0_82_repair034/passing_candidates.csv`
- shard histories: `runs/v0_83_stability_sweep_v0_82_repair034/search_history_shard00.csv` through `search_history_shard03.csv`

## Result

No candidate achieved positive margins on all repair seeds.

Best candidate remained the original `v0.82` base:

- `candidate_index = 0`
- `learning_rate = 0.0002`
- `share_credit_update_learning_rate = 0.01`
- `share_credit_stride = 2`
- `entropy_coef = 0.001`
- `seed0_margin = -0.00737`
- `seed3_margin = +0.00264`
- `seed4_margin = -0.00758`
- `objective_min_margin = -0.00758`

The entropy variants at the same learning-rate/stride point were numerically tied but did not improve the worst-case margin:

- `entropy_coef = 0.0005`: `objective_min_margin = -0.00758`
- `entropy_coef = 0.0`: `objective_min_margin = -0.00758`

The closest non-base family was still negative:

- `learning_rate = 0.0001`
- `share_credit_update_learning_rate = 0.01`
- `share_credit_stride = 2`
- best `objective_min_margin = -0.00858`

Lower direct share-credit learning rates and stride changes generally degraded either seed `4` or the seed `3` guardrail.

## Decision

This satisfies the memo's exhaustion condition for the 5-seed hardcoded ceiling rescue:

- the requested stability sweep failed
- no candidate improved on the current `~ -0.0076` worst-case margin
- no candidate repaired seeds `0`, `3`, and `4` simultaneously

Recommendation: stop incremental hardcoded-ceiling rescue for this cycle. Package the current branch honestly as a pilot/workshop/arXiv result: shared regeneration exceeds the independent floor, the leakage audit is clean, but the 5-seed hardcoded denominator remains invalid on one seed.

## Implementation Note

`analysis/search_hardcoded_seed04_margin.py` now supports:

- stability knob mutation for `learning_rate`, `share_credit_update_learning_rate`, and `share_credit_stride`
- explicit objective seeds separate from guardrail seeds
- modulo sharding with `--candidate-index-modulo`, `--candidate-index-remainder`, and `--skip-existing`

