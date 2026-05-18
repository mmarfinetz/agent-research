# Next-Agent Memo: 5-Seed Ceiling Rescue

## Objective

Get the **5-seed promoted branch** into a clean state where the hardcoded ceiling is again a valid upper bound for the shared-regeneration result.

The target condition is:

- `C_floor < C_shared < C_ceiling` on all 5 seeds
- no invalid denominator seeds in the promoted package
- keep the scope freeze intact

Do **not** redesign ecology unless the ceiling path is clearly exhausted again. The current bottleneck is the **hardcoded control**, not the shared-regeneration signal.

## What still works

The 3-seed promoted branch is real and clean:

- `v0.45`: shared
- `v0.46`: independent floor
- `v0.47`: original hardcoded ceiling

That branch passed the 100-episode audit across seeds `0,1,2`.

## Why 5 seeds still fail

The promoted 5-seed package still has:

- `C_floor = 0.0466`
- `C_shared = 0.0644`
- `C_ceiling = 0.0655`
- `invalid_gap_seeds = 1`

The problem seed is seed `4`:

- floor `0.05262`
- shared `0.07273`
- hardcoded `0.05259`

So the shared result survives, but the ceiling is not uniformly above shared/floor.

Files:

- `runs/v0_45_promoted_branch_package_seed01234_v3/PROMOTED_BRANCH_SUMMARY.md`
- `runs/v0_45_promoted_branch_package_seed01234_v3/tables/main_coupling_table.csv`

## Current best ceiling branch

The current best hardcoded rescue point is now frozen as:

- `configs/v0_82_hardcoded_contextsplit_sharedinit_alpha16_u20_e8_sharebranchtrunk.yaml`

What this means:

- actor mode: `share_context_split_trigger`
- initialization: load from shared checkpoint `v0.45_shared_candidate003_seed{seed}`
- copy `W1 -> W1_share` and `b1 -> b1_share`
- PPO/direct share-credit updates: `share_branch_plus_trunk`
- keep the non-share head fixed

This branch came from the best full 100-episode repair-set audit so far:

- seed `0` margin: `-0.00737`
- seed `3` margin: `+0.00264`
- seed `4` margin: `-0.00758`

Interpretation:

- seed `3` is already fixed
- seeds `0` and `4` are only slightly negative
- this is the closest ceiling branch so far

Source artifact:

- `runs/v0_81_split_partialfreeze_localgrid_a16_18_u16_20_e8_10/candidate_002.json`

## What changed recently

Two infrastructure changes matter for follow-up work:

1. Split-actor checkpoint init now works.
   - `analysis/run_main_suite.py` can load a joint shared checkpoint into a split hardcoded actor and copy the main encoder into the share encoder.
2. A new trainable group exists: `share_branch_plus_trunk`.
   - This lets PPO move the trunk and split share branch while freezing the non-share head.

There is also a small but important search fix:

- `analysis/search_hardcoded_seed04_margin.py` no longer duplicates the base candidate in small custom grids.

## What to avoid repeating

These branches are effectively dead or dominated:

### 1. Floor-init hardcoded fine-tuning

Starting hardcoded from the independent floor checkpoint was the wrong prior.

- `v0.68-v0.70` all stayed negative on the repair seeds
- the dedicated floor-init GA did not recover this

### 2. Strict share-head-only split training

`v0.80` was worse than the partial-freeze branch.

- seed margins: about `-0.0094 / -0.0016 / -0.0205`

Interpretation:

- freezing almost the whole actor is too restrictive

### 3. Longer PPO horizons on the same branch

On the split partial-freeze family:

- `20` updates is best
- `24` updates is worse
- `28` updates is much worse

So “just train longer” is not the next move.

### 4. More share-credit epochs

On the same family:

- `8` share-credit epochs is best
- `10` is worse

### 5. Alpha sweeps alone

`alpha=16` and `alpha=18` are essentially tied near the best point.

This is not primarily an `alpha` problem anymore.

## Best evidence from the current search frontier

From the split partial-freeze update-only grid:

- best: `alpha=16`, `updates=20`, `share_credit_update_epochs=8`
- second-best: `alpha=18`, `updates=20`, `share_credit_update_epochs=8`
- both are very close
- both remain slightly negative on seeds `0` and `4`

From the same grid:

- `24` updates pushes seed `0` and `3` down
- `28` updates is clearly worse

Files:

- `runs/v0_81_split_partialfreeze_localgrid_a16_18_u16_20_e8_10/search_history.csv`
- `runs/v0_81_split_partialfreeze_updategrid_a16_18_u20_24_28_e8/search_history.csv`

## Recommended next step

Do a **repair-set stability sweep** around `v0.82`.

Keep fixed:

- ecology
- actor family
- split initialization path
- `total_updates = 20`
- `share_credit_update_epochs = 8`
- `alpha = 16`

Sweep only these stability/credit knobs:

- `learning_rate`: `0.0001`, `0.00015`, `0.0002`
- `share_credit_update_learning_rate`: `0.003`, `0.005`, `0.0075`, `0.01`
- `share_credit_stride`: `1`, `2`, `3`
- `entropy_coef`: `0.0`, `0.0005`, `0.001`

Optimize:

- `min(seed0_margin, seed4_margin)`

Use seed `3` as a guardrail:

- do not accept a candidate that repairs `0/4` by breaking `3`

## Important implementation note

The current search script only sweeps:

- `alpha`
- `total_updates`
- `share_credit_update_epochs`
- `entropy_coef`

So the next agent will need to either:

1. extend `analysis/search_hardcoded_seed04_margin.py` to mutate:
   - `learning_rate`
   - `share_credit_update_learning_rate`
   - `share_credit_stride`
2. or create a small set of config clones around `v0.82` and run them manually

Given the small remaining margin gap, a tiny explicit config grid is acceptable.

## Suggested immediate plan

1. Add `v0.83+` configs cloned from `v0.82`.
2. Only vary the stability knobs above.
3. Run full `100`-episode repair-set audits on seeds `0,3,4`.
4. If one candidate clears the repair set:
   - rerun the full 5-seed package immediately
5. If no candidate clears:
   - stop trying to rescue the 5-seed denominator for this cycle
   - package the current branch honestly as a pilot/workshop/arXiv result

## Success criterion

The next agent should stop the rescue loop only if one of these becomes true:

### Success

- a hardcoded candidate achieves positive margins on seeds `0`, `3`, and `4`
- then the full 5-seed rerun confirms a valid denominator everywhere

### Exhaustion

- the stability sweep above fails
- and no candidate improves on the current best `~ -0.0076` worst-case margin

At that point, the ceiling path is probably not worth more incremental tuning on this cycle.

## Useful commands

Use the bundled Python, not the system Python:

```bash
PYTHONPYCACHEPREFIX=/tmp/pycache \
/Users/mitch/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 \
-m unittest tests.test_run_main_suite tests.test_policy_trainable_groups tests.test_hardcoded_seed04_margin_search
```

Base config to branch from:

```text
configs/v0_82_hardcoded_contextsplit_sharedinit_alpha16_u20_e8_sharebranchtrunk.yaml
```

Current best audited artifact:

```text
runs/v0_81_split_partialfreeze_localgrid_a16_18_u16_20_e8_10/candidate_002.json
```

Current package failure artifact:

```text
runs/v0_45_promoted_branch_package_seed01234_v3/PROMOTED_BRANCH_SUMMARY.md
```
