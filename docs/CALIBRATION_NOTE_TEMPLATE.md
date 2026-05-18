# Calibration Note Template

## Objective

Tune the minimal world until learning is possible but nontrivial.

## Default Parameters

- `metabolic_cost`:
- `food_gain`:
- `regen_base`:
- `shared_regen_gamma`:
- `grid_size`:
- `food_density`:
- `share_amount`:
- `share_overhead`:

## Scripted Diagnostics

- `independent + random`:
- `independent + greedy_forage`:
- `shared_regen + random`:
- `shared_regen + greedy_forage`:
- `hardcoded + greedy_forage`:

## Key Plots

- Mean lifetime over rollout
- Deaths per episode
- Active food fraction over time
- Consumption rate over time
- Share rate over time

## Decision

- Random policy often dies before the episode end:
- Greedy forage outperforms random:
- Shared regeneration creates visible resource pressure:
- Hardcoded reward makes partner fate behaviorally relevant:

## Next Change If Calibration Fails

- Increase `share_amount`
- Increase scarcity
- Reduce grid size
- Increase encounter rate
- Adjust `shared_regen_gamma`
