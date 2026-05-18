# Calibration Note

## Objective

Tune the minimal world until:

- random policies die early enough to create distress events,
- a forage-focused scripted policy survives materially longer than random,
- shared regeneration increases ecological pressure,
- the setup remains usable for the learning precheck.

## Scripted Sweep Result

The corrected scripted sweep, using the final local `greedy_forage` teacher, selected:

- `grid_size = 10`
- `food_density = 0.12`
- `metabolic_cost = 0.05`
- `food_gain = 0.55`
- `shared_regen_gamma = 1.5`
- `share_amount = 0.12`

This sweep winner produced the strongest scripted separation:

- `independent + random`: mean lifetime `19.71`
- `independent + greedy_forage`: mean lifetime `210.77`
- `shared_regen + greedy_forage`: mean lifetime `187.03`

## Learning-Gated Default

The scripted sweep winner failed the learning precheck: the PPO/IPPO harness collapsed to short-lived policies even after the environment bugs were fixed.

For the multi-seed experiment run, the final selected default was therefore the leaner setting:

- `grid_size = 10`
- `food_density = 0.08`
- `metabolic_cost = 0.05`
- `food_gain = 0.45`
- `shared_regen_gamma = 1.5`
- `share_amount = 0.12`
- `obs_radius = 2`

This was chosen because it satisfied the practical kill-switch requirement:

- random policies died quickly,
- the local `greedy_forage` heuristic survived far longer than random,
- shared regeneration reduced lifetime relative to the independent floor,
- the trained floor remained viable after strong local behavior cloning plus a short PPO phase.

## Practical Conclusion

Scripted calibration alone was not sufficient. The final experiment settings were selected by combining:

1. corrected scripted sweeps,
2. the floor-learning precheck,
3. the ceiling-separation precheck.

That learning-gated choice is the one used in the Day 14 suite.
