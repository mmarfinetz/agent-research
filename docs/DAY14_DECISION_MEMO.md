# Day 14 Decision Memo: Shared Regeneration Functional Coupling

## 1. What We Built

- One-variable energy world with food as the only resource and `share` as the only rescue action.
- Three conditions: independent floor, shared regeneration, and hardcoded coupling ceiling.
- Shared-policy PPO/IPPO-style training, using a strong local behavior-cloning warm start and a short PPO fine-tuning phase.
- A binned JSD coupling estimator from saved pairwise rollout logs.
- A counterfactual intervention estimator that clones full environment state and toggles partner energy between distressed and setpoint values.

## 2. Main Empirical Result

Seed-averaged main metrics:

- `C_floor = 0.0755`
- `C_shared = 0.0952`
- `C_ceiling = 0.0689`
- `lifetime_floor = 175.14`
- `lifetime_shared = 130.03`
- `lifetime_ceiling = 172.30`

The floor clearly learned viability relative to random:

- mean lifetime ratio, trained floor vs random baseline: `8.94x`
- mean absolute energy error ratio, trained floor vs random baseline: `0.85x`

## 3. Did Shared Regeneration Close the Gap?

Not in a paper-ready way.

Shared regeneration did increase coupling above the floor:

- `C_shared > C_floor`

But the hardcoded ceiling did **not** separate above the floor:

- `C_ceiling < C_floor`

That means the emergence-gap denominator is invalid in this run, so `G_shared` is not interpretable as a meaningful fraction of the ceiling-floor gap.

## 4. Did the Intervention Support the Causal Story?

Partially, yes.

The interventional ordering on the selected median seeds was:

- `C_intervention_floor = 0.0000`
- `C_intervention_shared = 0.0382`
- `C_intervention_ceiling = 0.0436`

This is the desired qualitative direction:

- floor `<` shared `<` ceiling

So the intervention supports the claim that shared regeneration is doing more than producing passive correlation. The problem is that the non-interventional ceiling is still too weak to serve as a useful denominator.

## 5. What Failed?

- The original environment implementation had two major bugs that had to be corrected before the suite was meaningful:
  - episodes were ending when all agents died, which rewarded early collective collapse,
  - inactive food cells were incorrectly reactivating immediately, making the grid effectively saturate with food.
- The original scripted `greedy_forage` policy used broader information than the observation model. This had to be replaced with a local, observation-compatible version before behavior-cloning warm starts became useful.
- Even after those fixes, the hardcoded ceiling did not develop clearly stronger partner-responsive behavior than the floor. Share rates remained extremely low in all three learned conditions.
- Because the ceiling stayed below the floor on `C_all_pairs`, the main emergence-gap framing is not yet load-bearing.

## 6. Decision

Decision C: Redesign training/action structure.

Why:

- The floor learns basic viability robustly.
- Shared regeneration produces a measurable increase over the floor on the coupling metric.
- The intervention signal is in the right direction.
- But the hardcoded ceiling still fails to separate from the floor, so the current action/training setup is not expressing coupling strongly enough.

## 7. Immediate Next Step

Prioritized next changes:

1. Redesign the action/credit path around helping behavior.
2. Increase the expressivity of the ceiling before touching larger seed counts.

Concrete candidates:

- make `share` less costly and materially larger,
- increase adjacency frequency with a smaller grid or denser initial placement,
- add a more explicit give/help action instead of overloading adjacency share,
- move from the lightweight PPO harness to a stronger centralized-critic MAPPO/IPPO implementation,
- only after ceiling-floor separation is clean, rerun the 3-condition suite with larger seed counts.
