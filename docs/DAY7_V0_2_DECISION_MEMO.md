# Day 7 Decision Memo: v0.2 Ceiling-Rescue Sprint

## 1. Scope And Execution

This sprint kept the Paper 1 scope freeze intact:

- one internal variable: energy,
- one resource: food,
- one rescue action: `share`,
- three conditions only: `independent`, `shared_regen`, `hardcoded`,
- no kin, no reputation, no hydration, no temperature, no empathy framing.

The sprint was executed as a ceiling-rescue check, not a paper run. The Day 4 gate was treated as load-bearing:

> do not proceed to the floor/shared v0.2 reruns if the hardcoded ceiling still fails to separate.

That gate failed, so Days 5-6 were intentionally not completed to avoid spending compute on a broken branch.

## 2. Day 1 Metric Audit On Existing Checkpoints

Corrected metric path:

- three evaluation modes: `deterministic_argmax`, `stochastic_sample`, `policy_distribution`,
- full policy-probability logging with `pi_i_0 ... pi_i_6`,
- alive filtering on the primary metric,
- JSD with Laplace smoothing,
- primary debug metric: `C_policy_alive`.

Seed-averaged audit results on the old checkpoints:

- floor: `C_argmax_alive = 0.043618`, `C_sampled_alive = 0.012678`, `C_policy_alive = 0.004197`
- ceiling: `C_argmax_alive = 0.041523`, `C_sampled_alive = 0.013971`, `C_policy_alive = 0.004002`
- shared: `C_argmax_alive = 0.031211`, `C_sampled_alive = 0.014757`, `C_policy_alive = 0.003497`

Interpretation:

- The old deterministic metric had been misleading.
- Under the corrected policy-probability metric, the old ceiling still does **not** separate from the old floor.
- This audit was useful as a measurement correction, not as evidence that the old policies had enough training.

## 3. Day 2 Positive Controls

Positive controls under the corrected metric:

- `oracle_helper`: `C_policy_alive = 0.069354`, `share_rate_policy = 0.011480`, `lifetime_policy = 231.03`
- `blind_neighbor_helper`: `C_policy_alive = 0.051784`, `share_rate_policy = 0.017109`, `lifetime_policy = 182.515`
- `greedy_forage`: `C_policy_alive = 0.038727`
- `random`: `C_policy_alive = 0.013942`

Interpretation:

- The metric is not broken.
- The action logging is not broken.
- The `share` pathway is capable of producing visible coupling-like signal under scripted policies.
- If learned ceilings still fail, the problem is training/credit or the helping mechanics, not the measurement implementation.

## 4. Day 3 Floor Diagnostic

500-update independent run, `learning_rate = 3e-4`.

Start vs end window summary:

- entropy: `1.0273 -> 0.9123`
- mean lifetime: `136.005 -> 89.2825`
- mean return: `-262.6887 -> -280.5051`
- first death step: `30.04 -> 21.995`
- share rate: `0.009842 -> 0.006305`

Interpretation:

- The policy is no longer near-uniform, so the v0.1 “no learning at all” failure mode was corrected.
- But the floor trainer is still unstable: by the end of the run, return and lifetime are worse, not better.
- This is not a clean Day 3 go signal.

## 5. Day 4 Hardcoded Ceiling Sweep

v0.2 mechanics:

- `grid_size = 8`
- `share_amount = 0.25`
- `share_overhead = 0.0`
- `share_idle_cost = 0.0`
- stochastic/policy evaluation with alive filtering

Seed-averaged `hardcoded` results:

- `alpha = 1.0`: `C_policy_alive = 0.002703`, `share_rate_sampled = 0.010941`, `lifetime_sampled = 89.19`
- `alpha = 2.0`: `C_policy_alive = 0.002782`, `share_rate_sampled = 0.011191`, `lifetime_sampled = 91.06`
- `alpha = 4.0`: `C_policy_alive = 0.002790`, `share_rate_sampled = 0.010993`, `lifetime_sampled = 92.04`

Critical observations:

- deterministic share rate stayed `0.0` across all three alpha settings,
- `C_policy_alive` barely moved from `alpha=1` to `alpha=4`,
- even `alpha=4` remained below the corrected old floor audit (`0.002790 < 0.004197`),
- the positive controls are much higher than every learned ceiling run.

Interpretation:

- The apparatus still cannot produce a clean hardcoded ceiling.
- Increasing `alpha` alone is not rescuing the coupling path.
- This is a learning/action-structure bottleneck, not a metric bug.

## 6. Decision

Decision C: redesign training/action structure.

Plainly:

- Do **not** run the v0.2 floor/shared-regeneration paper comparison yet.
- Do **not** compute or discuss `G_shared` from this branch.
- Do **not** treat Day 5-6 as pending compute that simply has not been launched. They were correctly stopped by the Day 4 gate.

## 7. Immediate Next Step

Next sprint order:

1. Strengthen the help-expression path before touching shared regeneration again.
2. Re-run the hardcoded ceiling only.
3. Only after a clean ceiling-floor separation exists, rerun the floor and shared conditions.

Prioritized changes:

- make `share` materially stronger than `0.25`, or make its effect more direct,
- increase encounter frequency further so adjacency is not the dominant bottleneck,
- inspect whether the BC warm start is being overwritten by unstable PPO updates,
- if the stronger share-mechanics sweep still fails, move to a stronger critic/training setup before touching ecological claims again.

Project-level conclusion:

Paper 1 is still blocked at the apparatus stage. The corrected measurement stack now works, the scripted controls validate the metric, but the learned hardcoded ceiling still does not separate. That means the next sprint should be about expressing coupling in the training/action path, not about re-running shared regeneration.
