# v0.8 Partner-Delta Rescue Note

## Selective label sanity

- `partner_reward_delta` produced ceiling-only supervision on the greedy `share_trigger` branch.
- Ceiling rollout sanity: `labeled_samples = 1`, `positive_samples = 1`, `negative_samples = 0`.
- Floor rollout sanity: `labeled_samples = 0`, `positive_samples = 0`, `negative_samples = 0`.

## Anchored micro compare

Setup:

- quick matched ceiling/floor comparison
- `total_updates = 6`
- `episodes_per_update = 2`
- warmstart kept
- per-update BC anchor kept
- `share_credit_aux_coef = 1.0`
- `share_credit_stride = 4`
- `share_credit_mode = partner_reward_delta`

Measured result:

- Ceiling `C_policy_alive = 0.0006581208`
- Floor `C_policy_alive = 0.0006581815`
- Both conditions had effectively identical sampled share rate and argmax share rate.

Interpretation:

- The selective signal existed, but the per-update BC anchor appeared to pin ceiling and floor to the same behavioral regime.

## No-anchor micro compare

Setup:

- quick matched ceiling/floor comparison
- `total_updates = 4`
- `episodes_per_update = 2`
- warmstart kept
- per-update BC anchor disabled
- `share_credit_aux_coef = 5.0`
- `share_credit_stride = 1`
- `share_credit_mode = partner_reward_delta`

Training signal:

- Ceiling update 0: `share_credit_samples = 17`, `share_credit_positive_rate = 0.5882`
- Ceiling update 3: `share_credit_samples = 12`, `share_credit_positive_rate = 0.3333`
- Floor updates: `share_credit_samples = 0`

Measured result:

- Ceiling `C_policy_alive = 0.0013871208`
- Floor `C_policy_alive = 0.0013868384`
- Ceiling `C_argmax_alive = 0.1615720`
- Floor `C_argmax_alive = 0.1615720`
- Sampled share rate remained matched at `0.0193788`

Interpretation:

- The new auxiliary is selective and active, but still does not create a practically meaningful ceiling-floor separation on this branch.

## Current read

- The bottleneck is no longer logging, eval mode, masking, or basic auxiliary plumbing.
- The ceiling branch now receives a differentiated partner-mediated training signal.
- That signal is still too weak, too sparse, or too poorly aligned with the actor to produce a usable hardcoded ceiling.

## Next run

- `v0.9` ceiling-only run launched from `configs/v0_9_ceiling_share075_grid6_greedy_cc_partnerdelta_noanchor_alpha8.yaml`
- Goal: determine whether longer training on the selective no-anchor branch can move the ceiling before adding more structural changes.
