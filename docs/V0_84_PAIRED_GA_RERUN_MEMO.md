# v0.84 Paired-Ecology GA Rerun Memo

## Purpose

Rerun the paired ecology genetic search after the 5-seed hardcoded ceiling rescue exhausted, to see whether a stronger shared-vs-floor ecology could give the paper a cleaner promotion path.

## GA Run

Command family:

- shared base: `configs/v0_45_shared_regen_patchscope_pairedga_candidate003_contextjoint.yaml`
- floor base: `configs/v0_46_independent_patchscope_pairedga_candidate003_contextjoint.yaml`
- output: `runs/ga_paired_ecology_v0_45_v0_46_seed012_p4_g2_rerun`
- seeds: `0,1,2`
- eval episodes: `20`
- population: `4`
- generations: `2`

Best GA candidate:

- generation `1`, candidate `2`
- `gap_mean = 0.06109`
- `gap_min = 0.03217`
- `beats_fraction = 1.0`
- `shared_C_policy_alive = 0.10798`
- `floor_C_policy_alive = 0.04689`
- `shared_lifetime_sampled = 142.60`

Genome:

- `food_patch_background_scale = 0.1`
- `regen_base = 6`
- `shared_regen_gamma = 5.0`
- `shared_regen_spillover_count = 1`
- `shared_regen_spillover_radius = 1`
- `shared_regen_patch_min_capacity_fraction = 0.4`
- `consumption_window = 35`

Promoted config snapshots:

- `configs/v0_84_shared_regen_patchscope_pairedga_rerun_g1c2_contextjoint.yaml`
- `configs/v0_85_independent_patchscope_pairedga_rerun_g1c2_contextjoint.yaml`

## 5-Seed Audit

Audit output:

- `runs/v0_84_v0_85_floor_shared_audit_seed01234_eval100`

Settings:

- seeds: `0,1,2,3,4`
- eval episodes: `100`
- exact `v0.84/v0.85` genome, no additional search

Aggregate result:

- `shared_C_policy_alive = 0.04596`
- `floor_C_policy_alive = 0.03945`
- `gap_mean = 0.00652`
- `gap_min = -0.02224`
- `beats_fraction = 0.6`
- `shared_lifetime_sampled = 142.80`
- `floor_lifetime_sampled = 111.61`

Per-seed gaps:

- seed `0`: `+0.00965`
- seed `1`: `+0.03211`
- seed `2`: `+0.01916`
- seed `3`: `-0.00609`
- seed `4`: `-0.02224`

## Decision

The GA rerun found a strong 3-seed candidate, but the 5-seed 100-episode audit did not validate it as a clean promotion branch. It improves survival and keeps a positive mean shared-floor gap, but the sign is not stable across seeds `3` and `4`.

This is useful evidence for the paper narrative only as another pilot/search result. It should not replace the current promoted package unless the manuscript scope is narrowed back to a 3-seed exploratory result.

