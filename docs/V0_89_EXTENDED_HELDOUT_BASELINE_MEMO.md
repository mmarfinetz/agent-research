# V0.89 Extended Held-Out Baseline Memo

Date: 2026-05-07

## Purpose

Expand the held-out audit from seeds 5--7 to seeds 5--14 and add a cleaner baseline suite:

- independent floor
- shared regeneration
- fixed hardcoded reward-shaped control
- shared regeneration with centralized critic

The centralized-critic condition keeps the same environment condition as shared regeneration and changes only the training-side critic architecture.

## Artifacts

- Runner: `analysis/run_extended_heldout_audit.py`
- Audit root: `runs/v0_89_extended_heldout_seed5_14`
- Manifest: `runs/v0_89_extended_heldout_seed5_14/manifest.csv`
- Condition means: `runs/v0_89_extended_heldout_seed5_14/tables/condition_means.csv`
- Margins: `runs/v0_89_extended_heldout_seed5_14/tables/margins.csv`
- Seed-bootstrap summary: `runs/v0_89_extended_heldout_seed5_14/tables/seed_bootstrap_summary.csv`

The audit reuses the existing v0.87 seed 5--7 floor/shared/hardcoded evaluations and adds 31 new train/eval runs.

## Results

Condition means across held-out seeds 5--14:

| Condition | C_policy | Lifetime | Share rate |
| --- | ---: | ---: | ---: |
| Independent floor | 0.0418 | 132.56 | 0.0778 |
| Shared regeneration | 0.0533 | 139.25 | 0.0801 |
| Shared regeneration, centralized critic | 0.0538 | 140.81 | 0.0810 |
| Fixed hardcoded control | 0.0587 | 121.50 | 0.1207 |

Seed-level margins:

- Shared - floor: mean +0.0115, positive on 9/10 seeds, seed-bootstrap 95% CI [+0.0060, +0.0166]
- Shared centralized critic - floor: mean +0.0120, positive on 9/10 seeds, seed-bootstrap 95% CI [+0.0054, +0.0179]
- Hardcoded - shared: mean +0.0054, positive on 7/10 seeds, seed-bootstrap 95% CI [-0.0053, +0.0158]

## Interpretation

The expanded held-out audit materially improves the publication case. The shared-floor result now generalizes across 10 held-out seeds by point estimate and seed-bootstrap interval, and the centralized-critic shared baseline does not change the story: it lands very close to the shared-regeneration result.

The fixed hardcoded control no longer reads as a clean ceiling. It has higher mean coupling and higher share rate, but it fails to beat shared on 3 of 10 held-out seeds and its mean hardcoded-shared seed-bootstrap interval crosses zero. This supports the revised mechanism framing: fixed hardcoded recipes are brittle, while shared ecological viability gives a robust aggregate shared-floor coupling increase.
