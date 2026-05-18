# V0.87 Held-Out Seed and Bootstrap Memo

Date: 2026-05-05

## Purpose

Run the highest-leverage publication audit:

1. evaluate independent floor, shared regeneration, and the original fixed hardcoded ceiling on held-out seeds 5, 6, and 7;
2. estimate episode-bootstrap confidence intervals for the main coupling margins;
3. decide how strongly the arXiv paper can state the shared-regeneration result.

## Artifacts

- Held-out training runs: `runs/v0_87_heldout_seed567_train`
- Held-out 100-episode evaluations: `runs/v0_87_heldout_seed567_eval100`
- Held-out audit manifest and bootstrap outputs: `runs/v0_87_heldout_seed567_audit`
- Development-seed bootstrap audit: `runs/v0_87_train_seed01234_perseed_ceiling_bootstrap`
- Bootstrap script: `analysis/bootstrap_coupling_ci.py`

## Held-Out Point Estimates

Seeds 5--7 were not used in the seed-0--4 sweep or ceiling repair process.

| Seed | Floor | Shared | Fixed ceiling | Shared - floor | Ceiling - shared |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0.0300 | 0.0462 | 0.0595 | +0.0162 | +0.0134 |
| 6 | 0.0360 | 0.0469 | 0.0563 | +0.0109 | +0.0095 |
| 7 | 0.0377 | 0.0539 | 0.0575 | +0.0162 | +0.0036 |

Mean point estimates:

- Floor: 0.0345
- Shared: 0.0490
- Fixed ceiling: 0.0578
- Shared - floor: +0.0144
- Ceiling - shared: +0.0088
- Ratio-of-means gap closure: 0.6206

## Bootstrap Results

The bootstrap resamples evaluation episodes as clusters, rather than resampling individual pair rows.

Held-out aggregate mean margins:

- Shared - floor: mean +0.0196, 95% CI [0.0074, 0.0322]
- Ceiling - shared: mean +0.0139, 95% CI [-0.0044, 0.0337]
- Ceiling - floor: mean +0.0335, 95% CI [0.0157, 0.0518]

Development seeds 0--4 aggregate mean margins:

- Shared - floor: mean +0.0227, 95% CI [0.0113, 0.0346]
- Oracle ceiling - shared: mean +0.0153, 95% CI [0.0002, 0.0305]
- Oracle ceiling - floor: mean +0.0380, 95% CI [0.0241, 0.0526]

Per-seed intervals remain wide at 100 evaluation episodes. In particular, the held-out seed-5 and seed-6 shared-floor intervals cross zero, and all development-seed oracle ceiling-minus-shared intervals cross zero individually.

## Publication Interpretation

This is a credibility upgrade for the main result. Shared regeneration beats the independent floor on every held-out point estimate, and the held-out aggregate shared-floor bootstrap interval is positive.

The right claim is aggregate generalization, not per-seed statistical dominance. The paper should say that 100 episodes are enough to support the mean shared-floor margin, but not enough to make every seed-level margin individually decisive.

The hardcoded story should also be moderated. The original fixed hardcoded ceiling brackets the held-out seeds by point estimate, so the strongest version of "no fixed oracle works" is not supported. The defensible statement is that fixed hardcoded recipes were brittle on the development/repair seeds, a 108-candidate repair sweep did not find a universal recipe there, and the per-seed oracle ceiling remains a point-estimate upper envelope rather than a statistically sharp per-seed bound.
