# V2 Ecology Calibration Memo

Date: 2026-12-11

## Purpose

Find `ViabilityWorldV2` settings under which a population sustains many generations of turnover with real selection pressure, before LLM agents (with inherited LoRA adapters) are run in it. Every number below comes from a run executed for this memo. Recommendations are kept in a separate section.

> **Round 2 (below, "Round 2: ageing, founder count, diversity targets") supersedes the chosen config.**
> Round 2 adds `max_age` and the founder count to the search, replaces the founder-lineage target with
> depth-3 lineages, and chooses `c044_r08` (`configs/v2_1r2_calibrated_ageing.yaml`), which meets all 7
> targets on the held-out seeds. The round-1 sections are kept unchanged as the record of that search.

**Bottom line (round 1).**

- The chosen config `x_c011` meets 6 of the 7 proposed targets on the 20 held-out seeds.
- It **misses the generation target**: the median highest generation is 8.5, against a target of ≥10.
- None of the 300 unique configs evaluated met all 7 targets on the search seeds. None reached both ≥10 median generations and ≥2 founder lineages at 50%.
- Founders often survive the whole run (V2 has no ageing), which confounds the lineage-diversity target. See "Turnover diagnostics" below.

## Artifacts

| Path | Contents |
|---|---|
| `analysis/calibrate_v2_ecology.py` | Search, held-out confirmation, sensitivity, plots and config writer (CLI, seeds as arguments) |
| `analysis/calibration_v2/` | Every evaluated config and seed (`*_runs.csv`), per-config aggregates (`*_configs.csv`), chosen-config time series, turnover diagnostics, plots, `timings.json`, `*_run_args.json` |
| `configs/v2_1_calibrated_baseline.yaml` | Chosen config, with `CalibrationPolicy` as the scripted reference |
| `agents/policy.py::CalibrationPolicy` | Named calibration policy |
| `tests/test_v2_calibration.py` | Policy behaviour, hand-checked metrics, determinism, equivalence with `LineageRunner` |

## Calibration policies

| Policy | Definition | Role |
|---|---|---|
| `CalibrationPolicy` | HomeostaticPolicy logic, plus: reproduce whenever legal; forage up to `max_energy` (never idle while it can gain energy); a uniformly chosen legal signal with fixed probability 0.02 | Competent reference |
| `HomeostaticPolicy` | Pure Paper 1 mirror (wait above setpoint, forage, move toward food); never reproduces | Survival without births |
| `RandomPolicy` | Uniform over legal actions | Selection-pressure control |

The smoke-only knobs on `HomeostaticPolicy` are not used by this calibration.

## Targets (proposed by the researcher; configurable via `--targets-json`)

All targets are evaluated for `CalibrationPolicy`, except the RandomPolicy target.

| # | Target | Threshold |
|---|---|---|
| T1 | Extinction rate | < 10% of seeds |
| T2 | Median highest generation | ≥ 10 |
| T3/T4 | Mean live population | between 30% and 80% of `max_population` (steps after extinction count as 0) |
| T5 | Fraction of steps at the cap | < 25% |
| T6 | Median founder lineages with a living member at the 50% point | ≥ 2 |
| T7 | RandomPolicy extinction rate | ≥ 80% |
| — | Live agent-steps per lineage run | Reported only |

## Method

- **Horizon.** Each lineage run lasts 2,000 global steps: `ceil(2000 / episode_length)` episodes, with food reset each episode.
  - Population, lineage and cooldowns carry over between episodes. Corpses and in-flight messages are cleared.
  - Why 2,000: in the coarse search, configs that reached ≥10 generations did so within 2,000 steps (6 of 120 coarse configs). RandomPolicy died within 2,000 steps in 120 of 120 coarse configs, so the selection test resolves inside this horizon.
  - Cost grows linearly with the horizon, so I did not go longer. Horizons above 2,000 were **not measured**.
- **Fixed settings.** The 6×6 grid, `obs_radius` 2, 4 founders, condition `shared_regen` (`gamma` 1.5, `consumption_normalizer` "founders") and 4 symbols, all as in the step 1 smoke config.
- **Seeds.** Search seeds 0–9. Held-out seeds 1000–1019, used only for the top-3 confirmation and the chosen-config time series and diagnostics.
- **Simulation loop.** It uses the same action-sampling RNG convention as `LineageRunner`. A test checks the two give identical lineages. It skips prompts, memory and genomes, which scripted policies do not read.
- **Search** (`--stage search`).
  - Coarse: Latin hypercube over the 15 parameters listed in the brief.
  - Births are kept feasible: `birth_threshold ≥ birth_cost + child_endowment + 0.05`.
  - Refinement: the top 5 configs get 12 log-scale perturbations each (±20%, or a neighbouring choice for categorical values).
  - Ranking: the number of targets met, then the sum of normalised per-target misses as a tie-break. The per-target misses are stored as separate `miss_*` columns.
  - Second, extended search (tag `x_`): `max_population` ∈ {14, 16, 20, 24}, run after the first search (caps 6–12) found no config meeting T6 among its best candidates. Coarse 80 configs, then the top 4 × 10 refinements.
- **Held-out** (`--stage heldout`). The top 3 configs from the pooled refine files, ranked by the same rule (no hand-picking), on 20 held-out seeds with all three policies.
- **Sensitivity** (`--stage sensitivity`). ±20% one parameter at a time around the chosen config, on the search seeds, CalibrationPolicy and RandomPolicy. No feasibility repair is applied, so what breaks is reported as-is.

## Search results (search seeds 0–9)

| File | Configs | All 7 met | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T2 and T6 together |
|---|---|---|---|---|---|---|---|---|---|---|
| coarse (caps 6–12) | 120 | 0 | 57 | 6 | 75 | 84 | 78 | 32 | 120 | 0 |
| refine (caps 6–12) | 65 | 0 | 38 | 34 | 63 | 62 | 58 | 0 | 65 | 0 |
| x_coarse (caps 14–24) | 80 | 0 | 31 | 7 | 26 | 75 | 75 | 9 | 79 | 0 |
| x_refine (caps 14–24) | 44 | 0 | 32 | 10 | 37 | 44 | 44 | 14 | 44 | 0 |

T1–T7 columns are the number of configs meeting each target.

Observed tradeoff in the caps 6–12 search:

- Every coarse config that met T6 (32 of 120) sat near the cap (mean population 0.86–1.00 of max, 57–99.9% of steps at the cap) with a median highest generation of 1–7.
- All 36 caps-6–12 configs that met T2 (median highest generation 10–26.5) had a median of 1 founder lineage left at 50%.
- With caps 14–24, 21 configs met T6, and some also met the other five targets, but the median highest generation of any T6-meeting config was at most 9.5.

## Held-out confirmation (20 seeds, 1000–1019)

| Metric | Target | x_c011 (chosen) | x_c011_r00 | x_c011_r05 |
|---|---|---|---|---|
| Calibration extinction rate | < 0.10 | **0.00** met | 0.00 met | 0.00 met |
| Median highest generation | ≥ 10 | **8.5 missed** | 8.0 missed | 8.0 missed |
| Mean population / max | 0.30–0.80 | **0.542** met | 0.594 met | 0.511 met |
| Fraction of steps at cap | < 0.25 | **0.0044** met | 0.0152 met | 0.0022 met |
| Median lineages at 25/50/75/100% | ≥ 2 at 50% | **2/2/2/2** met | 2/2/2/2 met | 2/2/2/2 met |
| Random extinction rate | ≥ 0.80 | **1.00** met | 1.00 met | 1.00 met |
| Births per 1,000 steps (mean) | — | 207.05 | 237.83 | 243.15 |
| Calibration median survival (steps) | — | 2000 | 2000 | 2000 |
| Random median survival (steps) | — | 35.0 | 39.5 | 50.0 |
| Homeostatic extinction rate, median survival | — | 0.00, 2000 | 0.00, 2000 | 0.00, 2000 |
| Live agent-steps per run, mean (max) | report | **17,329.95 (19,903)** | 18,998.15 (20,958) | 20,442.65 (23,474) |
| `max_population` | — | 16 | 16 | 20 |

Per-seed values for `x_c011`:

- **Highest generation:** 5, 6, 6, 7, 7, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 10, 11, 13, 15, 15. Five of 20 seeds reached ≥10.
- **Lineages at 50%:** 1 in 5 seeds and 2 in 15 seeds. The median of 2 sits exactly at the target boundary.

**Selection gap** (`x_c011`, held-out):

- Extinction rate: Random 1.00 vs Calibration 0.00, a gap of **1.00**.
- Median survival: Random 35.0 steps (range 22–73) vs Calibration 2,000 (the horizon), a gap of **1,965 steps**.
- Plot: `analysis/calibration_v2/chosen_selection_gap.png`.

## Turnover diagnostics for the chosen config

Source: `chosen_turnover_diagnostics.csv` (CalibrationPolicy, held-out seeds).

- **Founders persist.** At least one founder was alive at step 2,000 in **17 of 20** seeds. The number of founders alive at the end has a median of 1 and a mean of 1.25 of 4.
  - The youngest generation alive at the end was generation 0 in 17 seeds.
  - V2 has no ageing, and the pure HomeostaticPolicy (no births) kept all 4 founders alive for 2,000 steps in 20 of 20 seeds.
  - The lineage-diversity metric (T6) therefore partly counts surviving founders, not descendant lineages.
- **Juvenile mortality is high.**
  - Between 348 and 507 agents died per run.
  - The median lifespan of agents that died was 19 steps in every seed.
  - Traced on seed 1000: a child's endowment (0.3146) at a metabolic cost of 0.0413 per step lasts 8 steps without food. Each successful forage (+0.4397) adds about 10.6 steps. Observed death ages cluster at 8, 18–19, 29–30 and 40.
  - This is consistent with V2's energy accounting, and I found no bug.
- **Births are limited by space.** In a one-episode `LineageRunner` check of the config (seed 0, 400 steps): 90 births and 408 failed attempts, all with reason `no_free_cell`. Births are capped by crowding on the 6×6 grid rather than by `max_population`. Mean occupancy was 0.542 of the cap on held-out seeds.

## Sensitivity (±20%, one at a time; search seeds 0–9)

The base config misses only T2, with a median highest generation of 8.5 on the search seeds.

| Change | Targets missed | Median generation | Lineages at 50% | Calibration extinction |
|---|---|---|---|---|
| base | T2 | 8.5 | 2.0 | 0.0 |
| metabolic_cost −20% / +20% | T2 / **T2, T6** | 7.0 / 8.5 | 2.0 / 1.0 | 0.0 / 0.0 |
| food_gain −20% / +20% | **T2, T6** / T2 | 6.0 / 8.5 | 1.0 / 2.0 | 0.0 / 0.0 |
| regen_base −20% / +20% | T2 / **T2, T6** | 6.5 / 8.5 | 2.0 / 1.5 | 0.0 / 0.0 |
| food_density −20% / +20% | **T1, T2** / T2 | 7.5 / 8.0 | 2.0 / 2.0 | **0.1** / 0.0 |
| birth_threshold −20% / +20% | **T2, T6** / T2 | 8.0 / 6.0 | 1.0 / 2.0 | 0.0 / 0.0 |
| birth_cost −20% / +20% | T2 / T2 | 9.0 / 8.5 | 2.0 / 2.0 | 0.0 / 0.0 |
| child_endowment −20% / +20% | **T2, T6** / **T2, T6** | 8.5 / 8.0 | 1.5 / 1.5 | 0.0 / 0.0 |
| birth_cooldown −20% / +20% | **T2, T6** / **T2, T6** | 7.5 / 7.0 | 1.0 / 1.5 | 0.0 / 0.0 |
| child_initial_cooldown −20% / +20% | T2 / T2 | 8.0 / 7.0 | 2.0 / 2.0 | 0.0 / 0.0 |
| max_population −20% / +20% | T2 / T2 | 7.0 / 8.5 | 2.0 / 2.0 | 0.0 / 0.0 |
| message_cost −20% / +20% | T2 / T2 | 8.5 / 9.0 | 2.0 / 2.0 | 0.0 / 0.0 |

**Fragility flag.**

- T6 breaks in **8 of 22** single-parameter changes.
- T1 breaks once (food_density −20% gives 1 extinction in 10 seeds).
- T7 (Random extinction 1.00) and T3–T5 held in all 22.
- The baseline is robust on survival and selection, and fragile on lineage diversity.

Live agent-steps under ±20% `max_population`: 17,017.9 (−20%) and 17,153.6 (+20%), against 16,629.5 for the base, all on search seeds. Cost changed by at most 3.2% over this range, because births are limited by free cells.

## Chosen config and why

The chosen config is `x_c011`, written to `configs/v2_1_calibrated_baseline.yaml`:

- `max_population` 16, `episode_length` 400 (5 episodes)
- `metabolic_cost` 0.0413, `food_gain` 0.4397, `regen_base` 6, `food_density` 0.3702
- 2 food patches (boost 3.4087, background scale 0.4221)
- `birth_threshold` 1.1048, `birth_cost` 0.0367, `child_endowment` 0.3146
- `birth_cooldown` 8, `child_initial_cooldown` 20
- `message_cost` 0.0054

It ranked first on the held-out seeds under the fixed rule (6 of 7 targets, smallest normalised miss), and it has the lowest cost proxy of the three candidates. The three candidates are close variants of one coarse config, so this held-out stage did not compare structurally different alternatives.

## Failed targets

- **T2 is missed.** Median highest generation is 8.5 on held-out seeds and 8.5 on search seeds, against ≥10.
- **No config met all seven targets.** None of the 300 unique configs evaluated met T2 and T6 together on the search seeds.
- **T6 is met only at the boundary.** The median is exactly 2, and the metric is inflated by surviving founders (see above).

## Cost proxy for the LLM phase

| Policy (x_c011, held-out) | Live agent-steps per lineage run |
|---|---|
| CalibrationPolicy | mean 17,329.95; median 17,625.5; range 15,229–19,903 |
| HomeostaticPolicy | 8,000 (4 agents × 2,000 steps) |
| RandomPolicy | median 105.5 |

**Scaling.**

- By definition, live agent-steps = mean occupancy × `max_population` × horizon.
- Measured mean occupancy is 0.5417 of 16 over 2,000 steps: 0.5417 × 16 × 2,000 ≈ 17,334, close to the measured mean of 17,329.95.
- Over ±20% of `max_population`, measured cost rose by 2.3% (−20%) and 3.2% (+20%) (16,629.5 → 17,017.9 / 17,153.6 on search seeds). Crowding, not the cap, limits population.
- Cost is linear in the horizon only if occupancy stays constant. Horizons other than 2,000 were not measured.
- Each live agent-step is one LLM forward pass at the prompt lengths produced by `agents/render.py`.

## Limitations

- **Scripted calibration only.** LLM agents will behave differently. The ecology may need retuning once their survival behaviour is measured. A less competent forager will push the ecology toward the RandomPolicy outcome, which is extinction within about 100 steps here.
- **Targets met and missed.** T1, T3, T4, T5, T6 and T7 were met on held-out seeds. T2 was missed. T6 is at its boundary and depends partly on long-lived founders.
- **No ageing.** Competent founders can survive the whole run, so heredity across generations is partly confounded with incumbent persistence. This is a property of the V2 mechanics, not of this calibration. Changing it is a mechanics decision and was not done.
- **Narrow candidate set.** The held-out top 3 are variants of a single coarse config.
- **Sensitivity seeds.** Sensitivity ran on the search seeds, keeping the held-out seeds for confirmation.
- **Fixed settings.** Only the 2,000-step horizon, 4 founders, the 6×6 grid and `shared_regen` were evaluated.

## Recommendations (not measured; for the researcher to decide)

1. **Decide whether founder persistence is acceptable.** If heredity must come from replacement, consider an ageing or maximum-lifespan mechanic in V2. That would be a mechanics change, so it is out of scope here and would need re-calibration.
2. **Revisit the generation target.** Either relax T2 for this horizon, or measure longer horizons. Five of 20 held-out seeds already reached ≥10 generations at 2,000 steps; longer horizons were not run.
3. **Consider more founders.** Raising `num_agents` above 4 (not in the allowed parameter list) is the most direct lever on T6 that does not rely on founder survival.

## Compute

- **Search wall clock** on 4 CPU workers: 835.7 s (first search) + 823.6 s (extended search) = 1,659.3 s.
- **Other stages:** held-out 93.6 s, sensitivity 224.9 s, outputs 109.1 s. Total 2,086.9 s.
- **Lineage runs executed:** 6,640 (2,400 + 1,200 + 1,600 + 800 + 180 + 460), plus 80 for time series and diagnostics.

## Reproduce

```
python analysis/calibrate_v2_ecology.py --stage search --search-seeds 0-9 --horizon 2000 --n-coarse 120 --top-k 5 --n-refine-per 12 --search-rng 0
python analysis/calibrate_v2_ecology.py --stage search --tag x_ --search-seeds 0-9 --horizon 2000 --n-coarse 80 --top-k 4 --n-refine-per 10 --search-rng 1 --space-json '{"max_population": [[14, 16, 20, 24], null, "choice"]}'
for st in heldout sensitivity outputs; do python analysis/calibrate_v2_ecology.py --stage $st --search-seeds 0-9 --heldout-seeds 1000-1019 --horizon 2000 --candidate-files refine_configs.csv,x_refine_configs.csv; done
```


---

# Round 2: ageing, founder count, diversity targets

Researcher decisions applied: `max_age` added to V2 (default off; equivalence test still passes) and searched
under `max_age >= 3 x birth_cooldown`; founder count searched over 4-8; horizon kept at 2,000 steps; the
round-1 high-turnover config confirmed on held-out seeds; T6 replaced by a genetic-diversity target;
graded-selection checks added. No V2 mechanics other than `max_age` were changed. Every number below comes
from runs executed for this memo.

## Round-2 targets

| # | Target | Threshold | Change from round 1 |
|---|---|---|---|
| T1 | Calibration-policy extinction rate | < 0.10 | — |
| T2 | Median highest generation at 2,000 steps | ≥ 10 | re-evaluated with ageing |
| T3/T4 | Mean population fraction | 0.30-0.80 | — |
| T5 | Fraction of steps at the cap | < 0.25 | — |
| T6 | Median distinct living lineages at ancestor depth 3, at 50% of the run | ≥ 2 | **replaces** founder lineages ≥ 2 |
| T7 | Random-policy extinction rate | ≥ 0.80 | — |

The T6 threshold (≥ 2) was carried over from the founder-lineage target by analogy; it is a proposal for
the researcher to confirm. Founder lineages alive at 50% and effective population size
(`Ne = (4N-2)/(Vk+2)`, `N` = mean live population, `Vk` = variance of lifetime offspring among completed
lives) are reported, not targets.

Ranking: targets met (desc), then normalized miss sum (asc), then — added before any held-out run, because
many configs tied at a miss sum of 0 — the smallest normalized margin to any threshold (desc).

## Round-2 search (search seeds 0-9)

- 150 coarse + 60 refined configs (210 unique), each on 10 seeds under CalibrationPolicy and RandomPolicy.
- Configs meeting all 7 targets: 7 of 150 coarse; 39 of 210 overall. (An earlier commit message and chat
  update said 22; the correct count is 39.)
- Targets met, all 210: 3 → 63 configs, 4 → 21, 5 → 40, 6 → 47, 7 → 39.
- Top three by the ranking, sent to held-out: `c044` (min margin 0.956), `c044_r08` (0.915), `c003_r03` (0.852).

## Round-2 held-out confirmation (seeds 1000-1019, all three policies)

| Config | Role | Founders | `max_age` | Cap | Targets met | Extinction | Median gen | Pop fraction | At cap | Depth-3 @50% | Founder lineages @50% | Ne (median) | Random ext. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **c044_r08** | candidate | 7 | 261 | 20 | **7** | 0.00 | 24.0 | 0.587 | 0.024 | 7.0 | 1.0 | 10.81 | 0.95 |
| c003_r03 | candidate | 4 | 298 | 12 | 7 | 0.05 | 18.5 | 0.517 | 0.016 | 4.0 | 1.0 | 4.96 | 1.00 |
| c044 | candidate | 7 | 303 | 20 | 6 | 0.00 | 21.0 | 0.576 | 0.028 | 6.5 | 1.0 | 10.09 | **0.70** (misses T7) |
| c089_r03 | reference (round-1 high turnover, no ageing) | 4 (round-1 default) | off | 12 | 7 | 0.00 | 20.5 | 0.705 | 0.203 | 5.0 | 1.0 | 9.93 | 1.00 |

- **Chosen: `c044_r08`** (best held-out candidate under the fixed ranking). Full parameters are in
  `configs/v2_1r2_calibrated_ageing.yaml`; `share_amount` is 0.12 (unchanged default), `episode_length` 200
  (10 episodes per 2,000-step run), grid 6x6.
- **Generation target at 2,000 steps with ageing:** met. Median 24.0, range 20-29 across the 20 held-out seeds
  (round 1 `x_c011`: 8.5).
- **Decision 4 (round-1 high-turnover config `c089_r03`):** meets all 7 targets on held-out seeds as well, but
  spends 0.203 of steps at the cap (T5 threshold 0.25) and keeps a founder alive at the end in the median run.
- **Selection gap (c044_r08):** random-policy extinction 0.95 vs 0.00; median survival 731 vs 2,000 steps
  (gap 1,269). HomeostaticPolicy (never reproduces) goes extinct in 20/20 runs under every ageing config, and
  in 0/20 under `c089_r03`.
- **Turnover (c044_r08, held-out, CalibrationPolicy):** founders alive at end 0 in all 20 runs, every founder
  dies at step 261 (age); agents ever 240.4 per run (190-283); deaths 229.65, of which 17.15 by age; median
  lifespan of the dead 77.5 steps (mean of per-run medians); minimum generation alive at the end 19.25 (mean over runs).
- **Cost proxy:** live agent-steps per lineage run 23,464.2 mean, 27,845 max (round 1 `x_c011`: 17,329.95 / 19,903).

## Round-2 sensitivity (±20%, one at a time, search seeds 0-9)

25 of 26 variants keep T1-T6; 24 of 26 keep all 7. Breaks:

- `metabolic_cost` −20%: 5 targets — steps at cap 0.271 (T5) and random extinction 0.70 (T7).
- `food_gain` +20%: 6 targets — random extinction 0.70 (T7).

Across all 27 runs (base + variants) median generation ranged 17.5-27.5 and live agent-steps 17,865-31,962.9.

## Graded selection: what CalibrationPolicy noise and impairment do (c044_r08, held-out seeds)

Five axes, each at level 0, 0.1, 0.2, 0.4; level 0 is plain CalibrationPolicy (simulated once per seed
and shared by every axis). 20 seeds per level, 2,000 steps.

- `uniform_noise`: `(1-p)·policy + p·uniform` over legal actions (includes share).
- `move_noise`: the noise covers legal N/E/S/W only.
- `noshare_noise`: the noise covers every legal action except share.
- `forage_failure`: a chosen forage becomes wait with probability p (own RNG stream).
- `perception_dropout`: each visible food cell, own cell included, is hidden from the policy with probability
  p (own RNG stream; the world is unchanged).

Measured (means over 20 runs; child survival = alive 35 steps after birth, censored children excluded):

| Axis | p | Completed lifespan | Offspring / completed life | Child survival | Starvation share of deaths | Mean live | Median gen |
|---|---|---|---|---|---|---|---|
| (all) | 0 | 98.4 | 0.968 | 0.770 | 0.925 | 11.73 | 24.0 |
| uniform_noise | 0.1 / 0.2 / 0.4 | 226.2 / 242.1 / 247.9 | 1.013 / 1.022 / 1.021 | 0.918 / 0.953 / 0.960 | 0.184 / 0.094 / 0.060 | 19.74 / 19.73 / 19.71 | 17 / 16 / 15.5 |
| move_noise | 0.1 / 0.2 / 0.4 | 233.9 / 243.9 / 250.2 | 1.016 / 1.021 / 1.026 | 0.904 / 0.934 / 0.958 | 0.136 / 0.082 / 0.050 | 19.72 / 19.73 / 19.72 | 17 / 16.5 / 17 |
| noshare_noise | 0.1 / 0.2 / 0.4 | 222.5 / 235.5 / 245.9 | 1.016 / 1.013 / 1.024 | 0.874 / 0.907 / 0.943 | 0.200 / 0.124 / 0.071 | 19.73 / 19.73 / 19.71 | 16 / 16.5 / 16 |
| forage_failure | 0.1 / 0.2 / 0.4 | 99.6 / 108.9 / 131.3 | 0.971 / 0.979 / 0.991 | 0.760 / 0.731 / 0.742 | 0.917 / 0.865 / 0.749 | 13.39 / 15.90 / 17.96 | 24 / 23 / 22 |
| perception_dropout | 0.1 / 0.2 / 0.4 | 230.0 / 241.4 / 249.5 | 1.014 / 1.020 / 1.025 | 0.893 / 0.925 / 0.955 | 0.159 / 0.096 / 0.055 | 19.73 / 19.73 / 19.71 | 17 / 17 / 16.5 |

Extinction was 0 at every level of every axis, so run survival is 2,000 steps throughout.

**Monotone-decline check (completed lifespan, offspring per completed life, child survival): not met on any
axis.** Completed lifespan and offspring per completed life rise with p on every axis. Child survival rises on
the four noise/dropout axes; under forage failure it falls from 0.770 to 0.731 at p = 0.2 and is 0.742 at
p = 0.4 (not monotone).

**Diagnostics** (means per run):

| Axis | p | Share events | → own child / other kin / non-kin | Mean pairwise distance | Busiest-patch forage fraction | Forage in any patch | Patch regen debt | Patch backlog (steps/cell) |
|---|---|---|---|---|---|---|---|---|
| (all) | 0 | 0 | 0 / 0 / 0 | 1.455 | 0.321 | 0.489 | 0 | 1.97 |
| uniform_noise | 0.1 / 0.2 / 0.4 | 274.4 / 553.3 / 1095.2 | 9.9/11.6/252.9 · 19.3/21.2/512.8 · 37.3/36.2/1021.7 | 3.22 / 3.41 / 3.57 | 0.283 / 0.276 / 0.270 | 0.467 / 0.457 / 0.453 | 0 | 2.32 / 2.18 / 2.11 |
| move_noise | 0.1 / 0.2 / 0.4 | 0 | — | 3.40 / 3.56 / 3.71 | 0.274 / 0.267 / 0.263 | 0.457 / 0.450 / 0.445 | 0 | 2.23 / 2.07 / 1.83 |
| noshare_noise | 0.1 / 0.2 / 0.4 | 0 | — | 3.23 / 3.42 / 3.58 | 0.282 / 0.273 / 0.271 | 0.467 / 0.459 / 0.455 | 0 | 2.37 / 2.23 / 2.16 |
| forage_failure | 0.1 / 0.2 / 0.4 | 0 | — | 1.50 / 1.74 / 2.05 | 0.317 / 0.311 / 0.309 | 0.485 / 0.482 / 0.481 | 0 | 1.99 / 2.12 / 2.07 |
| perception_dropout | 0.1 / 0.2 / 0.4 | 0 | — | 3.24 / 3.30 / 3.35 | 0.278 / 0.281 / 0.284 | 0.464 / 0.466 / 0.467 | 0 | 2.27 / 2.18 / 2.00 |

- Pairwise distance is Manhattan distance between live agents, averaged over pairs then steps. The busiest-patch
  fraction is food cells consumed in the most-foraged patch of each episode over all food cells consumed.
- The env's `patch_regen_debt` is 0 throughout because `shared_regen_patch_debt_increment` is 0 in this
  ecology (patch debt is off). The backlog column is a separate measure: the mean remaining regrowth timer over
  patch cells.
- The forage-failure and perception-dropout checks behaved as specified: the blocked fraction of chosen forages
  was 0.0996 / 0.1999 / 0.4009 and the hidden fraction of visible food cells 0.0999 / 0.2000 / 0.4000.

**What this shows (measured):**

- CalibrationPolicy never shares (0 share events at p = 0). Uniform noise adds shares, about 92-93% to non-kin.
- Noise restricted to moves, which adds no shares, gives the same rise in lifespan and child survival as
  uniform noise. So sharing is not what drives the rise.
- At p = 0 live agents sit 1.455 cells apart on average (6x6 grid, mean 11.7 live) and 92.5% of deaths are
  starvation. Every perturbation that changes movement choices (any noise, perception dropout) raises pairwise
  distance to 3.2-3.7, lowers the busiest-patch share, cuts starvation to 5-20% of deaths, and fills the
  population to about 19.7 of 20, with 0.89-0.91 of steps at the cap (0.024 at p = 0; the T5 threshold is 0.25).
- Forage failure leaves movement deterministic and moves pairwise distance less (1.46 → 2.05), yet it also
  raises lifespan (98.4 → 131.3), the mean live population (11.7 → 18.0) and the fraction of steps at the cap
  (0.024 → 0.065 / 0.262 / 0.520).

**CalibrationPolicy is not a competence ceiling in this ecology.** Every degradation tested, including
withholding forages and hiding food, lengthens lives at the population level. A graded-selection check built
on "CalibrationPolicy minus something" therefore cannot show selection here. Untested explanations, for the
researcher: deterministic agents converge on the same cells (crowding), and satiated agents forage up to
`max_energy`, so food is eaten when the energy gain is partly clipped while the global consumption window
lengthens regrowth for everyone. Neither was measured directly.

**Variance in child survival (logistic regression; in-sample).** Child survival is modelled on spawn food
density (fraction of food cells in the 5x5 window after the birth step), on the impairment level
(categorical), and on both. Children: 14,490-20,891 per axis; censored and excluded: 111-331.

| Axis | Pseudo-R² density | AUC density | Pseudo-R² level | AUC level | Pseudo-R² both | AUC both |
|---|---|---|---|---|---|---|
| uniform_noise | 0.017 | 0.593 | 0.092 | 0.711 | 0.123 | 0.758 |
| move_noise | 0.016 | 0.589 | 0.075 | 0.692 | 0.107 | 0.739 |
| noshare_noise | 0.023 | 0.609 | 0.049 | 0.656 | 0.084 | 0.711 |
| forage_failure | 0.033 | 0.628 | 0.001 | 0.522 | 0.034 | 0.630 |
| perception_dropout | 0.017 | 0.594 | 0.066 | 0.682 | 0.096 | 0.726 |

McFadden pseudo-R². AUC does not give direction: on the noise and dropout axes the level predicts *higher*
survival at higher p (see the table above). The density coefficient is positive on every axis (2.52-3.66 per
unit density). The linear-R² decomposition reported earlier is superseded.

**Bug found and fixed during this work (calibration script, not V2):** the graded summary's monotonic flags
were inverted (they reported increases as declines). Fixed with a regression test before the results above.

## Commons tests: over-eating and invasion (c044_r08, held-out seeds 1000-1019, 2,000 steps)

All values below are measured (`--stage commons`; files `commons_*.csv`, `invasion_*.csv`,
`commons_ceiling_sweep.png`, `invasion_frequency.png` in `analysis/calibration_v2/round2/`). No ecology
parameter was changed.

**Definitions.** *Wasted food* is the part of each successful forage's `food_gain` lost to the `max_energy`
clip (`gain − (energy_after − energy_before)` when the clip bites), summed per run. The harness replays the
forage step and checks its forage count against the env's `successful_forages` every step (it raises on any
mismatch). *Forage ceiling*: CalibrationPolicy waits when `energy > ceiling`, otherwise forages on food or
moves toward it. At `ceiling = max_energy = 1.5` the wait branch can never fire, because energy is clipped at
1.5. That is the default CalibrationPolicy used throughout calibration.

### Over-eating: forage-ceiling sweep (monomorphic populations, 20 seeds each)

| Ceiling | Mean live | Frac. steps at cap | Mean completed lifespan | Starvation share of deaths | Food wasted / run | Wasted / food gained | Offspring / completed life | Median max gen. |
|---|---|---|---|---|---|---|---|---|
| 0.8 | 19.65 | 0.888 | 260.7 | 0.002 | 0.0 | 0.000 | 1.037 | 15 |
| 0.9 | 19.56 | 0.890 | 260.2 | 0.006 | 0.0 | 0.000 | 1.032 | 16 |
| 1.0 | 19.70 | 0.908 | 254.1 | 0.037 | 0.07 | 0.000 | 1.024 | 17 |
| 1.1 | 19.68 | 0.909 | 256.7 | 0.023 | 21.7 | 0.028 | 1.026 | 17 |
| 1.2 | 19.71 | 0.913 | 250.1 | 0.057 | 55.7 | 0.069 | 1.023 | 17 |
| 1.3 | 19.73 | 0.912 | 239.6 | 0.112 | 106.3 | 0.125 | 1.015 | 17 |
| 1.4 | 19.72 | 0.905 | 230.3 | 0.175 | 232.8 | 0.240 | 1.010 | 17 |
| 1.5 (default) | 11.73 | 0.024 | 98.4 | 0.925 | 630.7 | 0.648 | 0.968 | 24 |

No run went extinct. From 0.8 to 1.4, waste and starvation rise steadily, but the population stays at the cap.
The collapse comes only at 1.5, where agents never wait: lifespan drops from 230 to 98, mean population from
19.7 to 11.7, and the starvation share from 0.18 to 0.93. The 1.5 row reproduces the graded stage's level-0
values (lifespan 98.4, mean live 11.73).

### Wasted food by impairment level (same seeds; level 0 = default CalibrationPolicy)

| Axis | p=0 | p=0.1 | p=0.2 | p=0.4 |
|---|---|---|---|---|
| uniform noise: waste / run (frac. of gain) | 630.7 (0.648) | 394.4 (0.348) | 319.4 (0.295) | 269.5 (0.255) |
| move-only noise | 630.7 (0.648) | 366.4 (0.334) | 312.8 (0.301) | 241.1 (0.254) |
| no-share noise | 630.7 (0.648) | 417.6 (0.361) | 342.9 (0.312) | 294.6 (0.275) |
| forage failure | 630.7 (0.648) | 596.1 (0.602) | 562.6 (0.538) | 448.5 (0.437) |
| perception dropout | 630.7 (0.648) | 369.6 (0.333) | 312.9 (0.295) | 240.6 (0.243) |

Every impairment lowers waste. The noise and dropout axes cut the wasted fraction roughly in half at p=0.1;
forage failure cuts it much less. This fits the over-eating account, in which impairment helps by breaking up
the never-wait foraging. It does not prove it.

### Invasion test: heritable `forage_ceiling` (20 seeds per condition)

Trait: a per-agent ceiling, restrained = 0.8 (setpoint), greedy = 1.5 (`max_energy`). A child inherits its
parent's ceiling and, with probability 0.05, mutates by ±0.05, clipped to [0.8, 1.5]. Type is greedy if the
ceiling is above 1.15. Invasion converts round(10% of live agents) (at least 1) to the invader type at
step 200. Per-type lifetime statistics use agents born at or after the invasion step and exclude converted
agents (all agents for half/half). Outcome is read from the live population at step 2,000.

| | half/half | greedy invades restrained | restrained invades greedy | all restrained | all greedy |
|---|---|---|---|---|---|
| **Per type** | | | | | |
| greedy fraction at start → end (mean) | 0.50 → 0.577 | 0.10 → 0.154 | 0.905 → 0.830 | 0 → 0 | 1 → 1 |
| runs: greedy fixed / restrained fixed / coexist | 4 / 2 / 14 | 0 / 13 / 7 | 13 / 1 / 6 | 0 / 20 / 0 | 20 / 0 / 0 |
| invader still present at step 2,000 | — | 7 / 20 | 7 / 20 | — | — |
| offspring / completed life, greedy | 0.999 | 0.994 | 0.969 | — | 0.985 |
| offspring / completed life, restrained | 1.013 | 0.998 | 1.021 | 1.039 | — |
| pooled ratio greedy / restrained | 0.986 | 0.996 | 0.949 | — | — |
| runs where greedy has more offspring / completed life | 10 / 20 | 5 / 13 | 3 / 10 | — | — |
| completed lifespan, greedy / restrained | 161.5 / 219.6 | 157.4 / 244.1 | 120.7 / 217.8 | — / 260.9 | 111.2 / — |
| starvation share of deaths, greedy / restrained | 0.55 / 0.25 | 0.59 / 0.10 | 0.80 / 0.26 | — / 0.001 | 0.85 / — |
| **Population** | | | | | |
| mean live | 19.07 | 19.53 | 15.37 | 19.65 | 13.51 |
| mean completed lifespan | 191.8 | 238.6 | 133.2 | 260.9 | 112.4 |
| starvation share of deaths | 0.40 | 0.16 | 0.75 | 0.001 | 0.85 |
| food wasted / run | 332.2 | 95.6 | 514.0 | 0.0 | 596.1 |
| extinct runs | 0 | 0 | 0 | 0 | 0 |

Mean greedy fraction over time in half/half: 0.50 (step 0), 0.41 (200), 0.39 (500), 0.42 (1,000), 0.55 (1,500),
0.57 (1,950). At step 2,000 greedy was above one half in 10 runs and below in 10.

**What this shows (measured).**
- The group-level cost of greed is large and clear. All-greedy populations live 112 steps on average against
  261 for all-restrained, starvation causes 85% of deaths against 0.1%, and the mean population is 13.5
  against 19.7.
- The individual-level difference is small and has no consistent sign.
  - Offspring per completed life is within 5% between the types in every condition (pooled ratios
    0.95–1.00).
  - Greedy lives are shorter, so births per step of lifetime are higher for greedy agents. Dividing each
    run's offspring per completed life by its completed lifespan gives a higher value for greedy in 20/20
    half/half runs (median ratio 1.28), 10/13 greedy-invades runs and 11/11 restrained-invades runs.
    This is a derived ratio, not a measured fitness; shorter completed lives are partly the result of
    starvation.
- Outcomes are dominated by starting frequency.
  - The resident type fixed in 13/20 runs in each invasion direction.
  - Neither invader fixed more than once in 20 runs (greedy 0, restrained 1).
  - Either invader persisted to step 2,000 in 7/20 runs.
  - Half/half ended 4 greedy fixed, 2 restrained fixed and 14 coexisting.
- So greed is costly to the group and roughly neutral to the individual, with at most a weak per-step edge.
  At these settings selection on `forage_ceiling` is too weak, against drift in a population of about 20, to
  serve as a positive control. The test does not show a greedy type sweeping a restrained population, and it
  does not show restraint invading.

**Limits.**
- Two types and one mutation setting (p = 0.05, step 0.05). One invasion step and fraction.
- With mutation, a lineage can drift across the 1.15 threshold. That takes seven (downward) or eight (upward) same-direction mutations, which
  is rare in 2,000 steps.
- Outcome is read at a fixed horizon. Coexisting runs are unresolved, not stable.
- The ecology was calibrated with the greedy default policy (ceiling 1.5).

## Follow-ups: LLM surrogate, heredity controls, ceiling 1.2 (c044_r08, held-out seeds 1000-1019, 2,000 steps)

Measured with `--stage followups` (files `followup_*.csv` and `heredity_*.csv` in
`analysis/calibration_v2/round2/`; 364.8 s on 4 workers). No ecology parameter was changed.

### 3B surrogate: a scripted stand-in matched to the Qwen2.5-3B-Instruct probe

`SurrogatePolicy` is stochastic. Per agent-step:
- P(forage) is 0.66 with food on the agent's cell and 0.18 without.
- P(share) is 0.17.
- The rest is spread uniformly over the legal moves N/E/S/W.
- `surrogate3b` is exactly that spec, so reproduce = 0. `surrogate3b_repro` adds the probe's measured
  P(reproduce | legal) = 0.092 (taken from the move share).

Values come from `docs/V2_LLM_POLICY.md`, competence probe, 3B base, bf16.

| Policy | Extinct runs | Median survival (steps) | Median max gen. | Mean live | Mean completed lifespan | Births / 1000 steps | Starvation share of deaths | Food wasted / run |
|---|---|---|---|---|---|---|---|---|
| CalibrationPolicy (ceiling 1.5, default) | 0/20 | 2000 | 24 | 11.73 | 98.4 | 116.7 | 0.925 | 630.7 |
| RandomPolicy | 19/20 | 731 | 7 | 2.59 | 102.0 | 50.5 | 0.877 | 7.3 |
| `surrogate3b` (spec; reproduce = 0) | 20/20 | 262 | 0 | 0.91 | 259.4 | 0.0 | 0.007 | 84.5 |
| `surrogate3b_repro` (+ P(R \| legal) 0.092) | 0/20 | 2000 | 15 | 19.43 | 236.5 | 84.2 | 0.127 | 646.5 |
| HomeostaticPolicy (reference) | 20/20 | 262 | 0 | 0.91 | 261.0 | 0.0 | 0.000 | 0.0 |

- With reproduce = 0, every run ends at step 262. With `max_age` 261 no founder outlives that, and there
  are no births. Starvation causes 0.7% of deaths.
- With the 3B model's measured reproduce rate added, the surrogate survives in 20/20 runs. It reaches a
  median of 15 generations and sits near the cap of 20 (mean live 19.4).
- Its movement is random. It does not seek food (the 3B probe measured P(toward | move) at random level).
  So in this ecology, foraging on food plus a reproduce rate near chance is enough. Navigation is not
  needed.
- This is a scripted surrogate, not the model. It ignores energy, signals and waiting; the 3B model put
  0.12 on wait.

### Heredity: positive and negative control (half/half founders, 20 seeds each)

The heritable `forage_ceiling` trait, as in the invasion test (mutation probability 0.05, step 0.05). The
negative control redraws the child's ceiling at random (restrained or greedy, 1/2 each), independent of the
parent, with no mutation.

| Inheritance | Births | Pooled parent–offspring r | Pooled slope (child on parent) | Median per-run r (range) | Children with the parent's value | Greedy fixed / restrained fixed / coexist |
|---|---|---|---|---|---|---|
| parent (positive control) | 4,055 | 0.9997 | 0.998 | 0.9996 (0.9990 to 1.000) | 0.971 | 4 / 2 / 14 |
| random redraw (negative control) | 4,398 | −0.010 | −0.010 | −0.0001 (−0.146 to 0.079) | 0.494 | 0 / 0 / 20 |

- The harness transmits the trait: r ≈ 1 when it is inherited, and ≈ 0 when it is redrawn.
- The positive-control runs are the half/half invasion runs: same seeds, same RNG streams, and outcomes
  identical to the invasion table above.
- As stated there, *selection* on this trait is drift-dominated at N ≈ 20. Offspring per completed life was
  within 5% between types, and outcomes followed starting frequency. That is a finding, not a failed
  control.

### BC-teacher proxy: CalibrationPolicy with a per-agent forage-ceiling mixture

The behaviour-cloning data come from CalibrationPolicy at ceilings 0.8, 0.9, …, 1.5. As a scripted proxy for
that teacher, each agent (founder or child) draws its ceiling uniformly from those 8 values, independent of
its parent. No mutation; same held-out seeds. Measured with `--stage followups --followups teacherproxy`
(`followup_teacher_proxy_*.csv`; 53.3 s on 3 workers).

| | Extinct runs | Frac. steps at cap | Mean live | Births / 1000 steps | Median max gen. | Mean completed lifespan | Starvation share of deaths |
|---|---|---|---|---|---|---|---|
| BC-teacher proxy (ceiling mixture) | 0/20 | 0.887 | 19.67 | 89.9 | 17 | 223.8 | 0.20 |
| CalibrationPolicy, ceiling 1.5 (reference) | 0/20 | 0.024 | 11.73 | 116.7 | 24 | 98.4 | 0.925 |
| CalibrationPolicy, ceiling 1.2 (reference) | 0/20 | 0.913 | 19.71 | 80.0 | 17 | 250.1 | 0.057 |

The proxy population sits at the cap for 89% of steps, like the ceiling-1.2 policy, so it would miss T4
and T5. The LLM lineage run's values for comparison are pending (GPU). Nothing was retuned.

### Targets with CalibrationPolicy at forage ceiling 1.2 (report only; no retuning)

Same targets, same held-out seeds. RandomPolicy and HomeostaticPolicy runs are shared.

| | ceiling 1.5 (default) | ceiling 1.2 |
|---|---|---|
| T1 extinction < 0.10 | 0.00 ✓ | 0.00 ✓ |
| T2 median max generation ≥ 10 | 24 ✓ | 17 ✓ |
| T3/T4 mean population fraction in [0.30, 0.80] | 0.587 ✓ | **0.985 ✗ (T4, upper bound)** |
| T5 fraction of steps at cap < 0.25 | 0.024 ✓ | **0.913 ✗** |
| T6 median depth-3 lineages at 50% ≥ 2 | 7 ✓ | 16 ✓ |
| T7 RandomPolicy extinction ≥ 0.80 | 0.95 ✓ | 0.95 ✓ |
| targets met | 7 / 7 | 5 / 7 |
| median Ne | 10.8 | 32.8 |

At ceiling 1.2 the population sits at the cap (98.5% of slots, 91% of steps). The cap is then binding,
and T4 (upper population bound) and T5 fail. Turnover and diversity are higher: Ne 32.8 against 10.8, and 16 depth-3 lineages
against 7. The targets were calibrated with the ceiling-1.5 policy, which over-eats (see "Commons tests").

## Round-2 limitations

- One horizon (2,000 steps) and one scripted competent policy. The targets were met by CalibrationPolicy, and
  the graded checks show that policy is beaten by its own noisy and impaired variants in this ecology.
- Under every noisy or dropout variant the population sits at 19.7 of 20 slots and 0.89-0.91 of steps at the
  cap, so an LLM population that disperses better than CalibrationPolicy may run at the cap and fail T5.
- No ecology parameter was changed in response to the graded results (per instruction).
- T6 threshold carried over by analogy (needs approval). Ne uses the stationary-population formula.

## Round-2 compute (4 CPU workers)

| Stage | Wall clock (s) | Lineage runs |
|---|---|---|
| search | 1,599.4 | 4,200 (3,000 coarse + 1,200 refine) |
| held-out | 215.2 | 240 |
| sensitivity | 759.2 | 540 |
| outputs (time series, diagnostics) | 218.4 | — |
| graded (5 axes, final run) | 1,393.9 | 320 |
| commons (8-ceiling sweep, 5 impairment axes, 5 invasion conditions) | 2,433.2 | 520 |
| followups (surrogates, ceiling 1.2, heredity controls) | 364.8 | 160 |
| followups: BC-teacher proxy (3 workers) | 53.3 | 20 |

The graded stage was also run twice before the final run (uniform noise only: 321.0 s and 315.2 s); those
outputs are superseded. Wall-clock times overlap with an unrelated CPU job (the LLM CPU checks) on the same
machine.

## Round-2 reproduce

```
python analysis/calibrate_v2_ecology.py --stage search --space round2 --search-seeds 0-9 --horizon 2000 --n-coarse 150 --top-k 5 --n-refine-per 12 --search-rng 2 --workers 4 --output-dir analysis/calibration_v2/round2
python analysis/calibrate_v2_ecology.py --stage heldout --space round2 --heldout-seeds 1000-1019 --horizon 2000 --output-dir analysis/calibration_v2/round2 --candidate-files refine_configs.csv --reference-configs analysis/calibration_v2/refine_configs.csv:c089_r03
python analysis/calibrate_v2_ecology.py --stage commons --heldout-seeds 1000-1019 --horizon 2000 --workers 4 --output-dir analysis/calibration_v2/round2
python analysis/calibrate_v2_ecology.py --stage followups --heldout-seeds 1000-1019 --horizon 2000 --workers 4 --output-dir analysis/calibration_v2/round2
for st in sensitivity outputs graded; do python analysis/calibrate_v2_ecology.py --stage $st --space round2 --search-seeds 0-9 --heldout-seeds 1000-1019 --horizon 2000 --output-dir analysis/calibration_v2/round2 --config-out configs/v2_1r2_calibrated_ageing.yaml; done
```

Round-1 targets (founder-lineage T6) can be reproduced with `--targets-json '{"diversity_metric": "founder"}'`.

# Round 3: retune with the BC-teacher proxy as the competent policy

**Why.** Under competent policies, c044_r08 binds at the population cap. The LLM runs (Phase 2, σ 0.02),
the BC-teacher proxy and CalibrationPolicy at ceiling 1.2 all spent about 89% of steps at the cap, so T4
and T5 failed. The proxy predicted the LLM ecology on c044_r08: 0.887 of steps at the cap and 89.9 births
per 1,000 steps, against 0.887 and 89.9 for the LLM runs. Round 3 therefore measures T1–T6 on the proxy
instead of on CalibrationPolicy at ceiling 1.5.

**Method.** Unchanged from round 2 except the competent policy (`--competent-policy teacherproxy`):
- the proxy is CalibrationPolicy with each agent's forage ceiling drawn uniformly from 0.8–1.5;
- same seven targets, round-2 search space, search seeds 0–9;
- 150 coarse configs (search RNG 3), then the top 5 × 12 refinements;
- held-out seeds 1000–1019, 2,000 steps;
- c044_r08 evaluated as a reference (never eligible).

The starvation share of deaths is now reported with the targets; it is not a target. Outputs are in
`analysis/calibration_v2/round3_teacher/`; the chosen config is written to
`configs/v2_1r3_calibrated_teacher.yaml`.

**Search.** 15 of 150 coarse configs met all 7 targets on search seeds; after refinement, 35 of 65.

**Held-out (seeds 1000–1019; "competent" = BC-teacher proxy).**

| | c134_r00 (chosen) | c134_r05 | c042_r08 | c044_r08 (reference) |
|---|---|---|---|---|
| targets met | **7/7** | 7/7 | 6/7 | 5/7 |
| T1 extinction (competent) | 0.00 | 0.05 | 0.10 | 0.00 |
| T2 median max generation | 24.5 | 21.5 | 28.0 | 17.0 |
| T3/T4 mean population fraction | 0.613 | 0.592 | 0.531 | 0.984 |
| T5 fraction of steps at cap | 0.017 | 0.015 | 0.009 | 0.887 |
| T6 median depth-3 lineages at 50% | 9.0 | 6.0 | 6.5 | 14.0 |
| T7 RandomPolicy extinction | 1.00 | 1.00 | 1.00 | 0.95 |
| HomeostaticPolicy extinction | 1.00 | 1.00 | 1.00 | 1.00 |
| births / 1000 steps (competent) | 161.1 | 133.8 | 195.9 | 89.9 |
| starvation share of deaths (competent) | **0.89** | 0.94 | 0.87 | 0.20 |
| aged-death fraction (competent) | 0.11 | 0.06 | 0.13 | 0.80 |
| median Ne | 10.5 | 6.4 | 8.6 | 29.0 |
| live agent-steps per run, mean (max) | 24,529.7 (27,773) | 18,933.0 (21,832) | 25,506.6 (32,975) | 39,330.6 (39,574) |

The chosen config is first under the fixed ranking, with min margin 0.93.

More on c134_r00 under the proxy:
- mean live 12.27 and mean completed lifespan 75.2;
- 326 agents ever per run on average; median lifespan of the dead 50.9;
- no founder alive at the end.

RandomPolicy dies out in every run (median survival 95.5 steps); HomeostaticPolicy dies out by step 229
(age limit 228).

**What changed (c044_r08 → c134_r00).**
- Metabolic cost 0.012 → 0.0273.
- Food: density 0.4279 → 0.5 (the top of the search range), gain 0.5163 → 0.5454, regen_base 7 → 12;
  3 patches with boost 1.77 and background 0.53, against 2 patches with 2.75 and 0.82.
- Births: threshold 0.9898 → 1.0391, cost 0.1566 → 0.1871, endowment 0.3911 → 0.5668, cooldown 42 → 37,
  child cooldown 35 → 28.
- Population and episodes: max_age 261 → 228, founders 7 → 4, episode length 200 → 400; cap unchanged
  at 20.

**Reading (measured).**
- Under the proxy, c134_r00 keeps the population off the cap (1.7% of steps) and at 61% of capacity on
  average.
- Deaths are mostly starvation (89%) rather than age (80% age on c044_r08). Survival now depends on
  foraging, which is what selection would need.
- Turnover is faster (161 births per 1,000 steps, 24.5 generations), but Ne is lower (10.5 against 29.0).
  Whether selection becomes detectable here has **not** been tested; that is the next CPU step (invasion
  and heritable-ceiling tests on c134_r00).

**Sensitivity (±20% one at a time, search seeds 0–9, proxy).**
- 25 of 26 variants keep all 7 targets.
- The only break is `birth_cost` +20%: 6/7, with extinction 0.10, at the T1 threshold.
- Starvation share stays between 0.84 and 0.93 across all variants.
- Fraction of steps at the cap peaks at 0.219 (`max_population` −20%) and 0.121 (`metabolic_cost` −20%),
  both under T5's 0.25.

**Limitations.**
- The proxy matched the LLM on c044_r08 only. Whether the BC-trained LLM still matches it on c134_r00 needs a
  short GPU run.
- `food_density` sits at the search-space bound.
- At about 24,500 live agent-steps per run, LLM runs on c134_r00 would cost roughly 640 s of runner time each
  at the Phase 2 rate of 0.026 s per agent-step (c044_r08 prompts). This is arithmetic, not a measurement.
- c044_r08 remains the working baseline until the researcher chooses to switch.

**Compute (4 CPU workers).** Search 1,549.2 s, held-out 113.2 s, sensitivity 323.2 s, outputs 194.8 s.

```
O=analysis/calibration_v2/round3_teacher; C="--space round2 --competent-policy teacherproxy --search-seeds 0-9 --heldout-seeds 1000-1019 --horizon 2000 --workers 4 --output-dir $O"
python analysis/calibrate_v2_ecology.py --stage search $C --n-coarse 150 --top-k 5 --n-refine-per 12 --search-rng 3
python analysis/calibrate_v2_ecology.py --stage heldout $C --candidate-files refine_configs.csv --reference-configs analysis/calibration_v2/round2/refine_configs.csv:c044_r08
python analysis/calibrate_v2_ecology.py --stage sensitivity $C
python analysis/calibrate_v2_ecology.py --stage outputs $C --config-out configs/v2_1r3_calibrated_teacher.yaml
```

## Round 3 selection test: heritable forage ceiling on c134_r00 (held-out seeds 1000-1019, 2,000 steps)

Same tests and settings as the round-2 commons and heredity tests on c044_r08:
- CalibrationPolicy with a heritable ceiling, restrained 0.8 against greedy 1.5;
- mutation probability 0.05, step 0.05;
- invasion converts 10% of live agents (at least 1) at step 200;
- 20 seeds per condition.

Files are `commons_*`, `invasion_*` and `heredity_*` in `analysis/calibration_v2/round3_teacher/`
(637.6 s + 46.9 s on 4 workers). No ecology parameter was changed.

### Forage-ceiling sweep (monomorphic)

| Ceiling | Extinct runs | Mean live | Frac. steps at cap | Completed lifespan | Starvation share | Wasted food / run (share of gain) | Offspring / completed life |
|---|---|---|---|---|---|---|---|
| 0.8 | 0/20 | 15.46 | 0.105 | 84.1 | 0.864 | 0.0 (0.000) | 0.996 |
| 1.0 | 0/20 | 14.99 | 0.080 | 78.2 | 0.874 | 1.9 (0.002) | 0.990 |
| 1.2 | 0/20 | 13.72 | 0.027 | 74.7 | 0.881 | 63.9 (0.068) | 0.988 |
| 1.4 | 0/20 | 11.20 | 0.002 | 73.1 | 0.883 | 201.5 (0.220) | 0.985 |
| 1.5 | 4/20 | 4.06 | 0.000 | 67.8 | 0.941 | 352.2 (0.583) | 0.951 |

The full table (0.8–1.5 in steps of 0.1) is in `commons_sweep_summary.csv`. Population falls steadily as the
ceiling rises. Unlike c044_r08, it never sits at the cap at low ceilings, and the greediest population goes
extinct in 4 of 20 runs.

### Invasion test

| | half/half | greedy invades restrained | restrained invades greedy | all restrained | all greedy |
|---|---|---|---|---|---|
| greedy fraction at start → end (mean) | 0.50 → 0.15 | 0.109 → 0.000 | 0.693 → 0.611 | 0 → 0 | 1 → 1 |
| runs: greedy fixed / restrained fixed / coexist / extinct | 3 / **17** / 0 / 0 | 0 / **20** / 0 / 0 | 11 / 7 / 0 / 2 | 0 / 20 / 0 / 0 | 16 / 0 / 0 / 4 |
| offspring per completed life, greedy / restrained | 0.953 / 1.001 | 0.810 / 0.967 | 0.973 / 0.995 | — / 0.995 | 0.973 / — |
| pooled ratio greedy ÷ restrained | 0.952 | 0.837 | 0.977 | — | — |
| runs where greedy has more offspring per completed life | 3 / 20 | 0 / 13 | 2 / 9 | — | — |
| completed lifespan, greedy / restrained | 70.0 / 83.1 | 68.6 / 83.0 | 70.2 / 82.9 | — / 82.1 | 69.5 / — |
| starvation share, greedy / restrained | 0.91 / 0.88 | 0.90 / 0.87 | 0.92 / 0.88 | — / 0.87 | 0.93 / — |
| population: mean live | 12.85 | 15.12 | 7.70 | 15.40 | 5.02 |
| population: completed lifespan | 80.6 | 83.3 | 72.3 | 82.3 | 68.4 |
| population: wasted food / run | 99.7 | 11.1 | 245.5 | 0.0 | 329.0 |

Mean greedy fraction over time:
- half/half: 0.50, 0.39, 0.20, 0.17, 0.15 at steps 0, 200, 500, 1,000, 1,950.
- greedy invading restrained: 0.109 at step 200, 0.072 at 500, 0.012 at 1,000, and 0 from step 1,500.
- In the restrained-invades-greedy condition, a greedy population is small (mean live about 5). The 10%
  conversion therefore produced a restrained start fraction of 0.31, not 0.10.

**Against neutral drift.** Under neutrality a type fixes with probability equal to its starting frequency.
These are binomial tail probabilities of the observed counts.
- half/half: restrained fixed in 17 of 20 runs. Neutral 0.5 gives p = 0.0013 one-sided (0.0026 two-sided).
- Greedy invader: lost in 20 of 20 runs, from a start fraction of 0.109. Neutral probability 0.100.
- Restrained invader: fixed in 7 of 18 non-extinct runs, from 0.307. Neutral p(≥ 7) = 0.30, so no evidence.

**Heredity controls on c134_r00.**
- Inherited: pooled parent–offspring r = 0.9994, slope 0.998, 6,250 births.
- Redrawn at random: r = −0.022, slope −0.023, 4,972 births.

**Comparison with c044_r08 (round 2), same tests.**
- half/half: 4 greedy / 2 restrained / 14 coexisting there, against 3 / 17 / 0 here.
- The greedy invader persisted in 7/20 runs there and in 0/20 here.
- Offspring per completed life was within 5% between types there (pooled ratios 0.95–1.00). Here it is
  lower for greedy agents in every condition (0.84–0.98), and their lives are shorter (68.6–70.2 against
  82.9–83.1).

**Reading (measured).**
- On c134_r00 the restrained type is favoured at both levels:
  - individually: more offspring per completed life and longer lives;
  - at the group level: larger populations and less waste.
- In half/half populations it fixed in 17 of 20 runs, an outcome unlikely under drift (p = 0.0026,
  two-sided).
- Greed is no longer roughly neutral to the individual, as it was on c044_r08. The individual and group
  interests now point the same way.
- Births per step of lifetime (a derived ratio, not a measured fitness) are still higher for greedy agents
  in half/half runs: 0.0136 against 0.0120. Their shorter lives outweigh it.
- The 3/20 greedy fixations in half/half show that drift still matters at this population size (mean live
  about 13).

**Limits.**
- Scripted two-type trait; one mutation setting; one invasion step and fraction.
- The restrained-invades-greedy condition starts at 0.31, not 0.10, because greedy populations are small.
  It gives no evidence either way.
- The heritable-ceiling agents run CalibrationPolicy, not the BC-teacher proxy or the LLM.
