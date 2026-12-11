# V2 Ecology Calibration Memo

Date: 2026-12-11

## Purpose

Find `ViabilityWorldV2` settings under which a population sustains many generations of turnover with real selection pressure, before LLM agents (with inherited LoRA adapters) are run in it. Every number below comes from a run executed for this memo. Recommendations are kept in a separate section.

**Bottom line.**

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
