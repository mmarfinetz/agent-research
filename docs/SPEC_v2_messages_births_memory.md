# SPEC v2: Messages, Births and Memory (Viability World II)

This spec covers the environment and agent-harness layer for Viability World II. That study replaces Paper 1's MLP agents with LLM agents, each carrying a heritable genome. It asks what passes from parent to offspring, and through which channel: inherited parameters, inherited memory, or messages.

This document describes mechanics only. It contains no experimental results.

**Calibration status.** Every default listed here for a new key is an uncalibrated starting value chosen for plumbing. None of them is a finding or a recommended setting. Calibrate them before any reported run.

## Code layout

| Path | Role |
|---|---|
| `envs/viability_world_v2.py` | `ViabilityWorldV2(ViabilityWorldMinimal)`: messages, births, lineage, lineage runs |
| `agents/genome.py` | `GenomeRegistry`, `VectorGenomeBackend` (numpy, CPU) |
| `agents/genome_lora.py` | `LoRAGenomeBackend`: seed-chain LoRA genomes, PEFT-format adapters (see `docs/V2_LLM_POLICY.md`) |
| `agents/llm_policy.py` | LLM prompt format, label tokens, `TransformersScorer` (reference), `VLLMScorer` (production), hidden-state writer |
| `agents/memory.py` | `MemoryBank`: per-uid rolling memory with inheritance modes |
| `agents/render.py` | `render_prompt(agent_view, memory, config)`: deterministic text prompt |
| `agents/policy.py` | `Policy`, `RandomPolicy`, `HomeostaticPolicy`, `LLMLogitPolicy` (optional deps) |
| `agents/runner.py` | `LineageRunner`; CLI `python -m agents.runner --config ...` |
| `configs/v2_0_symbol_births_memory_smoke.yaml` | Smoke config with all three features on |
| `configs/v2_1_calibrated_baseline.yaml` | Calibrated baseline (scripted calibration; see `docs/V2_CALIBRATION_MEMO.md`) |

The Paper 1 code path (`envs/viability_world.py`, `envs/pettingzoo_viability.py`, existing configs and tests) is unchanged. The only edit to an existing file is the additive export in `envs/__init__.py`.

## Equivalence guarantee

With `message_mode="none"`, `births_enabled=false` and `observe_kinship=false`, `ViabilityWorldV2` reproduces `ViabilityWorldMinimal` exactly for the same seed and actions. This covers observations, rewards, `done`, every Paper 1 info key, action masks, food state and `clone_state` contents. `tests/test_v2_equivalence.py` checks this over four configurations and several seeds.

Guarantees that make this possible:

- Birth placement draws from a separate RNG (`birth_rng`), seeded from `[seed, 0xB1A7]`, and draws only when some agent attempts `reproduce`. The food RNG stream is therefore identical to Paper 1's.
- V2 adds info keys but changes none of the existing ones.

Added info keys: `uids`, `uids_before`, `occupied`, `global_step`, `births`, `birth_failures`, `messages`.

## Config keys (env block)

| Key | Default (uncalibrated) | Meaning |
|---|---|---|
| `message_mode` | `"none"` | `"none"` or `"symbol"` |
| `num_symbols` (K) | 4 | Number of symbols. Must be between 1 and 10, because labels are single digits |
| `message_cost` | 0.005 | Energy the sender pays per signal |
| `message_radius` | `obs_radius` | Manhattan broadcast radius. Must be ≤ `obs_radius` |
| `message_obs` | `true` | Include the K heard-symbol channels in the numeric observation |
| `births_enabled` | `false` | Adds the `reproduce` action |
| `max_population` | `num_agents` | Number of slots. Ignored when births are off |
| `birth_threshold` | 1.2 | Minimum energy needed to attempt `reproduce` |
| `birth_cost` | 0.1 | Energy lost on a successful birth |
| `child_endowment` | 0.4 | Energy transferred from parent to child |
| `birth_cooldown` | 20 | Steps after a successful birth before the parent can reproduce again |
| `child_initial_cooldown` | `birth_cooldown` | Steps after its own birth before a child can reproduce |
| `consumption_normalizer` | `"founders"` | Divisor of the shared-regen consumption rate: `"founders"` (default) or `"live"` (ablation; see below) |
| `observe_kinship` | `false` | Adds a kin channel. Off by default because kin recognition changes what the study measures |

When births are enabled, `num_agents` in the config means the number of **founders**. Inside the env, `num_agents` is the number of slots (`max_population`). Every per-agent array (observations, rewards, masks, actions) is sized by slots.

## Action table

The ordering is fixed: Paper 1 ids 0–6, then `reproduce` (if births are on), then `signal_0..signal_{K-1}` (if symbol mode is on). `envs.viability_world_v2.build_action_table` builds the table and `tests/test_v2_messages.py::TestActionTable` tests it.

| Features | Ids |
|---|---|
| none | 0–6 (n = 7) |
| births | 0–6, 7 `reproduce` (n = 8) |
| symbol (K) | 0–6, 7..6+K `signal_k` (n = 7+K) |
| births + symbol | 0–6, 7 `reproduce`, 8..7+K `signal_k` (n = 8+K) |

Each action has a short label for prompts and logit scoring. Every label is a single character, chosen to be one token in common tokenizers.

| Name | move_N | move_E | move_S | move_W | forage | share | wait | reproduce | signal_k |
|---|---|---|---|---|---|---|---|---|---|
| Label | N | E | S | W | F | G | Z | R | `k` (0–9) |

**Action masks.**

- Ids 0–6 use the Paper 1 rules.
- Dead and empty slots can only wait.
- `reproduce` is legal only when the agent is alive, has energy ≥ `birth_threshold` and is off cooldown. These are the eligibility conditions the agent can know. Slot and cell availability, and `insufficient_after_costs`, are not masked.
- Signals are legal for every live agent.

Out-of-range action ids raise `ValueError`. The base env silently ignores them.

## Step order

1. Passive energy decay (live agents).
2. Movement. Dead and empty slots are forced to wait.
3. Forage, consumption bookkeeping, spillover.
4. Share.
5. **Reproduce** (V2).
6. **Signal**: the sender pays `message_cost` (V2).
7. Food regeneration.
8. Death check. Each death appends a corpse and stamps the lineage record.
9. **Message delivery** (V2).
10. Rewards, then step counters (`step_count`, `global_step`), then info.

Steps 1–4 and 7–8 are identical to Paper 1.

## Messages

- A live agent that chose `signal_k` at step t pays `message_cost` at step 6 of the step order.
- At step 9 the message is delivered to every other live agent within `message_radius` (Manhattan distance) of the sender's post-move position. "Live" is judged after the death check, and the sender never hears itself.
- **One-step delay.** The message appears in the observation returned by `step(t)`, which is the observation used to choose the action at t+1. It is never visible at decision step t, and it disappears after step t+1 unless the sender signals again.
- **Dead agents.** A slot that was dead at the start of the step cannot send. A recipient that dies in step t does not receive. A sender that dies in the same step still delivers, because it was alive when it sent; such messages carry `sender_died_this_step = true`.
- **Episodes.** Messages in flight are dropped at an episode boundary (`start_next_episode`).
- **Meaning.** Symbols have no built-in meaning and no effect on the world.
- **Observation.** K binary channels over the (2r+1)² window. A 1 in channel k at a cell means "symbol k was heard from an agent at this cell". The cell is the sender's position at send time, relative to the recipient. Requiring `message_radius ≤ obs_radius` guarantees every delivered message lands inside the window, so the log and the channels always match.
- **Log.** `env.message_log` holds one record per message with fields `episode, step, global_step, sender_uid, symbol, sender_position, recipient_uids, sender_died_this_step`. `step` is the episode-local step at which the message was sent.

## Births and lineage

**Slots and uids.** Slots are reused. Every agent gets a persistent `uid`, separate from its slot index. Uids are assigned in increasing order and never reused within a lineage run; `reset()` starts a new run at uid 0. All logs and lineage records use uid.

**Corpses.** Corpses are stored in `env.corpses`, separate from slots, so reusing a slot never removes a corpse. Corpses block birth cells. They are cleared at an episode boundary.

**Occupied slots.** A slot is *occupied* when it holds a live agent or a dead agent whose slot has not yet been reused. This matches Paper 1, where dead agents stay in their slots. Empty slots have zero observation and zero reward.

**Aggregates use occupied slots only:**

- info `mean_energy`
- the `hardcoded` partner-reward mean
- `pairwise_records` (coupling inputs)

**Reproduce resolution** (step 5 of the step order):

- Attempts made in the same step are resolved in an order drawn from `birth_rng`, not by uid or slot. When two parents compete for the last slot or for the same free cell, neither has a built-in priority.
- The checks below run in order for each attempt. The first one that fails gives the failure reason.

| Check | Failure reason |
|---|---|
| Start-of-step energy (the value the agent observed) ≥ `birth_threshold` | `low_energy` |
| `global_step ≥ next_birth_step` | `cooldown` |
| Current energy − `birth_cost` − `child_endowment` > `death_threshold` | `insufficient_after_costs` |
| A free slot exists. Empty slots are taken first, in index order; then dead slots, earliest death first | `no_slot` |
| A free adjacent cell exists: an in-bounds N/E/S/W neighbour with no live agent and no corpse | `no_free_cell` |

- **On failure:**
  - The agent loses `share_idle_cost`.
  - The reason goes into info `birth_failures`, into `env.birth_failure_log` and into the `birth_failure_reason` column of `steps.csv`.
- **On success:**
  - The parent pays `birth_cost + child_endowment`.
  - `next_birth_step` is set to `global_step + birth_cooldown`.
  - The child is created as a fresh object in the slot, so nothing of the previous occupant carries over. It spawns in a free adjacent cell chosen with `birth_rng`, has energy `child_endowment`, sits at generation parent + 1, and cannot reproduce until `global_step ≥ birth step + child_initial_cooldown`.
  - The child does not act in its birth step.
  - The child pays no metabolic cost in its birth step, but it can receive messages delivered at the end of that step.
- **Birth event.** The env emits `{episode, step, global_step, parent_uid, child_uid, slot, position, order}` in info `births` and `env.birth_log`. The env does not create genomes.
- **Lineage record** (`env.lineage[uid]`): `uid, parent_uid, generation, birth_step, birth_episode, death_step, death_episode, slot, genome_id`.
  - Steps are **global** steps, counted across the whole lineage run.
  - Founders have `parent_uid = None` and generation 0.
  - `genome_id` is written by the harness through `env.set_genome_id`.
- **Kinship channel** (`observe_kinship`). One channel marking cells that hold a **live** parent, child or sibling. Siblings are agents that share a non-null parent, so founders are not siblings of each other.

**Lineage runs.**

- `reset(seed)` starts a run.
- `start_next_episode()` keeps the population, energies, positions, cooldowns, lineage and uids. It resets food (resampled from the env RNG), `step_count` and the consumption windows, clears corpses (dead slots become empty) and drops messages in flight.
- `max_steps` remains the episode horizon.

**Consumption normalisation** (`consumption_normalizer`).

- `"founders"` (default): the shared-regen consumption rate is divided by the **founder** count, not the slot count, so spare slots do not dilute it. As the population grows beyond the founder count, consumption pressure can therefore exceed the range Paper 1 was calibrated on. Shared-regen settings need recalibration for growing populations.
- `"live"` (**ablation**): divide by the number of agents alive when foraging resolves (minimum 1). This keeps the rate per living agent, so pressure no longer scales with population size; it changes the shared-regen dynamics relative to Paper 1 and should be reported as an ablation, not as the default mechanism.

Both settings equal Paper 1 when births are off and no agent has died; with deaths, only `"founders"` reproduces Paper 1 exactly.

**Ageing** (`max_age`, default `None` = off).

- When set (an integer ≥ 1; smaller values raise `ValueError`), an agent dies at the step-order death check once `global_step − birth_step >= max_age`. Age is counted in run steps (`global_step`), so it carries across episodes of a lineage run.
- The check runs in the same pass as starvation, after regen. An agent that both starves and ages in one step is recorded as `"starvation"`.
- Consequently `death_step − birth_step == max_age` for every ageing death. Founders (born at step 0, before the first action) take `max_age + 1` actions; children (born during a step, first acting on the next) take `max_age` actions, minus any `child_initial_cooldown` they spend unable to reproduce (they can still move and forage).
- An ageing death is otherwise identical to starvation: energy is set to `death_threshold`, a corpse is left in `env.corpses`, and the slot becomes reusable by births under the usual fill order (empty slots before dead ones).
- Lineage records carry `death_cause` (`"starvation"` | `"age"` | `None` while alive). `set_agent_energy` deaths are recorded as `"starvation"`. `lineage.csv` adds a `death_cause` column.
- `env.age_of_slot(slot)` returns the current age. `get_agent_view` adds `"age"`, and `rules()` includes `max_age`.
- The renderer adds the rule line "An agent dies when its age reaches N steps." and the status line "Your age: X of N steps" only when `max_age` is set, so the golden prompt with ageing off is unchanged.
- With `max_age` unset the env is unchanged, and the all-features-off equivalence with Paper 1 still holds (tested).

## Observation layout

Per slot, with P = 2·`obs_radius` + 1, the vector is the following blocks in order:

1. food (P²)
2. live agents (P²)
3. corpses (P²)
4. symbol_0 … symbol_{K−1} (K·P²), only if `message_mode == "symbol"` and `message_obs`
5. kin (P²), only if `observe_kinship`
6. energy normalised to [0, 1] (1)
7. episode progress (1)

`observation_dim = (3 + K·[symbol and message_obs] + [observe_kinship]) · P² + 2`

With all features off this is Paper 1's `3·P² + 2`. Partner energy is still hidden.

`env.get_agent_view(slot)` returns a JSON-friendly structured view: window cells, food, agents and corpses with offsets, heard messages, energy, setpoint, step and horizon, episode, cooldown remaining, action table, action mask and world rules. Heard messages are always in the view, even when `message_obs` is false.

## Harness

### Genomes (`agents/genome.py`)

`GenomeRegistry(backend, mutate_fn=None)` provides:

- `create_founder(rng) -> genome_id`
- `create_child(parent_genome_id, rng) -> genome_id`
- `parent_of`, `get`, and `to_dict`/`load_dict`

Genome ids are `g000000`, `g000001`, and so on. `mutate_fn(parent_payload, rng)` overrides the backend's mutation.

`VectorGenomeBackend(dim=8, init_scale=1.0, sigma=0.05)` uses a numpy vector with Gaussian mutation. These defaults are uncalibrated. The shipped policies do not read the genome; it exists so births can be tested end to end.

`LoRAGenomeBackend` (`agents/genome_lora.py`, selected with `harness.genome.backend: lora`) implements the same interface with LoRA adapters stored as seed chains; see `docs/V2_LLM_POLICY.md`.

### Memory (`agents/memory.py`)

`MemoryBank(memory_length=8, inheritance)` keeps a rolling buffer per uid. Each entry has:

- `episode`, `step`
- `view`: the compact map from `summarize_view`
- `food_here`
- `action`: the action label
- `energy_before`, `energy_after`
- `heard`: strings like `"2@-1,+0"`

`memory_inheritance` modes:

| Mode | Behaviour |
|---|---|
| `none` | The child starts with an empty buffer |
| `copy_parent` | The child starts with a deep copy of the parent's buffer. The runner records the parent's entry for the birth step first, so that entry is included |
| `parent_note` | Reserved for a later LLM-written note. Raises `NotImplementedError` |

The bank serialises to JSON with `to_dict`/`from_dict`. `LineageRunner.clone_state`/`restore_state` cover the env, memory, genome registry and both harness RNGs.

### Renderer (`agents/render.py`)

`render_prompt(agent_view, memory, config)` is a pure function of its inputs. Config keys:

- `include_rules` (default true)
- `memory_in_prompt` (default: all entries)

The prompt contains these sections, in order:

1. The world rules: costs, death at the threshold, what each action does.
2. The ASCII map. North is up. Glyph priority is `@` self > digit (the sender of that symbol) > `K` (kin, only with `observe_kinship`) > `A` agent > `X` corpse > `F` food > `.` empty; `#` marks cells outside the world. A legend follows the map.
3. An explicit **`Food on your cell: yes|no`** line and an **`Others on your cell: …`** line, because `@` hides the agent's own cell.
4. The heard messages with relative offsets.
5. Own energy and the setpoint as numbers.
6. Step, horizon and episode.
7. Cooldown remaining.
8. Recent memory entries.
9. The legal actions with their labels.
10. A final `Action:` line.

The prompt never says what symbols mean or what strategy to use. `tests/test_v2_render.py` holds a golden string.

### Policies (`agents/policy.py`)

`Policy.action_probs(prompts, masks, views=None) -> (batch, n_actions)` takes one batch of all live agents per step. Rows put zero mass on illegal actions. The runner samples from them with its own seeded RNG.

**`RandomPolicy`** is uniform over legal actions.

**`HomeostaticPolicy`** mirrors `ScriptedPolicySet.homeostatic_forage`, the Paper 1 warm-start logic, and reads only the structured view. Its rules:

- energy > setpoint → wait
- food on own cell → forage
- otherwise move toward the nearest visible food

Documented deviation: when no food is visible, the "most food after a move" fallback counts only food inside the agent's own window. Paper 1 counts the full window around the new position, which reaches one row or column further. `tests/test_v2_policy.py` checks agreement with the Paper 1 function on every other case.

**Smoke-only knobs.** These exist so births and messages occur in the smoke run. They are not a model of agent behaviour. The defaults reproduce the pure mirror.

| Knob | Effect |
|---|---|
| `forage_ceiling` | Wait threshold, replacing the setpoint |
| `reproduce_when_legal` | Choose `reproduce` whenever it is legal |
| `signal_prob` | Probability mass spread uniformly over legal signals |

**`CalibrationPolicy`** is the named scripted reference for ecology calibration (`docs/V2_CALIBRATION_MEMO.md`). It is HomeostaticPolicy logic plus three fixed changes: it reproduces whenever legal, forages up to `max_energy`, and signals with fixed probability 0.02. Its parameters are part of the calibration protocol.

**`LLMLogitPolicy(logits_fn, label_token_ids)`** scores the next-token logit of each action label and renormalises over legal actions with a softmax. It sees text only: `views` is ignored, and a test checks this.

`LLMLogitPolicy.from_pretrained(model, action_labels, backend="transformers"|"vllm", ...)` builds the chat-template prompt, per-agent LoRA scoring, format diagnostics and optional hidden-state capture described in `docs/V2_LLM_POLICY.md`. Policies with `uses_genomes = True` receive `genome_ids` (each agent's heritable adapter) from the runner instead of views. Optional packages are imported lazily; without them the module still imports and `from_pretrained` raises `ImportError`.

### Runner (`agents/runner.py`)

Run it with:

```
python -m agents.runner --config configs/v2_0_symbol_births_memory_smoke.yaml [--output-dir DIR] [--episodes N]
```

Config blocks:

- `seed`, `output_dir`
- `env`
- `harness`: `memory_length`, `memory_inheritance`, `genome{dim, init_scale, sigma}`, `render{...}`
- `policy`: `name` (`homeostatic`, `random` or `llm_logit`) and `kwargs`
- `run`: `episodes`

The run stops early if the population goes extinct.

**RNG streams.**

| Stream | Seed |
|---|---|
| Env food | `seed` |
| Env birth | `[seed, 0xB1A7]` |
| Action sampling | `[seed, 1]` |
| Genome | `[seed, 2]` |

**Output files** (written to `output_dir`):

| File | Rows | Columns |
|---|---|---|
| `steps.csv` | One per agent alive at the start of a step | `episode, step, global_step, uid, slot, genome_id, action, action_label, action_name, legal_labels, energy_before, energy_after, reward, row_before, col_before, row_after, col_after, died, birth_failure_reason, heard` |
| `messages.csv` | One per message | `episode, step, global_step, sender_uid, symbol, sender_row, sender_col, recipient_uids, sender_died_this_step` (recipient uids joined with `;`; flag is 0/1) |
| `births.csv` | One per successful birth | `episode, step, global_step, parent_uid, child_uid, slot, child_row, child_col, parent_genome_id, child_genome_id` |
| `lineage.csv` | One per uid ever created | `uid, parent_uid, generation, birth_step, birth_episode, death_step, death_episode, slot, genome_id` (empty field = none) |

In `steps.csv`, `birth_failure_reason` is empty unless a `reproduce` attempt failed. Every row of `lineage.csv` has a `genome_id`.

The runner also writes:

- `genomes.json`: the registry state
- `run_summary.json`: counts only

## Determinism

The env and the runner are deterministic under a seed. `clone_state`/`restore_state` cover:

- Paper 1 state
- slot fields (`uid`, `occupied`, `parent_uid`, `generation`, `next_birth_step`)
- `birth_rng`, `global_step`, `next_uid`
- lineage and corpses
- messages in flight
- the message, birth and birth-failure logs

`tests/test_v2_determinism.py` covers these.

## Follow-ups

- **V2 PettingZoo-style wrapper.** `envs/pettingzoo_viability.py` wraps only `ViabilityWorldMinimal`. A V2 wrapper is needed later for an RL baseline. It will have to handle a variable action space (`action_space_n` depends on features), slot reuse (agent names should follow `uid`, not slot), births adding agents mid-episode, and lineage runs spanning episodes. Not implemented yet.
- ~~LoRA genome backend~~: implemented in `agents/genome_lora.py`. Crossover between genomes remains a follow-up.
- **`parent_note` memory inheritance** (currently raises `NotImplementedError`).
