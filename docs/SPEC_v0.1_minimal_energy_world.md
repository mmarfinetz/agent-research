# SPEC v0.1 Minimal Energy World

## Sprint Objective

Build the smallest defensible experiment for:

> Selfish homeostatic agents can develop ecologically mediated functional coupling when their viability is linked through shared resource regeneration.

This sprint only tests:

1. Independent floor
2. Shared regeneration
3. Hardcoded-coupling ceiling

## Out of Scope

Out of scope for this sprint: hydration, temperature, kin, reputation, phase diagram, N=16 main experiments, and claims about empathy.

## Core Environment

- Agents: `N = 4`
- Grid: default `12 x 12`
- Episode length: `T = 500`
- Internal state: one scalar `energy`
- Resource: food only
- Rescue action: `share` only
- Conditions:
  - `independent`
  - `shared_regen`
  - `hardcoded`

## Agent State

Each agent stores:

- `energy`
- `position`
- `alive`

Energy is clipped to `[death_threshold, max_energy]`. Agents die when `energy <= death_threshold`.

## Action Space

Discrete action set:

- `0`: move north
- `1`: move east
- `2`: move south
- `3`: move west
- `4`: forage
- `5`: share
- `6`: wait

Dead agents emit no effective action.

## Dynamics

Per step, apply updates in this order:

1. passive energy decay
2. movement
3. forage
4. share
5. food regeneration update
6. death check
7. reward computation
8. observation and logging emission

### Energy Dynamics

- Every live agent loses `metabolic_cost` each step.
- Foraging on an active food cell adds `food_gain`.
- Sharing transfers `share_amount` to one adjacent live agent if possible.
- Sharing reduces total system energy only by the configured `share_overhead` or `share_idle_cost`.
- Reward depends on energy and death only; there is no direct share bonus.

### Food Dynamics

Grid cells maintain:

- `food_active`
- `food_timer`

If an agent forages successfully, the cell deactivates and starts a regeneration timer.

### Independent Condition

- Food regeneration timer is fixed at `regen_base`.
- Population consumption does not alter regeneration timing.
- Reward is own homeostatic reward only.

### Shared Regeneration Condition

- Food regeneration timer is:

`regen_base * (1 + gamma * consumption_rate_window)`

- `consumption_rate_window` is a rolling average of recent successful forage events.
- Reward is own homeostatic reward only.

### Hardcoded Ceiling Condition

- Uses the same world dynamics as the independent condition.
- Reward is:

`own_reward + alpha * mean(other_rewards)`

- Always use mean partner reward, never sum.

## Reward Function

Base reward for agent `i` at time `t`:

`r_i(t) = - (e_i(t) - e*)^2 - C_death * 1[dies at t]`

Hardcoded ceiling reward:

`r_i_ceiling(t) = r_i(t) + alpha * mean_{j != i}(r_j(t))`

## Observation Space

Per agent observation includes only:

- local grid patch centered on the agent
- active food channel
- visible live-agent occupancy channel
- visible corpse occupancy channel
- own normalized energy
- normalized timestep

Observation must not include partner internal energy.

## Logging Requirements

Per environment step, log:

- timestep
- condition
- actions
- rewards
- agent energies
- agent positions
- alive flags
- deaths this step
- successful forage count
- share event count
- active food fraction
- consumption rate window

Per evaluation pair record, log:

- `episode_id`
- `timestep`
- `condition`
- `seed`
- `agent_i`
- `agent_j`
- `energy_i`
- `energy_j`
- `action_i`
- `position_i`
- `position_j`
- `alive_i`
- `alive_j`
- `food_pressure`
- `visible_ij`
- `distance_ij`

## Evaluation Metrics

Primary metrics:

- `C_all_pairs` via binned JSD
- `C_interacting_pairs` via binned JSD on visible pairs
- mean lifetime
- median lifetime
- death rate
- share rate
- forage rate
- food pressure
- mean absolute energy deviation from setpoint

Derived metric:

`G_shared = (C_shared - C_floor) / (C_ceiling - C_floor)`

## Kill-Switch Criteria

Proceed beyond the floor/ceiling checkpoint only if all are true:

1. Independent training beats random on viability.
2. Hardcoded ceiling shows stronger partner-responsive behavior than the floor.
3. `C_ceiling - C_floor` is visibly and numerically non-trivial.

If these gates fail, debug the floor/ceiling setup before extending shared-regeneration experiments.
