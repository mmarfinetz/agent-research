"""Calibrate the Viability World II ecology with scripted policies (CPU only).

Stages (``--stage``):
  search       Latin-hypercube coarse search + local refinement on the search seeds
  heldout      confirm the top-3 refined candidates on the held-out seeds
  sensitivity  one-at-a-time +/-20% changes of key parameters around the chosen config
  all          the three stages in order, then plots and the calibrated config

Policies: ``calibration`` (CalibrationPolicy), ``random`` (RandomPolicy, selection-pressure
control) and ``homeostatic`` (pure mirror, no reproduction; survival-without-births reference).

The simulation loop drives ViabilityWorldV2 directly with the same action-sampling RNG
convention as ``agents.runner.LineageRunner`` (``RandomState([seed, 1])``). It skips prompt
rendering, memory and genomes, which scripted policies never read
(``tests/test_v2_calibration.py`` checks the actions match the runner's).

Example::

    python analysis/calibrate_v2_ecology.py --stage all --search-seeds 0-9 --heldout-seeds 1000-1019
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
os.environ.setdefault("MPLBACKEND", "Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.policy import CalibrationPolicy, EpsilonNoisyPolicy, HomeostaticPolicy, RandomPolicy  # noqa: E402
from envs.viability_world_v2 import ViabilityWorldV2  # noqa: E402

SMOKE_CONFIG = PROJECT_ROOT / "configs" / "v2_0_symbol_births_memory_smoke.yaml"

# Proposed starting targets from the researcher (configurable via --targets-json).
DEFAULT_TARGETS: Dict[str, float] = {
    "max_extinction_rate": 0.10,  # strictly less than
    "min_median_max_generation": 10,
    "min_mean_pop_fraction": 0.30,
    "max_mean_pop_fraction": 0.80,
    "max_frac_steps_at_cap": 0.25,  # strictly less than
    "min_median_lineages_at_50": 2,  # threshold for the diversity target (T6)
    "min_random_extinction_rate": 0.80,
    # T6 metric: "depth3" (round 2: distinct living lineages at ancestor depth 3) or
    # "founder" (round 1: founder lineages with a living member). Threshold above applies to both.
    "diversity_metric": "depth3",
}
TARGET_NAMES = ["extinction", "generation", "pop_low", "pop_high", "cap", "diversity", "random_extinction"]

DIVERSITY_FRACTIONS = (0.25, 0.5, 0.75, 1.0)

# Search space: (low, high, kind). "int" rounds; "choice" samples from a tuple.
SEARCH_SPACE: Dict[str, Tuple] = {
    "metabolic_cost": (0.01, 0.05, "float"),
    "food_gain": (0.2, 0.6, "float"),
    "regen_base": (2, 14, "int"),
    "food_density": (0.1, 0.5, "float"),
    "food_patch_count": ((0, 0, 2, 3), None, "choice"),
    "food_patch_boost": (1.5, 4.0, "float"),
    "food_patch_background_scale": (0.3, 1.0, "float"),
    "birth_threshold": (0.8, 1.45, "float"),
    "birth_cost": (0.02, 0.25, "float"),
    "child_endowment": (0.2, 0.6, "float"),
    "birth_cooldown": (5, 50, "int"),
    "child_initial_cooldown": (5, 60, "int"),
    "max_population": ((6, 8, 10, 12), None, "choice"),
    "episode_length": ((100, 200, 400), None, "choice"),
    "message_cost": (0.002, 0.01, "float"),
}
# Round 2 adds ageing and founder count and widens the population cap.
ROUND2_SPACE: Dict[str, Tuple] = {
    "num_agents": (4, 8, "int"),
    "max_age": (60, 600, "int"),  # repaired to >= 3 * birth_cooldown
    "max_population": ((8, 10, 12, 14, 16, 20, 24), None, "choice"),
}
SENSITIVITY_KEYS = [
    "metabolic_cost", "food_gain", "regen_base", "food_density", "birth_threshold", "birth_cost",
    "child_endowment", "birth_cooldown", "child_initial_cooldown", "max_population", "message_cost",
    "max_age", "num_agents",
]
INT_KEYS = {k for k, v in SEARCH_SPACE.items() if v[2] == "int"} | {"max_population", "episode_length",
                                                                    "food_patch_count", "num_agents", "max_age"}
EPSILON_LEVELS = (0.0, 0.1, 0.2, 0.4)
# BC-teacher proxy (policy name "teacherproxy"): CalibrationPolicy whose forage ceiling each agent (founder or
# child) draws uniformly from these values, independent of its parent; no mutation. It stands in for the
# behaviour-cloned LLM population (measured: same cap occupancy and births as the LLM runs on c044_r08).
TEACHER_CEILINGS = (0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5)
TEACHER_TRAIT = {"founders": "mixture", "inherit": "mixture", "mixture": list(TEACHER_CEILINGS),
                 "mutation_prob": 0.0, "invader": None}


# ----------------------------------------------------------------------------- utilities
def parse_seeds(value: str) -> List[int]:
    seeds: List[int] = []
    for item in str(value).split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            left, right = item.split("-", 1)
            seeds.extend(range(int(left), int(right) + 1))
        else:
            seeds.append(int(item))
    return sorted(set(seeds))


def load_base_env() -> Dict[str, object]:
    return deepcopy(json.loads(SMOKE_CONFIG.read_text())["env"])


def build_env_config(params: Mapping[str, object], horizon: int) -> Tuple[Dict[str, object], int]:
    """Return (env config, episodes) for a parameter set at a fixed lineage-run horizon."""
    env = load_base_env()
    for key, value in params.items():
        if key == "episode_length":
            continue
        env[key] = int(value) if key in INT_KEYS else float(value)
    episode_length = int(params.get("episode_length", env["max_steps"]))
    env["max_steps"] = episode_length
    episodes = max(1, int(math.ceil(horizon / episode_length)))
    return env, episodes


MOVE_ACTION_IDS = (0, 1, 2, 3)
SHARE_ACTION_ID = 5
FORAGE_ACTION_ID = 4
REPRODUCE_ACTION_ID = 7
WAIT_ACTION_ID = 6
# Graded-selection axes: name -> policy-name prefix (value appended). Level 0 is CalibrationPolicy on every axis.
GRADED_AXES = {
    "uniform_noise": "calibration_eps",          # uniform over all legal actions (includes share)
    "move_noise": "calibration_epsmove",         # uniform over legal N/E/S/W only
    "noshare_noise": "calibration_epsnoshare",   # uniform over legal actions except share
    "forage_failure": "calibration_forfail",     # a chosen forage becomes wait with probability p
    "perception_dropout": "calibration_percdrop",  # each visible food cell hidden from the policy with probability p
}


def impairment_of(name: str) -> Tuple[Optional[str], float]:
    """``("forfail"|"percdrop", p)`` for impairment policy names, else ``(None, 0.0)``."""
    for kind in ("forfail", "percdrop"):
        prefix = f"calibration_{kind}"
        if name.startswith(prefix):
            p = float(name[len(prefix):])
            if not 0.0 <= p <= 1.0:
                raise ValueError(f"impairment probability out of range: {name}")
            return kind, p
    return None, 0.0


class SurrogatePolicy:
    """Stochastic scripted stand-in for an LLM policy, matched to competence-probe statistics.

    Per agent-step: forage with ``p_forage_food`` if food is on the agent's cell, else ``p_forage_nofood``;
    share with ``p_share``; reproduce with ``p_reproduce`` when reproduce is legal; the remaining
    probability is spread uniformly over the legal moves N/E/S/W. Probabilities of illegal actions are
    dropped and the row renormalised.
    """

    def __init__(self, p_forage_food: float, p_forage_nofood: float, p_share: float, p_reproduce: float = 0.0):
        self.p_forage_food, self.p_forage_nofood = float(p_forage_food), float(p_forage_nofood)
        self.p_share, self.p_reproduce = float(p_share), float(p_reproduce)

    def action_probs(self, prompts, masks, views=None) -> np.ndarray:
        masks = np.asarray(masks, dtype=np.float64)
        probs = np.zeros_like(masks)
        for i, view in enumerate(views):
            r = int(view["obs_radius"])
            row = probs[i]
            row[FORAGE_ACTION_ID] = self.p_forage_food if view["food"][r][r] else self.p_forage_nofood
            row[SHARE_ACTION_ID] = self.p_share
            if masks[i, REPRODUCE_ACTION_ID] > 0:
                row[REPRODUCE_ACTION_ID] = self.p_reproduce
            row *= masks[i]
            moves = [a for a in MOVE_ACTION_IDS if masks[i, a] > 0]
            rest = max(0.0, 1.0 - row.sum())
            if moves:
                row[moves] += rest / len(moves)
            total = row.sum()
            if total <= 0:
                row[:] = masks[i] / masks[i].sum()
            else:
                row /= total
        return probs


# Qwen2.5-3B-Instruct base, bf16, competence probe (docs/V2_LLM_POLICY.md): P(F | food) 0.662 -> 0.66,
# P(F | no food) 0.182 -> 0.18, mean P(G) 0.168 -> 0.17, P(R | legal) 0.092 (25 reproduce-legal states).
SURROGATES = {
    "surrogate3b": dict(p_forage_food=0.66, p_forage_nofood=0.18, p_share=0.17, p_reproduce=0.0),
    "surrogate3b_repro": dict(p_forage_food=0.66, p_forage_nofood=0.18, p_share=0.17, p_reproduce=0.092),
}


def make_policy(name: str):
    """``calibration``, ``homeostatic``, ``random``, ``calibration_eps<v>`` (uniform noise),
    ``calibration_epsmove<v>`` (noise over moves only), ``calibration_epsnoshare<v>`` (noise over all
    legal actions except share), ``calibration_forfail<p>`` / ``calibration_percdrop<p>`` (CalibrationPolicy;
    the impairment is applied in :func:`simulate`)."""
    if name.startswith("calibration_epsmove"):
        return EpsilonNoisyPolicy(CalibrationPolicy(), float(name[len("calibration_epsmove"):]), MOVE_ACTION_IDS)
    if name.startswith("calibration_epsnoshare"):
        eps = float(name[len("calibration_epsnoshare"):])
        return EpsilonNoisyPolicy(CalibrationPolicy(), eps, [a for a in range(64) if a != SHARE_ACTION_ID])
    if name.startswith("calibration_eps"):
        return EpsilonNoisyPolicy(CalibrationPolicy(), float(name[len("calibration_eps"):]))
    if impairment_of(name)[0] is not None:
        return CalibrationPolicy()
    if name.startswith("calibration_ceil"):
        return CalibrationPolicy(forage_ceiling=float(name[len("calibration_ceil"):]))
    if name in SURROGATES:
        return SurrogatePolicy(**SURROGATES[name])
    if name == "calibration":
        return CalibrationPolicy()
    if name == "homeostatic":
        return HomeostaticPolicy()
    if name == "random":
        return RandomPolicy()
    raise KeyError(name)


# ----------------------------------------------------------------------------- simulation
def spawn_food_density(env: ViabilityWorldV2, position: Tuple[int, int]) -> float:
    """Fraction of in-bounds cells with active food within the observation window around ``position``."""
    x, y = position
    r = env.obs_radius
    window = env.food_active[max(0, x - r): x + r + 1, max(0, y - r): y + r + 1]
    return float(window.mean())


def hide_food(view: Dict[str, object], p: float, rng: np.random.RandomState) -> Tuple[Dict[str, object], int, int]:
    """Copy of ``view`` with each visible food cell (own cell included) hidden with probability ``p``.

    Only the policy's input changes; the world is untouched. Returns (view, food_seen, food_hidden).
    """
    food = [list(row) for row in view["food"]]
    cells = [list(row) for row in view["cells"]]
    seen = hidden = 0
    for px, row in enumerate(food):
        for py, has in enumerate(row):
            if has:
                seen += 1
                if rng.rand() < p:
                    food[px][py] = False
                    if cells[px][py] == "F":
                        cells[px][py] = "."
                    hidden += 1
    out = dict(view)
    out["food"], out["cells"] = food, cells
    return out, seen, hidden


def _new_diag() -> Dict[str, float]:
    keys = ("share_events", "share_own_child", "share_other_kin", "share_nonkin", "pairdist_sum", "pairdist_steps",
            "consumed_total", "consumed_busiest_patch", "consumed_in_patch", "regen_debt_sum", "patch_backlog_sum",
            "patch_waiting_sum", "diag_steps", "forage_chosen", "forage_blocked", "food_seen", "food_hidden",
            "forages_ok", "food_energy_gained", "food_energy_wasted")
    return {k: 0.0 for k in keys}


def replay_forages(env: ViabilityWorldV2, actions: np.ndarray) -> List[Tuple[int, float, float]]:
    """Predict this step's successful forages exactly as ``ViabilityWorldV2.step`` resolves them.

    Called just before ``env.step``. Order: metabolic decay, then forages in slot order (forage does not
    move the agent; the first forager on a food cell eats it). Returns ``(slot, gained, wasted)`` per
    successful forage, where ``wasted = max(0, decayed_energy + food_gain - max_energy)`` is the part of
    ``food_gain`` removed by the energy clip. Read-only.
    """
    food = env.food_active.copy()
    out = []
    for idx, agent in enumerate(env.agents):
        if not (agent.occupied and agent.alive) or int(actions[idx]) != FORAGE_ACTION_ID:
            continue
        x, y = agent.position
        if not food[x, y]:
            continue
        decayed = float(np.clip(agent.energy - env.metabolic_cost, env.death_threshold, env.max_energy))
        after = float(np.clip(decayed + env.food_gain, env.death_threshold, env.max_energy))
        out.append((idx, after - decayed, env.food_gain - (after - decayed)))
        food[x, y] = False
    return out


TRAIT_DEFAULTS = {
    "founders": "half",        # "half" | "restrained" | "greedy": founder forage ceilings
    "restrained": None,        # ceiling of the restrained type (default: env setpoint)
    "greedy": None,            # ceiling of the greedy type (default: env max_energy)
    "invader": None,           # None | "greedy" | "restrained": converted at invade_step
    "invade_step": 200,
    "invader_frac": 0.10,      # fraction of live agents converted (rounded, at least 1)
    "mutation_prob": 0.05,     # per birth: probability the child's ceiling moves by +/- mutation_step
    "mutation_step": 0.05,
    "mixture": None,           # list of ceilings for founders="mixture" / inherit="mixture" (each agent draws one
                               # uniformly, independent of its parent: the BC teacher's per-agent ceiling mixture)
    "inherit": "parent",       # "parent" (child = parent's ceiling, then mutation) | "mixture" (see above) | "random" (negative control:
                               # the child's ceiling is redrawn as restrained or greedy with probability 1/2 each,
                               # independent of the parent; no mutation)
    "series_every": 50,
}


def simulate(env_config: Mapping[str, object], episodes: int, policy_name: str, seed: int,
             horizon: Optional[int] = None, trait: Optional[Mapping[str, object]] = None) -> Dict[str, object]:
    """Run one lineage run. Returns raw logs needed by :func:`compute_metrics`.

    Also records diagnostics (``log["diag"]``) without changing the run: share events by recipient
    type, mean pairwise Manhattan distance between live agents, forages (food cells consumed) inside the
    busiest patch of each episode, the env's ``patch_regen_debt`` and the patch regrowth backlog. For
    impairment policies, forage failure / perception dropout draw from their own RNG streams
    (``RandomState([seed, 3])`` / ``([seed, 4])``), so the action stream is the baseline's.
    """
    if policy_name == "teacherproxy":
        policy_name = "calibration"
        trait = dict(TEACHER_TRAIT) if trait is None else trait
    env = ViabilityWorldV2(seed=seed, **dict(env_config))
    env.reset(seed=seed)
    policy = make_policy(policy_name)
    action_rng = np.random.RandomState([seed, 1])
    imp_kind, imp_p = impairment_of(policy_name)
    # Heritable forage ceiling (harness-level trait, like a genome; the env is unchanged).
    tr = None
    if trait is not None:
        tr = dict(TRAIT_DEFAULTS, **trait)
        tr["restrained"] = float(env.setpoint if tr["restrained"] is None else tr["restrained"])
        tr["greedy"] = float(env.max_energy if tr["greedy"] is None else tr["greedy"])
        tr["midpoint"] = 0.5 * (tr["restrained"] + tr["greedy"])
        trait_rng = np.random.RandomState([seed, 5])
        redraw_rng = np.random.RandomState([seed, 7])
        if tr["inherit"] not in ("parent", "random", "mixture"):
            raise ValueError(f"trait inherit must be 'parent', 'random' or 'mixture', got {tr['inherit']!r}")
        if "mixture" in (tr["inherit"], tr["founders"]):
            if not tr["mixture"]:
                raise ValueError("trait mixture needs a non-empty list of ceilings")
            tr["mixture"] = [float(c) for c in tr["mixture"]]
        birth_pairs: List[Tuple[float, float]] = []
        assign_rng = np.random.RandomState([seed, 6])
        founders = sorted(int(u) for u, r in env.lineage.items() if int(r["generation"]) == 0)
        ceilings: Dict[int, float] = {}
        if tr["founders"] == "half":
            n_greedy = len(founders) // 2 + (seed % 2) * (len(founders) % 2)
            order = list(assign_rng.permutation(founders))
            for i, uid in enumerate(order):
                ceilings[int(uid)] = tr["greedy"] if i < n_greedy else tr["restrained"]
        elif tr["founders"] == "mixture":
            for uid in founders:
                ceilings[uid] = float(tr["mixture"][assign_rng.randint(len(tr["mixture"]))])
        else:
            for uid in founders:
                ceilings[uid] = tr[str(tr["founders"])]
        trait_policies: Dict[float, CalibrationPolicy] = {}
        trait_series: List[Dict[str, float]] = []
        converted: List[int] = []
        invaded_at = None
        waste_by_uid: Dict[int, float] = {}
    forfail_rng = np.random.RandomState([seed, 3])
    percdrop_rng = np.random.RandomState([seed, 4])
    diag = _new_diag()
    horizon = int(horizon if horizon is not None else episodes * env.max_steps)
    decisions: List[int] = []  # live agents at the start of each executed step
    live_after: List[int] = []
    births = 0
    spawn_density: Dict[int, float] = {}  # child uid -> food density around its spawn cell after its birth step
    for episode in range(episodes):
        if episode > 0:
            env.start_next_episode()
        done = False
        patch_counts: Dict[int, int] = {}
        while not done and len(decisions) < horizon:
            live = env.live_slots()
            if not live:
                break
            views = [env.get_agent_view(slot) for slot in live]
            if imp_kind == "percdrop" and imp_p > 0.0:
                hidden_views = []
                for v in views:
                    hv, seen, hid = hide_food(v, imp_p, percdrop_rng)
                    diag["food_seen"] += seen
                    diag["food_hidden"] += hid
                    hidden_views.append(hv)
                views = hidden_views
            masks = env.get_action_masks()[live]
            if tr is None:
                probs = policy.action_probs([""] * len(live), masks, views=views)
            else:
                step_now = len(decisions)
                if tr["invader"] and invaded_at is None and step_now >= int(tr["invade_step"]):
                    uids_live = sorted(env.uid_of_slot(sl) for sl in live)
                    k = max(1, int(round(float(tr["invader_frac"]) * len(uids_live))))
                    for uid in assign_rng.choice(uids_live, size=min(k, len(uids_live)), replace=False):
                        ceilings[int(uid)] = tr[str(tr["invader"])]
                        converted.append(int(uid))
                    invaded_at = step_now
                if step_now % int(tr["series_every"]) == 0:
                    cs = [ceilings[env.uid_of_slot(sl)] for sl in live]
                    trait_series.append({"step": step_now, "live": len(cs),
                                         "greedy": int(sum(c > tr["midpoint"] for c in cs)),
                                         "mean_ceiling": float(np.mean(cs))})
                probs = np.zeros_like(masks, dtype=np.float64)
                for i, slot in enumerate(live):
                    c = ceilings[env.uid_of_slot(slot)]
                    if c not in trait_policies:
                        trait_policies[c] = CalibrationPolicy(forage_ceiling=c)
                    probs[i] = trait_policies[c].action_probs([""], masks[i:i + 1], views=[views[i]])[0]
            actions = np.full(env.num_agents, 6, dtype=int)
            for i, slot in enumerate(live):
                actions[slot] = int(action_rng.choice(env.action_space_n, p=probs[i]))
                if actions[slot] == FORAGE_ACTION_ID:
                    diag["forage_chosen"] += 1
                    if imp_kind == "forfail" and imp_p > 0.0 and forfail_rng.rand() < imp_p:
                        actions[slot] = WAIT_ACTION_ID
                        diag["forage_blocked"] += 1
            uid_by_slot = {slot: env.uid_of_slot(slot) for slot in live}
            positions = np.array([env.agents[slot].position for slot in live], dtype=float)
            if len(live) > 1:
                d = np.abs(positions[:, None, :] - positions[None, :, :]).sum(axis=2)
                diag["pairdist_sum"] += float(d[np.triu_indices(len(live), 1)].mean())
                diag["pairdist_steps"] += 1
            predicted = replay_forages(env, actions)
            food_before = env.food_active.copy()
            _, _, done, info = env.step(actions)
            if len(predicted) != int(info["successful_forages"]):
                raise RuntimeError("forage replay disagrees with the environment")
            for slot_i, gained, wasted in predicted:
                diag["forages_ok"] += 1
                diag["food_energy_gained"] += gained
                diag["food_energy_wasted"] += wasted
                if tr is not None:
                    u = uid_by_slot[slot_i]
                    waste_by_uid[u] = waste_by_uid.get(u, 0.0) + wasted
            if tr is not None:
                for event in info["births"]:
                    parent_c = ceilings[int(event["parent_uid"])]
                    c = parent_c
                    if tr["inherit"] == "random":
                        c = tr["greedy"] if redraw_rng.rand() < 0.5 else tr["restrained"]
                    elif tr["inherit"] == "mixture":
                        c = float(tr["mixture"][redraw_rng.randint(len(tr["mixture"]))])
                    elif trait_rng.rand() < float(tr["mutation_prob"]):
                        c = c + float(tr["mutation_step"]) * (1 if trait_rng.rand() < 0.5 else -1)
                        c = float(np.clip(c, tr["restrained"], tr["greedy"]))
                    ceilings[int(event["child_uid"])] = round(c, 10)
                    birth_pairs.append((float(parent_c), float(ceilings[int(event["child_uid"])])))
            consumed = food_before & ~env.food_active
            for x, y in zip(*np.nonzero(consumed)):
                pid = int(env.food_patch_ids[x, y])
                diag["consumed_total"] += 1
                if pid >= 0:
                    diag["consumed_in_patch"] += 1
                    patch_counts[pid] = patch_counts.get(pid, 0) + 1
            for donor_slot, recipient_slot in info.get("share_pairs", []):
                donor, recipient = uid_by_slot[int(donor_slot)], uid_by_slot[int(recipient_slot)]
                diag["share_events"] += 1
                if env.lineage[recipient]["parent_uid"] == donor:
                    diag["share_own_child"] += 1
                elif recipient in env.kin_uids(donor):
                    diag["share_other_kin"] += 1
                else:
                    diag["share_nonkin"] += 1
            in_patch = env.food_patch_ids >= 0
            if len(env.patch_regen_debt):
                diag["regen_debt_sum"] += float(np.mean(env.patch_regen_debt))
            if in_patch.any():
                timers = env.food_timer[in_patch]
                diag["patch_backlog_sum"] += float(np.clip(timers, 0, None).mean())
                diag["patch_waiting_sum"] += float((timers > 0).mean())
            diag["diag_steps"] += 1
            births += len(info["births"])
            for event in info["births"]:
                spawn_density[int(event["child_uid"])] = spawn_food_density(env, tuple(event["position"]))
            decisions.append(len(live))
            live_after.append(len(env.live_slots()))
        diag["consumed_busiest_patch"] += max(patch_counts.values()) if patch_counts else 0
        if not env.live_slots() or len(decisions) >= horizon:
            break
    return {
        "lineage": deepcopy(env.lineage),
        "decisions": decisions,
        "live_after": live_after,
        "births": births,
        "spawn_density": spawn_density,
        "horizon": horizon,
        "max_population": env.max_population,
        "num_founders": env.num_founders,
        "diag": diag,
        **({"trait": {"ceilings": ceilings, "series": trait_series, "converted": converted, "invaded_at": invaded_at,
                      "waste_by_uid": waste_by_uid, "birth_pairs": birth_pairs, "cfg": tr}} if tr is not None else {}),
    }


def diagnostic_metrics(diag: Optional[Mapping[str, float]], agent_steps: int) -> Dict[str, float]:
    """Per-run diagnostics from ``simulate``'s ``diag`` counters (NaN where undefined)."""
    if not diag:
        return {}
    def ratio(a, b):
        return float(a / b) if b else float("nan")
    return {
        "share_events": diag["share_events"],
        "share_own_child": diag["share_own_child"],
        "share_other_kin": diag["share_other_kin"],
        "share_nonkin": diag["share_nonkin"],
        "share_per_1000_agent_steps": ratio(1000.0 * diag["share_events"], agent_steps),
        "mean_pairwise_distance": ratio(diag["pairdist_sum"], diag["pairdist_steps"]),
        "foods_consumed": diag["consumed_total"],
        "busiest_patch_forage_frac": ratio(diag["consumed_busiest_patch"], diag["consumed_total"]),
        "in_patch_forage_frac": ratio(diag["consumed_in_patch"], diag["consumed_total"]),
        "mean_patch_regen_debt": ratio(diag["regen_debt_sum"], diag["diag_steps"]),
        "mean_patch_backlog_steps": ratio(diag["patch_backlog_sum"], diag["diag_steps"]),
        "mean_patch_waiting_frac": ratio(diag["patch_waiting_sum"], diag["diag_steps"]),
        "forage_chosen": diag["forage_chosen"],
        "forage_blocked_frac": ratio(diag["forage_blocked"], diag["forage_chosen"]),
        "successful_forages": diag.get("forages_ok", float("nan")),
        "food_energy_wasted": diag.get("food_energy_wasted", float("nan")),
        "wasted_frac_of_food_gain": ratio(diag.get("food_energy_wasted", 0.0),
                                          diag.get("food_energy_wasted", 0.0) + diag.get("food_energy_gained", 0.0)),
        "wasted_per_1000_agent_steps": ratio(1000.0 * diag.get("food_energy_wasted", 0.0), agent_steps),
        "food_hidden_frac": ratio(diag["food_hidden"], diag["food_seen"]),
    }


def founder_root(lineage: Mapping[int, Mapping[str, object]], uid: int) -> int:
    while lineage[uid]["parent_uid"] is not None:
        uid = int(lineage[uid]["parent_uid"])
    return uid


def lineages_alive_at(lineage: Mapping[int, Mapping[str, object]], steps_completed: int) -> int:
    """Founder lineages with at least one living member after ``steps_completed`` global steps.

    An agent is alive after step ``t - 1`` iff ``birth_step <= t - 1`` and it had not died by then
    (``death_step`` is None or ``> t - 1``). Founders have ``birth_step = 0``.
    """
    return len({founder_root(lineage, uid) for uid in alive_uids_at(lineage, steps_completed)})


def alive_uids_at(lineage: Mapping[int, Mapping[str, object]], steps_completed: int) -> List[int]:
    last = steps_completed - 1
    alive = []
    for uid, record in lineage.items():
        born = int(record["birth_step"]) <= last if steps_completed > 0 else int(record["generation"]) == 0
        died = record["death_step"] is not None and int(record["death_step"]) <= last
        if born and not died:
            alive.append(int(uid))
    return alive


def ancestor_at_depth(lineage: Mapping[int, Mapping[str, object]], uid: int, depth: int) -> int:
    """The ancestor ``depth`` generations up (great-grandparent for 3); the founder if the line is shorter."""
    for _ in range(depth):
        parent = lineage[uid]["parent_uid"]
        if parent is None:
            break
        uid = int(parent)
    return uid


def depth_lineages_at(lineage: Mapping[int, Mapping[str, object]], steps_completed: int, depth: int = 3) -> int:
    """Distinct living lineages at ancestor depth ``depth``: the number of distinct depth-``depth``
    ancestors among agents alive after ``steps_completed`` steps."""
    return len({ancestor_at_depth(lineage, uid, depth) for uid in alive_uids_at(lineage, steps_completed)})


def effective_population_size(lineage: Mapping[int, Mapping[str, object]], mean_live: float) -> Dict[str, float]:
    """Variance-in-offspring estimate ``Ne = (4 N - 2) / (Vk + 2)`` (Hill 1972 form for a stationary
    population), with ``N`` the mean live population over executed steps and ``Vk`` the sample variance of
    lifetime offspring counts among agents whose lives ended before the horizon (complete lifetimes)."""
    children: Dict[int, int] = {int(u): 0 for u in lineage}
    for record in lineage.values():
        if record["parent_uid"] is not None:
            children[int(record["parent_uid"])] += 1
    completed = [children[int(u)] for u, r in lineage.items() if r["death_step"] is not None]
    if len(completed) < 2:
        return {"ne": float("nan"), "offspring_mean_completed": float("nan"),
                "offspring_var_completed": float("nan"), "n_completed": float(len(completed))}
    var_k = float(np.var(completed, ddof=1))
    return {
        "ne": float((4.0 * mean_live - 2.0) / (var_k + 2.0)),
        "offspring_mean_completed": float(np.mean(completed)),
        "offspring_var_completed": var_k,
        "n_completed": float(len(completed)),
    }


def compute_metrics(log: Mapping[str, object]) -> Dict[str, float]:
    """Per-lineage-run metrics. Steps after extinction count as zero population."""
    horizon = int(log["horizon"])
    max_pop = int(log["max_population"])
    live_after = np.zeros(horizon, dtype=float)
    executed = len(log["live_after"])
    live_after[:executed] = log["live_after"]
    # The loop stops only at the horizon or at extinction (episodes * max_steps >= horizon).
    extinct = executed > 0 and int(log["live_after"][-1]) == 0
    extinction_step = executed if extinct else None
    lineage = log["lineage"]
    out: Dict[str, float] = {
        "extinct": int(extinct),
        "extinction_step": float(extinction_step) if extinction_step is not None else float("nan"),
        "survival_steps": float(executed if extinct else horizon),
        "steps_executed": float(executed),
        "mean_live": float(live_after.mean()),
        "mean_pop_fraction": float(live_after.mean() / max_pop),
        "frac_steps_at_cap": float(np.mean(live_after == max_pop)),
        "births": float(log["births"]),
        "births_per_1000_steps": float(1000.0 * log["births"] / executed) if executed else 0.0,
        "max_generation": float(max(int(r["generation"]) for r in lineage.values())),
        "agents_ever": float(len(lineage)),
        "live_agent_steps": float(np.sum(log["decisions"])),
    }
    for frac in DIVERSITY_FRACTIONS:
        steps = int(round(frac * horizon))
        out[f"lineages_at_{int(frac * 100)}"] = float(lineages_alive_at(lineage, steps))
        out[f"depth3_at_{int(frac * 100)}"] = float(depth_lineages_at(lineage, steps, 3))
    deaths = [r for r in lineage.values() if r["death_step"] is not None]
    out["founders_alive_end"] = float(sum(1 for r in lineage.values()
                                          if r["generation"] == 0 and r["death_step"] is None))
    out["aged_death_fraction"] = (float(sum(r.get("death_cause") == "age" for r in deaths) / len(deaths))
                                  if deaths else float("nan"))
    out["offspring_per_agent"] = float((len(lineage) - log["num_founders"]) / len(lineage))
    out.update(diagnostic_metrics(log.get("diag"), sum(log["decisions"])))
    lifespans = [int(r["death_step"]) - int(r["birth_step"]) for r in lineage.values() if r["death_step"] is not None]
    out["mean_completed_lifespan"] = float(np.mean(lifespans)) if lifespans else float("nan")
    out["starvation_deaths"] = float(sum(r.get("death_cause") == "starvation" for r in deaths))
    out["deaths"] = float(len(deaths))
    mean_live_executed = float(np.mean(log["live_after"])) if executed else 0.0
    out.update(effective_population_size(lineage, mean_live_executed))
    return out


def run_job(job: Tuple[str, Dict[str, object], str, int, int]) -> Dict[str, object]:
    config_id, params, policy_name, seed, horizon = job
    env_config, episodes = build_env_config(params, horizon)
    log = simulate(env_config, episodes, policy_name, seed, horizon=horizon)
    row = {"config_id": config_id, "policy": policy_name, "seed": seed}
    row.update(compute_metrics(log))
    return row


def run_jobs(jobs: Sequence[Tuple], workers: int) -> pd.DataFrame:
    if workers <= 1:
        rows = [run_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(run_job, jobs, chunksize=1))
    return pd.DataFrame(rows)


def relabel_competent(runs: pd.DataFrame, competent: str) -> pd.DataFrame:
    """Rows of the competent policy (``--competent-policy``) get the role label "calibration" used by the
    targets; the policy actually run is kept in ``policy_name``."""
    runs = runs.copy()
    runs["policy_name"] = runs["policy"]
    runs.loc[runs.policy == competent, "policy"] = "calibration"
    return runs


# ----------------------------------------------------------------------------- scoring
def aggregate(runs: pd.DataFrame, targets: Mapping[str, float]) -> pd.DataFrame:
    """Per-config aggregates and per-target misses (0 = met). Never blended into one score."""
    rows = []
    for config_id, group in runs.groupby("config_id", sort=False):
        cal = group[group.policy == "calibration"]
        rnd = group[group.policy == "random"]
        hom = group[group.policy == "homeostatic"]
        row = {
            "config_id": config_id,
            "n_seeds": int(len(cal)),
            "cal_extinction_rate": float(cal.extinct.mean()),
            "cal_median_max_generation": float(cal.max_generation.median()),
            "cal_mean_pop_fraction": float(cal.mean_pop_fraction.mean()),
            "cal_frac_steps_at_cap": float(cal.frac_steps_at_cap.mean()),
            "cal_median_lineages_at_25": float(cal.lineages_at_25.median()),
            "cal_median_lineages_at_50": float(cal.lineages_at_50.median()),
            "cal_median_lineages_at_75": float(cal.lineages_at_75.median()),
            "cal_median_lineages_at_100": float(cal.lineages_at_100.median()),
            **{f"cal_median_depth3_at_{q}": float(cal[f"depth3_at_{q}"].median())
               for q in (25, 50, 75, 100) if f"depth3_at_{q}" in cal},
            **({"cal_median_ne": float(cal["ne"].median()),
                "cal_median_offspring_var": float(cal.offspring_var_completed.median()),
                "cal_median_founders_alive_end": float(cal.founders_alive_end.median()),
                "cal_mean_aged_death_fraction": float(cal.aged_death_fraction.mean())} if "ne" in cal else {}),
            "cal_births_per_1000_steps": float(cal.births_per_1000_steps.mean()),
            **({"cal_starvation_share_of_deaths": float(cal.starvation_deaths.sum() / cal.deaths.sum())
                if cal.deaths.sum() else float("nan")} if "starvation_deaths" in cal else {}),
            "cal_median_survival": float(cal.survival_steps.median()),
            "cal_mean_live_agent_steps": float(cal.live_agent_steps.mean()),
            "cal_max_live_agent_steps": float(cal.live_agent_steps.max()),
            "random_extinction_rate": float(rnd.extinct.mean()) if len(rnd) else float("nan"),
            "random_median_survival": float(rnd.survival_steps.median()) if len(rnd) else float("nan"),
            "random_median_max_generation": float(rnd.max_generation.median()) if len(rnd) else float("nan"),
        }
        if len(hom):
            row["homeostatic_extinction_rate"] = float(hom.extinct.mean())
            row["homeostatic_median_survival"] = float(hom.survival_steps.median())
        row["gap_extinction_rate"] = row["random_extinction_rate"] - row["cal_extinction_rate"]
        row["gap_median_survival"] = row["cal_median_survival"] - row["random_median_survival"]
        misses = target_misses(row, targets)
        row.update({f"miss_{k}": v for k, v in misses.items()})
        row["targets_met"] = int(sum(v == 0.0 for v in misses.values()))
        row["normalized_miss_sum"] = float(sum(misses.values()))
        margins = target_margins(row, targets)
        row.update({f"margin_{k}": v for k, v in margins.items()})
        row["min_margin"] = float(min(margins.values()))
        rows.append(row)
    return pd.DataFrame(rows)


def target_misses(row: Mapping[str, float], t: Mapping[str, float]) -> Dict[str, float]:
    """Normalized distance to each target; 0.0 when met. Used to rank, reported separately."""
    ext = row["cal_extinction_rate"]
    pop = row["cal_mean_pop_fraction"]
    cap = row["cal_frac_steps_at_cap"]
    rnd = row["random_extinction_rate"]
    return {
        "extinction": 0.0 if ext < t["max_extinction_rate"] else (ext - t["max_extinction_rate"] + 1e-9) / (1 - t["max_extinction_rate"]),
        "generation": max(0.0, (t["min_median_max_generation"] - row["cal_median_max_generation"]) / t["min_median_max_generation"]),
        "pop_low": max(0.0, (t["min_mean_pop_fraction"] - pop) / t["min_mean_pop_fraction"]),
        "pop_high": max(0.0, (pop - t["max_mean_pop_fraction"]) / (1 - t["max_mean_pop_fraction"])),
        "cap": 0.0 if cap < t["max_frac_steps_at_cap"] else (cap - t["max_frac_steps_at_cap"] + 1e-9) / (1 - t["max_frac_steps_at_cap"]),
        "diversity": max(0.0, (t["min_median_lineages_at_50"] - row[
            "cal_median_depth3_at_50" if t.get("diversity_metric", "depth3") == "depth3" else "cal_median_lineages_at_50"
        ]) / t["min_median_lineages_at_50"]),
        "random_extinction": 0.0 if (not np.isnan(rnd) and rnd >= t["min_random_extinction_rate"]) else (t["min_random_extinction_rate"] - (0 if np.isnan(rnd) else rnd)) / t["min_random_extinction_rate"],
    }


def target_margins(row: Mapping[str, float], t: Mapping[str, float]) -> Dict[str, float]:
    """Normalized slack on each target (> 0 met with room, <= 0 at or past the threshold), capped at 1.

    Tie-breaker only (added in round 2, before any held-out run, because 22 search
    configs met all seven targets with a miss sum of 0): among configs with equal
    targets met and miss sum, prefer the larger smallest margin. Each margin uses the
    same denominator as the corresponding miss.
    """
    ext = row["cal_extinction_rate"]
    pop = row["cal_mean_pop_fraction"]
    cap = row["cal_frac_steps_at_cap"]
    rnd = row["random_extinction_rate"]
    div = row["cal_median_depth3_at_50" if t.get("diversity_metric", "depth3") == "depth3" else "cal_median_lineages_at_50"]
    raw = {
        "extinction": (t["max_extinction_rate"] - ext) / t["max_extinction_rate"],
        "generation": (row["cal_median_max_generation"] - t["min_median_max_generation"]) / t["min_median_max_generation"],
        "pop_low": (pop - t["min_mean_pop_fraction"]) / t["min_mean_pop_fraction"],
        "pop_high": (t["max_mean_pop_fraction"] - pop) / (1 - t["max_mean_pop_fraction"]),
        "cap": (t["max_frac_steps_at_cap"] - cap) / t["max_frac_steps_at_cap"],
        "diversity": (div - t["min_median_lineages_at_50"]) / t["min_median_lineages_at_50"],
        "random_extinction": ((0.0 if np.isnan(rnd) else rnd) - t["min_random_extinction_rate"]) / (1 - t["min_random_extinction_rate"]),
    }
    return {k: float(min(1.0, v)) for k, v in raw.items()}


def rank(agg: pd.DataFrame, targets: Optional[Mapping[str, float]] = None) -> pd.DataFrame:
    """targets_met (desc), normalized_miss_sum (asc), then min_margin (desc); stable sort."""
    agg = agg.copy()
    if "min_margin" not in agg or agg["min_margin"].isna().any():
        t = dict(DEFAULT_TARGETS, **(targets or {}))
        agg["min_margin"] = [min(target_margins(r, t).values()) for _, r in agg.iterrows()]
    return agg.sort_values(["targets_met", "normalized_miss_sum", "min_margin"], ascending=[False, True, False],
                           kind="mergesort").reset_index(drop=True)


# ----------------------------------------------------------------------------- sampling
def latin_hypercube(n: int, rng: np.random.RandomState) -> List[Dict[str, object]]:
    keys = list(SEARCH_SPACE)
    samples = [dict() for _ in range(n)]
    for key in keys:
        low, high, kind = SEARCH_SPACE[key]
        u = (rng.permutation(n) + rng.uniform(size=n)) / n
        for i in range(n):
            if kind == "choice":
                options = low
                samples[i][key] = options[min(len(options) - 1, int(u[i] * len(options)))]
            elif kind == "int":
                samples[i][key] = int(round(low + u[i] * (high - low)))
            else:
                samples[i][key] = float(round(low + u[i] * (high - low), 4))
    return [repair(s) for s in samples]


def repair(params: Dict[str, object]) -> Dict[str, object]:
    """Keep reproduction possible at threshold: threshold > cost + endowment + 0.05."""
    params = dict(params)
    floor = float(params["birth_cost"]) + float(params["child_endowment"]) + 0.05
    if float(params["birth_threshold"]) < floor:
        params["birth_threshold"] = float(round(min(1.45, floor), 4))
    if float(params["birth_threshold"]) < float(params["birth_cost"]) + float(params["child_endowment"]) + 0.05:
        params["child_endowment"] = float(round(float(params["birth_threshold"]) - float(params["birth_cost"]) - 0.05, 4))
    # Round 2: ageing must leave room for reproduction; the cap must hold the founders.
    if "max_age" in params:
        params["max_age"] = int(max(int(params["max_age"]), 3 * int(params["birth_cooldown"])))
    if "num_agents" in params and "max_population" in params:
        params["max_population"] = int(max(int(params["max_population"]), int(params["num_agents"])))
    return params


def perturb(params: Mapping[str, object], rng: np.random.RandomState, scale: float = 0.2) -> Dict[str, object]:
    out = dict(params)
    for key, (low, high, kind) in SEARCH_SPACE.items():
        if rng.rand() > 0.5:
            continue
        if kind == "choice":
            options = list(low)
            idx = options.index(out[key]) if out[key] in options else 0
            out[key] = options[int(np.clip(idx + rng.choice([-1, 1]), 0, len(options) - 1))]
        else:
            value = float(out[key]) * float(np.exp(rng.uniform(-scale, scale)))
            value = float(np.clip(value, low, high))
            out[key] = int(round(value)) if kind == "int" else float(round(value, 4))
    return repair(out)


# ----------------------------------------------------------------------------- stages
def jobs_for(configs: Mapping[str, Mapping[str, object]], policies: Sequence[str], seeds: Sequence[int],
             horizon: int) -> List[Tuple]:
    return [(cid, dict(p), pol, int(s), horizon) for cid, p in configs.items() for pol in policies for s in seeds]


def params_table(configs: Mapping[str, Mapping[str, object]]) -> pd.DataFrame:
    return pd.DataFrame([{"config_id": cid, **p, "params_json": json.dumps(p, sort_keys=True)}
                         for cid, p in configs.items()])


def stage_search(args, targets, out: Path) -> pd.DataFrame:
    rng = np.random.RandomState(args.search_rng)
    seeds = parse_seeds(args.search_seeds)
    coarse = {f"{args.tag}c{i:03d}": p for i, p in enumerate(latin_hypercube(args.n_coarse, rng))}
    runs = relabel_competent(run_jobs(jobs_for(coarse, [args.competent_policy, "random"], seeds, args.horizon),
                                      args.workers), args.competent_policy)
    runs.to_csv(out / f"{args.tag}coarse_runs.csv", index=False)
    agg = rank(aggregate(runs, targets).merge(params_table(coarse), on="config_id"))
    agg.to_csv(out / f"{args.tag}coarse_configs.csv", index=False)

    parents = agg.head(args.top_k)
    refine = {}
    for _, row in parents.iterrows():
        base = json.loads(row.params_json)
        refine[f"{row.config_id}"] = base
        for j in range(args.n_refine_per):
            refine[f"{row.config_id}_r{j:02d}"] = perturb(base, rng)
    new = {k: v for k, v in refine.items() if k not in coarse}
    runs_r = relabel_competent(run_jobs(jobs_for(new, [args.competent_policy, "random"], seeds, args.horizon),
                                        args.workers), args.competent_policy)
    runs_r.to_csv(out / f"{args.tag}refine_runs.csv", index=False)
    all_runs = pd.concat([runs, runs_r], ignore_index=True)
    agg_r = rank(aggregate(all_runs[all_runs.config_id.isin(list(refine))], targets)
                 .merge(params_table(refine), on="config_id"))
    agg_r.to_csv(out / f"{args.tag}refine_configs.csv", index=False)
    return agg_r


def _resolve_csv(out: Path, name: str) -> Path:
    path = Path(name)
    if path.is_absolute():
        return path
    return out / path if (out / path).exists() else PROJECT_ROOT / path


def stage_heldout(args, targets, out: Path) -> pd.DataFrame:
    """Top 3 pooled candidates (eligible to be chosen) plus optional reference configs (reported only)."""
    pooled = pd.concat([pd.read_csv(_resolve_csv(out, name)) for name in args.candidate_files.split(",")],
                       ignore_index=True)
    top = rank(pooled.drop_duplicates("config_id"), targets).head(3)
    configs = {row.config_id: json.loads(row.params_json) for _, row in top.iterrows()}
    roles = {cid: "candidate" for cid in configs}
    for item in filter(None, (args.reference_configs or "").split(",")):
        path, config_id = item.rsplit(":", 1)
        table = pd.read_csv(_resolve_csv(out, path))
        configs[config_id] = json.loads(table[table.config_id == config_id].iloc[0].params_json)
        roles[config_id] = "reference"
    seeds = parse_seeds(args.heldout_seeds)
    runs = relabel_competent(run_jobs(jobs_for(configs, [args.competent_policy, "random", "homeostatic"], seeds,
                                               args.horizon), args.workers), args.competent_policy)
    runs.to_csv(out / "heldout_runs.csv", index=False)
    agg = aggregate(runs, targets).merge(params_table(configs), on="config_id")
    agg.insert(1, "role", agg.config_id.map(roles))
    agg = rank(agg)
    agg.to_csv(out / "heldout_configs.csv", index=False)
    return agg


def chosen_params(out: Path) -> Tuple[str, Dict[str, object]]:
    """Best held-out candidate under the fixed ranking (reference configs are never chosen)."""
    agg = pd.read_csv(out / "heldout_configs.csv")
    if "role" in agg:
        agg = agg[agg.role == "candidate"]
    row = rank(agg).iloc[0]
    return str(row.config_id), json.loads(row.params_json)


def stage_sensitivity(args, targets, out: Path) -> pd.DataFrame:
    chosen_id, base = chosen_params(out)
    seeds = parse_seeds(args.search_seeds)
    configs = {"base": dict(base)}
    for key in SENSITIVITY_KEYS:
        for sign, factor in (("minus20", 0.8), ("plus20", 1.2)):
            p = dict(base)
            value = float(base[key]) * factor
            if key not in base:
                continue
            founders = int(base.get("num_agents", load_base_env()["num_agents"]))
            if key == "max_population":
                value = max(founders, int(round(value)))  # the cap must hold the founders
            if key == "num_agents":
                value = min(int(round(value)), int(base.get("max_population", founders)))
            p[key] = int(round(value)) if key in INT_KEYS else float(round(value, 5))
            configs[f"{key}_{sign}"] = p  # deliberately no repair(): report what breaks
    runs = relabel_competent(run_jobs(jobs_for(configs, [args.competent_policy, "random"], seeds, args.horizon),
                                      args.workers), args.competent_policy)
    runs.to_csv(out / "sensitivity_runs.csv", index=False)
    agg = aggregate(runs, targets).merge(params_table(configs), on="config_id")
    agg.insert(1, "chosen_config_id", chosen_id)
    agg.to_csv(out / "sensitivity_configs.csv", index=False)
    return agg


# ----------------------------------------------------------------------------- graded selection
def child_records(log: Mapping[str, object], window: int) -> List[Dict[str, object]]:
    """One row per child: spawn food density and whether it survived ``window`` steps after its birth step.

    ``survived`` means alive after global step ``birth_step + window`` (``death_step`` None or larger).
    Children whose window extends past the last executed step are marked ``censored`` and excluded
    from survival statistics.
    """
    lineage = log["lineage"]
    executed = len(log["live_after"])
    offspring: Dict[int, int] = {int(u): 0 for u in lineage}
    for record in lineage.values():
        if record["parent_uid"] is not None:
            offspring[int(record["parent_uid"])] += 1
    rows = []
    for uid, density in sorted(log["spawn_density"].items()):
        record = lineage[uid]
        birth, death = int(record["birth_step"]), record["death_step"]
        rows.append({
            "child_uid": int(uid),
            "birth_step": birth,
            "spawn_food_density": float(density),
            "censored": int(birth + window >= executed),
            "survived": int(death is None or int(death) > birth + window),
            "offspring": offspring[int(uid)],
        })
    return rows


def graded_job(job: Tuple[Dict[str, object], str, float, str, int, int]) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    params, axis, level, policy_name, seed, horizon = job
    env_config, episodes = build_env_config(params, horizon)
    log = simulate(env_config, episodes, policy_name, seed, horizon=horizon)
    row = {"axis": axis, "level": level, "policy_name": policy_name, "seed": seed}
    row.update(compute_metrics(log))
    children = [{"axis": axis, "level": level, "seed": seed, **c}
                for c in child_records(log, int(env_config["child_initial_cooldown"]))]
    return row, children


def logistic_fit(y: np.ndarray, X: np.ndarray, max_iter: int = 100, ridge: float = 1e-8) -> np.ndarray:
    """Maximum-likelihood logistic regression by Newton-Raphson (``X`` includes the intercept column).

    A tiny ridge term keeps the Hessian invertible for separable or collinear columns.
    """
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30, 30)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = mu * (1.0 - mu)
        grad = X.T @ (y - mu) - ridge * beta
        hess = (X * w[:, None]).T @ X + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


def log_likelihood(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc_score(y: np.ndarray, score: np.ndarray) -> float:
    """ROC AUC via the rank-sum (Mann-Whitney) statistic, ties given half credit."""
    y = np.asarray(y, dtype=int)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = pd.Series(score).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def logistic_decomposition(children: pd.DataFrame) -> Dict[str, float]:
    """Child survival ~ spawn food density, impairment level (categorical), and both.

    Reports McFadden pseudo-R^2 (1 - LL_model / LL_null) and in-sample ROC AUC for each model.
    """
    data = children[children.censored == 0]
    y = data.survived.to_numpy(dtype=float)
    ones = np.ones((len(data), 1))
    density = data[["spawn_food_density"]].to_numpy(dtype=float)
    levels = sorted(data.level.unique())
    dummies = (np.column_stack([(data.level == lv).to_numpy(dtype=float) for lv in levels[1:]])
               if len(levels) > 1 else np.zeros((len(data), 0)))
    null_ll = log_likelihood(y, np.full(len(y), y.mean()))
    out = {"n_children": int(len(data)), "n_censored_excluded": int((children.censored == 1).sum()),
           "survival_rate": float(y.mean())}
    for name, X in (("density", np.hstack([ones, density])), ("level", np.hstack([ones, dummies])),
                    ("density_and_level", np.hstack([ones, dummies, density]))):
        beta = logistic_fit(y, X)
        prob = 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -30, 30)))
        out[f"pseudo_r2_{name}"] = float(1.0 - log_likelihood(y, prob) / null_ll) if null_ll < 0 else float("nan")
        out[f"auc_{name}"] = auc_score(y, prob)
        if name == "density":
            out["density_coef"] = float(beta[1])
    return out


GRADED_DECLINE_COLUMNS = ("mean_completed_lifespan", "mean_offspring_per_completed_life", "child_survival_rate",
                          "mean_survival_steps", "mean_offspring_per_agent")
GRADED_DIAG_COLUMNS = ("share_events", "share_own_child", "share_other_kin", "share_nonkin",
                       "share_per_1000_agent_steps", "mean_pairwise_distance", "busiest_patch_forage_frac",
                       "in_patch_forage_frac", "mean_patch_regen_debt", "mean_patch_backlog_steps",
                       "mean_patch_waiting_frac", "forage_blocked_frac", "food_hidden_frac")


def graded_summary(runs: pd.DataFrame, children: pd.DataFrame, chosen_id: str) -> pd.DataFrame:
    """Per-axis, per-level summary. ``nonincreasing_<col>``: every step to a higher level is <= the previous
    value; ``strict_decline_<col>``: every step is <. Extinction and the starvation share of deaths are
    expected to rise (``nondecreasing_`` / ``strict_rise_``). Flags are per axis. Diagnostics are run means."""
    if "axis" not in runs:
        runs = runs.assign(axis="uniform_noise", level=runs["epsilon"])
        children = children.assign(axis="uniform_noise", level=children["epsilon"])
    rows = []
    for (axis, level), group in runs.groupby(["axis", "level"], sort=True):
        kids = children[(children.axis == axis) & (children.level == level) & (children.censored == 0)]
        deaths = float(group.deaths.sum()) if "deaths" in group else float("nan")
        row = {
            "chosen_config_id": chosen_id, "axis": axis, "level": level, "n_seeds": int(len(group)),
            "extinction_rate": float(group.extinct.mean()),
            "median_survival_steps": float(group.survival_steps.median()),
            "mean_survival_steps": float(group.survival_steps.mean()),
            "mean_completed_lifespan": float(group.mean_completed_lifespan.mean()) if "mean_completed_lifespan" in group else float("nan"),
            "mean_offspring_per_completed_life": float(group.offspring_mean_completed.mean()),
            "mean_offspring_per_agent": float(group.offspring_per_agent.mean()),
            "starvation_share_of_deaths": float(group.starvation_deaths.sum() / deaths) if deaths else float("nan"),
            "child_survival_rate": float(kids.survived.mean()) if len(kids) else float("nan"),
            "mean_live": float(group.mean_live.mean()),
            "mean_births": float(group.births.mean()),
            "median_max_generation": float(group.max_generation.median()),
        }
        for col in GRADED_DIAG_COLUMNS:
            if col in group:
                row[col] = float(group[col].mean())
        rows.append(row)
    summary = pd.DataFrame(rows).sort_values(["axis", "level"]).reset_index(drop=True)
    for axis, idx in summary.groupby("axis").groups.items():
        sub = summary.loc[idx].sort_values("level")
        for col in GRADED_DECLINE_COLUMNS:
            d = np.diff(sub[col].to_numpy())
            summary.loc[idx, f"nonincreasing_{col}"] = bool(np.all(d <= 0))
            summary.loc[idx, f"strict_decline_{col}"] = bool(np.all(d < 0))
        for col in ("extinction_rate", "starvation_share_of_deaths"):
            d = np.diff(sub[col].to_numpy())
            summary.loc[idx, f"nondecreasing_{col}"] = bool(np.all(d >= 0))
            summary.loc[idx, f"strict_rise_{col}"] = bool(np.all(d > 0))
    return summary


def stage_graded(args, targets, out: Path) -> pd.DataFrame:
    """Graded selection on held-out seeds: every axis in ``GRADED_AXES`` at ``EPSILON_LEVELS``.

    Level 0 is plain CalibrationPolicy on every axis, so it is simulated once and shared.
    """
    chosen_id, params = chosen_params(out)
    seeds = parse_seeds(args.heldout_seeds)
    axes = [a.strip() for a in (getattr(args, "graded_axes", None) or ",".join(GRADED_AXES)).split(",") if a.strip()]
    jobs, shared = [], {}
    for s in seeds:
        jobs.append((dict(params), "__baseline__", 0.0, "calibration_eps0.0", int(s), args.horizon))
    for axis in axes:
        for lv in EPSILON_LEVELS:
            if float(lv) == 0.0:
                continue
            for s in seeds:
                jobs.append((dict(params), axis, float(lv), f"{GRADED_AXES[axis]}{lv}", int(s), args.horizon))
    if args.workers <= 1:
        results = [graded_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(graded_job, jobs, chunksize=1))
    run_rows, child_rows = [], []
    for row, kids in results:
        if row["axis"] == "__baseline__":
            for axis in axes:
                run_rows.append(dict(row, axis=axis))
                child_rows.extend(dict(k, axis=axis) for k in kids)
        else:
            run_rows.append(row)
            child_rows.extend(kids)
    runs, children = pd.DataFrame(run_rows), pd.DataFrame(child_rows)
    runs.to_csv(out / "graded_runs.csv", index=False)
    children.to_csv(out / "graded_children.csv", index=False)
    summary = graded_summary(runs, children, chosen_id)
    summary.to_csv(out / "graded_summary.csv", index=False)
    env_config = build_env_config(params, args.horizon)[0]
    variance = pd.DataFrame([
        {"chosen_config_id": chosen_id, "axis": axis, "survival_window_steps": int(env_config["child_initial_cooldown"]),
         **logistic_decomposition(children[children.axis == axis])}
        for axis in axes])
    variance.to_csv(out / "graded_variance.csv", index=False)
    import matplotlib.pyplot as plt

    cols = ("mean_completed_lifespan", "mean_offspring_per_completed_life", "child_survival_rate",
            "starvation_share_of_deaths")
    labels = ("mean completed lifespan (steps)", "offspring per completed life", "child survival rate",
              "starvation share of deaths")
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.8))
    styles = ["-", "--", "-.", ":", (0, (5, 1))]
    for ax, col, label in zip(axs, cols, labels):
        for i, axis in enumerate(axes):
            sub = summary[summary.axis == axis].sort_values("level")
            ax.plot(sub.level, sub[col], marker="o", linestyle=styles[i % len(styles)], label=axis)
        ax.set_xlabel("level (noise share or impairment probability)")
        ax.set_ylabel(label)
    axs[0].legend(fontsize=7)
    fig.suptitle(f"Graded selection axes on held-out seeds ({chosen_id}); level 0 = CalibrationPolicy", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "chosen_graded_selection.png", dpi=120)
    plt.close(fig)
    return summary


# ----------------------------------------------------------------------------- commons / invasion
DEFAULT_CEILINGS = (0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5)
INVASION_CONDITIONS = {
    "half_half": {"founders": "half", "invader": None},
    "greedy_invades_restrained": {"founders": "restrained", "invader": "greedy"},
    "restrained_invades_greedy": {"founders": "greedy", "invader": "restrained"},
    "all_restrained": {"founders": "restrained", "invader": None},
    "all_greedy": {"founders": "greedy", "invader": None},
}


def trait_metrics(log: Mapping[str, object]) -> Dict[str, object]:
    """Per-type outcomes of a heritable-ceiling run.

    Type: greedy if ceiling > midpoint of the two type ceilings, else restrained. Offspring, lifespan and
    waste per completed life are computed over agents born at or after the invasion step (all agents when
    there is no invasion), so converted individuals do not mix types within one life.
    """
    t = log["trait"]
    cfg, ceilings, lineage = t["cfg"], t["ceilings"], log["lineage"]
    greedy = {int(u): ceilings[int(u)] > cfg["midpoint"] for u in lineage}
    offspring = {int(u): 0 for u in lineage}
    for r in lineage.values():
        if r["parent_uid"] is not None:
            offspring[int(r["parent_uid"])] += 1
    start = int(t["invaded_at"]) if t["invaded_at"] is not None else 0
    converted = set(int(u) for u in t["converted"])
    out: Dict[str, object] = {"invaded_at": t["invaded_at"], "n_converted": len(t["converted"])}
    for name, flag in (("greedy", True), ("restrained", False)):
        done = [int(u) for u, r in lineage.items() if r["death_step"] is not None
                and int(r["birth_step"]) >= start and greedy[int(u)] == flag and int(u) not in converted]
        out[f"{name}_n_completed"] = len(done)
        out[f"{name}_offspring_per_completed_life"] = float(np.mean([offspring[u] for u in done])) if done else float("nan")
        out[f"{name}_completed_lifespan"] = (float(np.mean([int(lineage[u]["death_step"]) - int(lineage[u]["birth_step"])
                                                            for u in done])) if done else float("nan"))
        out[f"{name}_waste_per_completed_life"] = (float(np.mean([t["waste_by_uid"].get(u, 0.0) for u in done]))
                                                   if done else float("nan"))
        out[f"{name}_starvation_share"] = (float(np.mean([lineage[u].get("death_cause") == "starvation" for u in done]))
                                           if done else float("nan"))
    g, r = out["greedy_offspring_per_completed_life"], out["restrained_offspring_per_completed_life"]
    out["relative_offspring_greedy_over_restrained"] = float(g / r) if (r and not np.isnan(r) and not np.isnan(g)) else float("nan")
    series = t["series"]
    alive_end = alive_uids_at(lineage, len(log["live_after"]))
    n_g = sum(greedy[u] for u in alive_end)
    n_r = len(alive_end) - n_g
    out["live_end"] = len(alive_end)
    out["greedy_frac_end"] = float(n_g / len(alive_end)) if alive_end else float("nan")
    out["mean_ceiling_end"] = float(np.mean([ceilings[u] for u in alive_end])) if alive_end else float("nan")
    out["outcome"] = ("pop_extinct" if not alive_end else "greedy_fixed" if n_r == 0 else
                      "restrained_fixed" if n_g == 0 else "coexist")
    first = next((row for row in series if t["invaded_at"] is None or row["step"] >= int(t["invaded_at"])), None)
    out["greedy_frac_start"] = float(first["greedy"] / first["live"]) if first and first["live"] else float("nan")
    return out


def commons_job(job):
    params, kind, label, policy_name, trait, seed, horizon = job
    env_config, episodes = build_env_config(params, horizon)
    log = simulate(env_config, episodes, policy_name, seed, horizon=horizon, trait=trait)
    row = {"kind": kind, "condition": label, "seed": seed}
    row.update(compute_metrics(log))
    series = []
    if trait is not None:
        row.update(trait_metrics(log))
        series = [{"condition": label, "seed": seed, **r} for r in log["trait"]["series"]]
    return row, series


def stage_commons(args, targets, out: Path) -> None:
    """Over-eating sweep (CalibrationPolicy forage ceiling) and heritable-ceiling invasion tests."""
    chosen_id, params = chosen_params(out)
    seeds = parse_seeds(args.heldout_seeds)
    ceilings = [float(c) for c in (args.ceilings or ",".join(map(str, DEFAULT_CEILINGS))).split(",")]
    trait_base = {"mutation_prob": args.mutation_prob, "mutation_step": args.mutation_step,
                  "invade_step": args.invade_step, "invader_frac": args.invader_frac}
    jobs = [(dict(params), "sweep", f"ceil{c}", f"calibration_ceil{c}", None, int(s), args.horizon)
            for c in ceilings for s in seeds]
    # Wasted food by impairment level (same seeds as the graded stage's held-out set). Level 0 is the
    # plain CalibrationPolicy and is shared by all axes.
    jobs += [(dict(params), "noise", f"{axis}@{lv}", f"{GRADED_AXES[axis]}{lv}" if lv > 0 else "calibration",
              None, int(s), args.horizon)
             for axis in GRADED_AXES for lv in EPSILON_LEVELS if lv > 0 or axis == "uniform_noise"
             for s in seeds]
    jobs += [(dict(params), "invasion", name, "calibration", dict(trait_base, **cond), int(s), args.horizon)
             for name, cond in INVASION_CONDITIONS.items() for s in seeds]
    if args.workers <= 1:
        results = [commons_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(commons_job, jobs, chunksize=1))
    rows = pd.DataFrame([r for r, _ in results])
    series = pd.DataFrame([x for _, ss in results for x in ss])
    pop_cols = ["extinct", "mean_live", "frac_steps_at_cap", "mean_completed_lifespan", "offspring_mean_completed",
                "max_generation", "food_energy_wasted", "wasted_frac_of_food_gain", "successful_forages",
                "mean_pairwise_distance"]

    def pop_summary(g):
        deaths = float(g.deaths.sum())
        return {"n_seeds": int(len(g)), **{f"mean_{c}": float(g[c].mean()) for c in pop_cols},
                "median_max_generation": float(g.max_generation.median()),
                "starvation_share_of_deaths": float(g.starvation_deaths.sum() / deaths) if deaths else float("nan")}

    sweep = rows[rows.kind == "sweep"].copy()
    sweep["ceiling"] = sweep.condition.str[4:].astype(float)
    sweep.to_csv(out / "commons_sweep_runs.csv", index=False)
    sweep_summary = pd.DataFrame([{"chosen_config_id": chosen_id, "ceiling": c, **pop_summary(g)}
                                  for c, g in sweep.groupby("ceiling")])
    sweep_summary.to_csv(out / "commons_sweep_summary.csv", index=False)

    noise = rows[rows.kind == "noise"].copy()
    noise["axis"] = noise.condition.str.split("@").str[0]
    noise["level"] = noise.condition.str.split("@").str[1].astype(float)
    noise.to_csv(out / "commons_waste_by_impairment_runs.csv", index=False)
    level0 = noise[noise.level == 0]
    waste_rows = []
    for axis in GRADED_AXES:
        for lv in EPSILON_LEVELS:
            g = level0 if lv == 0 else noise[(noise.axis == axis) & (noise.level == lv)]
            waste_rows.append({"chosen_config_id": chosen_id, "axis": axis, "level": lv, **pop_summary(g)})
    pd.DataFrame(waste_rows).to_csv(out / "commons_waste_by_impairment.csv", index=False)

    inv = rows[rows.kind == "invasion"].copy()
    inv.to_csv(out / "invasion_runs.csv", index=False)
    series.to_csv(out / "invasion_series.csv", index=False)
    summ = []
    for name, g in inv.groupby("condition", sort=False):
        counts = g.outcome.value_counts()
        cond = INVASION_CONDITIONS[name]
        rec = {"chosen_config_id": chosen_id, "condition": name, **pop_summary(g)}
        for o in ("greedy_fixed", "restrained_fixed", "coexist", "pop_extinct"):
            rec[f"runs_{o}"] = int(counts.get(o, 0))
        if cond["invader"]:
            inv_type = cond["invader"]
            rec["invader_type"] = inv_type
            rec["invader_present_end_runs"] = int(((g.greedy_frac_end > 0) if inv_type == "greedy"
                                                    else (g.greedy_frac_end < 1)).sum())
        rec["mean_n_converted"] = float(g.n_converted.mean())
        rec["mean_greedy_frac_start"] = float(g.greedy_frac_start.mean())
        rec["mean_greedy_frac_end"] = float(g.greedy_frac_end.mean())
        rec["median_greedy_frac_end"] = float(g.greedy_frac_end.median())
        rec["mean_ceiling_end"] = float(g.mean_ceiling_end.mean())
        for t in ("greedy", "restrained"):
            n = g[f"{t}_n_completed"]
            w = n.where(n > 0, 0)
            for metric in ("offspring_per_completed_life", "completed_lifespan", "waste_per_completed_life",
                           "starvation_share"):
                col = g[f"{t}_{metric}"]
                ok = col.notna() & (w > 0)
                rec[f"{t}_{metric}"] = float((col[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else float("nan")
            rec[f"{t}_completed_lives"] = int(n.sum())
        rel = g.relative_offspring_greedy_over_restrained.dropna()
        rec["runs_with_both_types_completed"] = int(len(rel))
        rec["median_relative_offspring_greedy_over_restrained"] = float(rel.median()) if len(rel) else float("nan")
        rec["runs_greedy_offspring_higher"] = int((rel > 1).sum())
        rec["pooled_relative_offspring_greedy_over_restrained"] = (
            rec["greedy_offspring_per_completed_life"] / rec["restrained_offspring_per_completed_life"]
            if rec["restrained_offspring_per_completed_life"] else float("nan"))
        summ.append(rec)
    pd.DataFrame(summ).to_csv(out / "invasion_summary.csv", index=False)

    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 4, figsize=(17, 3.6))
    for ax, col, label in zip(axs, ("mean_mean_completed_lifespan", "mean_mean_live", "starvation_share_of_deaths",
                                    "mean_food_energy_wasted"),
                              ("mean completed lifespan", "mean live population", "starvation share of deaths",
                               "food energy wasted per run")):
        ax.plot(sweep_summary.ceiling, sweep_summary[col], marker="o")
        ax.set_xlabel("CalibrationPolicy forage ceiling")
        ax.set_ylabel(label)
    fig.suptitle(f"Forage-ceiling sweep on held-out seeds ({chosen_id})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "commons_ceiling_sweep.png", dpi=120)
    plt.close(fig)
    if len(series):
        series["greedy_frac"] = series.greedy / series.live.where(series.live > 0)
        fig, axs = plt.subplots(1, 3, figsize=(15, 3.6), sharey=True)
        for ax, name in zip(axs, ("half_half", "greedy_invades_restrained", "restrained_invades_greedy")):
            sub = series[series.condition == name]
            for _, run in sub.groupby("seed"):
                ax.plot(run.step, run.greedy_frac, color="0.6", lw=0.7)
            m = sub.groupby("step").greedy_frac.mean()
            ax.plot(m.index, m.values, color="k", lw=2, label="mean")
            ax.set_title(name, fontsize=9)
            ax.set_xlabel("step")
        axs[0].set_ylabel("greedy fraction of live agents")
        fig.tight_layout()
        fig.savefig(out / "invasion_frequency.png", dpi=120)
        plt.close(fig)


# ----------------------------------------------------------------------------- follow-ups
def pearson_and_slope(pairs: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    """Pearson r and least-squares slope of child on parent; NaN when either side has no variance."""
    if len(pairs) < 2:
        return float("nan"), float("nan")
    a = np.array(pairs, dtype=float)
    x, y = a[:, 0], a[:, 1]
    if x.std() == 0 or y.std() == 0:
        return float("nan"), float("nan")
    return float(np.corrcoef(x, y)[0, 1]), float(np.polyfit(x, y, 1)[0])


def heredity_job(job):
    params, inherit, seed, horizon, trait_base = job
    env_config, episodes = build_env_config(params, horizon)
    log = simulate(env_config, episodes, "calibration", seed, horizon=horizon,
                   trait=dict(trait_base, founders="half", invader=None, inherit=inherit))
    pairs = log["trait"]["birth_pairs"]
    r, slope = pearson_and_slope(pairs)
    row = {"inherit": inherit, "seed": seed, "births": len(pairs), "r_parent_offspring": r, "slope": slope}
    row.update(trait_metrics(log))
    m = compute_metrics(log)
    row.update({k: m[k] for k in ("extinct", "mean_live", "mean_completed_lifespan", "max_generation")})
    return row, [{"inherit": inherit, "seed": seed, "parent": a, "child": b} for a, b in pairs]


def stage_followups(args, targets, out: Path) -> None:
    """(1) LLM surrogate vs RandomPolicy and CalibrationPolicy; (2) heredity positive/negative control;
    (3) targets for CalibrationPolicy at forage ceiling 1.2. Held-out seeds; no ecology changes."""
    chosen_id, params = chosen_params(out)
    seeds = parse_seeds(args.heldout_seeds)
    parts = set((args.followups or "surrogate,heredity,ceiling").split(","))
    if "teacherproxy" in parts:
        mix = [float(c) for c in (args.ceilings or ",".join(map(str, DEFAULT_CEILINGS))).split(",")]
        trait = {"founders": "mixture", "inherit": "mixture", "mixture": mix, "invader": None, "mutation_prob": 0.0}
        jobs = [(dict(params), "teacherproxy", "mixture", "calibration", trait, int(sd), args.horizon) for sd in seeds]
        if args.workers <= 1:
            res = [commons_job(j) for j in jobs]
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                res = list(pool.map(commons_job, jobs, chunksize=1))
        tp = pd.DataFrame([r for r, _ in res])
        tp.to_csv(out / "followup_teacher_proxy_runs.csv", index=False)
        deaths = float(tp.deaths.sum())
        pd.DataFrame([{"chosen_config_id": chosen_id, "policy": "calibration, ceiling ~ U{" + ",".join(map(str, mix)) + "} per agent",
                       "n_seeds": int(len(tp)), "extinction_rate": float(tp.extinct.mean()),
                       "frac_steps_at_cap": float(tp.frac_steps_at_cap.mean()),
                       "mean_live": float(tp.mean_live.mean()),
                       "births_per_1000_steps": float(tp.births_per_1000_steps.mean()),
                       "median_max_generation": float(tp.max_generation.median()),
                       "mean_completed_lifespan": float(tp.mean_completed_lifespan.mean()),
                       "starvation_share_of_deaths": float(tp.starvation_deaths.sum() / deaths) if deaths else float("nan"),
                       "mean_ceiling_end": float(tp.mean_ceiling_end.mean())}]).to_csv(
            out / "followup_teacher_proxy_summary.csv", index=False)
    t = dict(DEFAULT_TARGETS, **targets)
    if parts & {"surrogate", "ceiling"}:
        policies = ["calibration", "random"]
        if "surrogate" in parts:
            policies += list(SURROGATES)
        if "ceiling" in parts:
            policies += ["calibration_ceil1.2", "homeostatic"]
        runs = run_jobs([(chosen_id, dict(params), pol, int(sd), args.horizon) for pol in policies for sd in seeds],
                        args.workers)
        runs.to_csv(out / "followup_runs.csv", index=False)
        summ = []
        for pol, g in runs.groupby("policy", sort=False):
            deaths = float(g.deaths.sum())
            summ.append({"chosen_config_id": chosen_id, "policy": pol, "n_seeds": int(len(g)),
                         "extinction_rate": float(g.extinct.mean()), "median_survival_steps": float(g.survival_steps.median()),
                         "mean_survival_steps": float(g.survival_steps.mean()),
                         "median_max_generation": float(g.max_generation.median()),
                         "mean_live": float(g.mean_live.mean()), "mean_completed_lifespan": float(g.mean_completed_lifespan.mean()),
                         "births_per_1000_steps": float(g.births_per_1000_steps.mean()),
                         "starvation_share_of_deaths": float(g.starvation_deaths.sum() / deaths) if deaths else float("nan"),
                         "food_wasted_per_run": float(g.food_energy_wasted.mean())})
        pd.DataFrame(summ).to_csv(out / "followup_policy_summary.csv", index=False)
        if "ceiling" in parts:
            rows = []
            for label, cal_policy in (("ceiling_1.5_default", "calibration"), ("ceiling_1.2", "calibration_ceil1.2")):
                sub = runs[runs.policy.isin([cal_policy, "random", "homeostatic"])].copy()
                sub.loc[sub.policy == cal_policy, "policy"] = "calibration"
                sub["config_id"] = f"{chosen_id}_{label}"
                rows.append(aggregate(sub, t))
            pd.concat(rows).to_csv(out / "followup_ceiling_targets.csv", index=False)
    if "heredity" in parts:
        trait_base = {"mutation_prob": args.mutation_prob, "mutation_step": args.mutation_step}
        jobs = [(dict(params), inh, int(sd), args.horizon, trait_base) for inh in ("parent", "random") for sd in seeds]
        if args.workers <= 1:
            res = [heredity_job(j) for j in jobs]
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                res = list(pool.map(heredity_job, jobs, chunksize=1))
        hr = pd.DataFrame([r for r, _ in res])
        pairs = pd.DataFrame([x for _, xs in res for x in xs])
        hr.to_csv(out / "heredity_runs.csv", index=False)
        pairs.to_csv(out / "heredity_pairs.csv", index=False)
        summ = []
        for inh, g in hr.groupby("inherit", sort=False):
            pp = pairs[pairs.inherit == inh]
            r_pool, slope_pool = pearson_and_slope(list(zip(pp.parent, pp.child)))
            ok = g.r_parent_offspring.dropna()
            summ.append({"chosen_config_id": chosen_id, "inherit": inh, "n_seeds": int(len(g)),
                         "births_total": int(len(pp)), "pooled_r": r_pool, "pooled_slope": slope_pool,
                         "runs_with_defined_r": int(len(ok)),
                         "median_run_r": float(ok.median()) if len(ok) else float("nan"),
                         "min_run_r": float(ok.min()) if len(ok) else float("nan"),
                         "max_run_r": float(ok.max()) if len(ok) else float("nan"),
                         "frac_children_same_as_parent": float((pp.parent == pp.child).mean()),
                         "runs_greedy_fixed": int((g.outcome == "greedy_fixed").sum()),
                         "runs_restrained_fixed": int((g.outcome == "restrained_fixed").sum()),
                         "runs_coexist": int((g.outcome == "coexist").sum()),
                         "mean_greedy_frac_end": float(g.greedy_frac_end.mean()),
                         "mutation_prob": args.mutation_prob, "mutation_step": args.mutation_step})
        pd.DataFrame(summ).to_csv(out / "heredity_summary.csv", index=False)


# ----------------------------------------------------------------------------- outputs
def timeseries_for_chosen(args, out: Path) -> None:
    chosen_id, params = chosen_params(out)
    env_config, episodes = build_env_config(params, args.horizon)
    seeds = parse_seeds(args.heldout_seeds)
    pop_rows, div_rows = [], []
    fractions = np.linspace(0.05, 1.0, 20)
    for policy in ("calibration", "random", "homeostatic"):
        run_name = args.competent_policy if policy == "calibration" else policy
        for seed in seeds:
            log = simulate(env_config, episodes, run_name, seed, horizon=args.horizon)
            live = np.zeros(args.horizon)
            live[: len(log["live_after"])] = log["live_after"]
            for step in range(0, args.horizon, 10):
                pop_rows.append({"policy": policy, "seed": seed, "step": step + 1, "live": live[step]})
            for frac in fractions:
                steps = int(round(frac * args.horizon))
                div_rows.append({"policy": policy, "seed": seed, "step": steps,
                                 "lineages_alive": lineages_alive_at(log["lineage"], steps),
                                 "depth3_lineages_alive": depth_lineages_at(log["lineage"], steps, 3)})
    pd.DataFrame(pop_rows).to_csv(out / "chosen_population_timeseries.csv", index=False)
    pd.DataFrame(div_rows).to_csv(out / "chosen_lineage_diversity.csv", index=False)
    make_plots(out, int(env_config["max_population"]), chosen_id)
    turnover_diagnostics(args, out)


def turnover_diagnostics(args, out: Path) -> pd.DataFrame:
    """Founder persistence and lifespans for the chosen config (CalibrationPolicy, held-out seeds)."""
    _, params = chosen_params(out)
    env_config, episodes = build_env_config(params, args.horizon)
    rows = []
    for seed in parse_seeds(args.heldout_seeds):
        log = simulate(env_config, episodes, args.competent_policy, seed, horizon=args.horizon)
        lineage = log["lineage"]
        founders = [r for r in lineage.values() if r["generation"] == 0]
        dead_life = [r["death_step"] - r["birth_step"] for r in lineage.values() if r["death_step"] is not None]
        alive_end = [r for r in lineage.values() if r["death_step"] is None]
        rows.append({
            "seed": seed,
            "founders_alive_end": sum(r["death_step"] is None for r in founders),
            "founder_last_death": max((r["death_step"] or args.horizon) for r in founders),
            "agents_ever": len(lineage),
            "deaths": len(dead_life),
            "aged_deaths": sum(1 for r in lineage.values() if r.get("death_cause") == "age"),
            "median_lifespan_dead": float(np.median(dead_life)) if dead_life else float("nan"),
            "alive_end": len(alive_end),
            "min_gen_alive_end": min(r["generation"] for r in alive_end) if alive_end else -1,
            "max_gen": max(r["generation"] for r in lineage.values()),
        })
    table = pd.DataFrame(rows)
    table.to_csv(out / "chosen_turnover_diagnostics.csv", index=False)
    return table


def make_plots(out: Path, max_pop: int, chosen_id: str) -> None:
    import matplotlib.pyplot as plt

    colors = {"calibration": "#1f77b4", "random": "#d62728", "homeostatic": "#7f7f7f"}
    styles = {"calibration": dict(lw=2.5, ls="-", zorder=3), "random": dict(lw=1.5, ls="-", zorder=2),
              "homeostatic": dict(lw=1.5, ls="--", zorder=4)}
    pop = pd.read_csv(out / "chosen_population_timeseries.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    for policy, group in pop.groupby("policy"):
        stats = group.groupby("step").live.quantile([0.25, 0.5, 0.75]).unstack()
        ax.plot(stats.index, stats[0.5], label=f"{policy} (median)", color=colors[policy], **styles[policy])
        ax.fill_between(stats.index, stats[0.25], stats[0.75], alpha=0.2, color=colors[policy])
    ax.axhline(max_pop, ls="--", color="k", lw=0.8, label="max_population")
    ax.set_xlabel("global step")
    ax.set_ylabel("live agents")
    ax.set_title(f"Population over time, held-out seeds ({chosen_id}); band = IQR")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "chosen_population_over_time.png", dpi=120)
    plt.close(fig)

    div = pd.read_csv(out / "chosen_lineage_diversity.csv")
    panels = [("lineages_alive", "founder lineages with a living member")]
    if "depth3_lineages_alive" in div:
        panels.append(("depth3_lineages_alive", "distinct living lineages at ancestor depth 3"))
    fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 4), squeeze=False)
    for ax, (column, label) in zip(axes[0], panels):
        for policy, group in div.groupby("policy"):
            stats = group.groupby("step")[column].quantile([0.25, 0.5, 0.75]).unstack()
            ax.plot(stats.index, stats[0.5], marker="o", ms=3, label=f"{policy} (median)", color=colors[policy],
                    **styles[policy])
            ax.fill_between(stats.index, stats[0.25], stats[0.75], alpha=0.2, color=colors[policy])
        ax.set_xlabel("global step")
        ax.set_ylabel(label)
        ax.set_title(f"{label}\nheld-out seeds ({chosen_id}); band = IQR", fontsize=10)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "chosen_lineage_diversity.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for policy, group in pop.groupby("policy"):
        alive = group.assign(alive=group.live > 0).groupby("step").alive.mean()
        ax.step(alive.index, alive.values, where="post", label=policy, color=colors[policy], **styles[policy])
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("global step")
    ax.set_ylabel("fraction of seeds not extinct")
    ax.set_title(f"Selection gap: survival by policy, held-out seeds ({chosen_id})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "chosen_selection_gap.png", dpi=120)
    plt.close(fig)


def write_calibrated_config(args, out: Path, path: Path) -> None:
    chosen_id, params = chosen_params(out)
    env_config, episodes = build_env_config(params, args.horizon)
    config = {
        "_comment": (
            "Viability World II calibrated baseline (scripted calibration only; see docs/V2_CALIBRATION_MEMO.md). "
            f"Chosen candidate {chosen_id} from analysis/calibrate_v2_ecology.py. Calibrated against "
            f"{'the BC-teacher proxy (CalibrationPolicy, per-agent forage ceiling ~ U{0.8..1.5})' if args.competent_policy == 'teacherproxy' else 'CalibrationPolicy'}"
            ", RandomPolicy and HomeostaticPolicy; LLM agents may need retuning."
        ),
        "seed": 0,
        "output_dir": "runs/v2_1/calibrated_baseline",
        "env": env_config,
        "harness": {
            "memory_length": 8,
            "memory_inheritance": "copy_parent",
            "genome": {"dim": 8, "init_scale": 1.0, "sigma": 0.05},
            "render": {"include_rules": True},
        },
        "policy": {"name": "calibration", "kwargs": {}},
        "run": {"episodes": episodes},
        "calibration": {"horizon_steps": args.horizon, "candidate_id": chosen_id, "params": params,
                        "competent_policy": args.competent_policy},
    }
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=["search", "heldout", "sensitivity", "outputs", "graded", "commons", "followups", "all"],
                        default="all")
    parser.add_argument("--space", choices=["round1", "round2"], default="round1",
                        help="round2 adds num_agents (4-8), max_age (>= 3 * birth_cooldown) and caps 8-24")
    parser.add_argument("--competent-policy", choices=["calibration", "teacherproxy"], default="calibration",
                        help="policy that the targets T1-T6 are measured on (round 3: teacherproxy)")
    parser.add_argument("--reference-configs", default="",
                        help="comma-separated csv:config_id entries evaluated on held-out seeds but never chosen")
    parser.add_argument("--search-seeds", default="0-9")
    parser.add_argument("--heldout-seeds", default="1000-1019")
    parser.add_argument("--horizon", type=int, default=2000, help="global steps per lineage run")
    parser.add_argument("--n-coarse", type=int, default=120)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--n-refine-per", type=int, default=12)
    parser.add_argument("--search-rng", type=int, default=0)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1)))
    parser.add_argument("--output-dir", default="analysis/calibration_v2")
    parser.add_argument("--config-out", default="configs/v2_1_calibrated_baseline.yaml")
    parser.add_argument("--targets-json", default=None, help="JSON object overriding DEFAULT_TARGETS")
    parser.add_argument("--space-json", default=None,
                        help='JSON overriding SEARCH_SPACE entries, e.g. {"max_population": [[14, 16, 20], null, "choice"]}')
    parser.add_argument("--tag", default="", help="prefix for search output files and config ids")
    parser.add_argument("--followups", default=None, help="comma-separated subset of surrogate,heredity,ceiling,teacherproxy")
    parser.add_argument("--ceilings", default=None, help="comma-separated forage ceilings for the commons sweep")
    parser.add_argument("--mutation-prob", type=float, default=TRAIT_DEFAULTS["mutation_prob"])
    parser.add_argument("--mutation-step", type=float, default=TRAIT_DEFAULTS["mutation_step"])
    parser.add_argument("--invade-step", type=int, default=TRAIT_DEFAULTS["invade_step"])
    parser.add_argument("--invader-frac", type=float, default=TRAIT_DEFAULTS["invader_frac"])
    parser.add_argument("--graded-axes", default=None,
                        help="comma-separated subset of GRADED_AXES for the graded stage (default: all)")
    parser.add_argument("--candidate-files", default="refine_configs.csv",
                        help="comma-separated refine CSVs pooled for held-out top-3 selection")
    args = parser.parse_args(argv)

    if args.space == "round2":
        SEARCH_SPACE.update(ROUND2_SPACE)
    if args.space_json:
        for key, (low, high, kind) in json.loads(args.space_json).items():
            SEARCH_SPACE[key] = (tuple(low) if kind == "choice" else low, high, kind)
    targets = dict(DEFAULT_TARGETS)
    if args.targets_json:
        targets.update(json.loads(args.targets_json))
    out = Path(args.output_dir)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    timings = {}
    if (out / "timings.json").exists():
        timings = json.loads((out / "timings.json").read_text())
    stages = ["search", "heldout", "sensitivity", "outputs", "graded"] if args.stage == "all" else [args.stage]
    for stage in stages:
        start = time.time()
        if stage == "search":
            stage_search(args, targets, out)
        elif stage == "heldout":
            stage_heldout(args, targets, out)
        elif stage == "sensitivity":
            stage_sensitivity(args, targets, out)
        elif stage == "graded":
            stage_graded(args, targets, out)
        elif stage == "commons":
            stage_commons(args, targets, out)
        elif stage == "followups":
            stage_followups(args, targets, out)
        elif stage == "outputs":
            timeseries_for_chosen(args, out)
            config_out = Path(args.config_out)
            write_calibrated_config(args, out, config_out if config_out.is_absolute() else PROJECT_ROOT / config_out)
        timings[f"{args.tag}{stage}"] = {"wall_clock_seconds": round(time.time() - start, 1), "workers": args.workers}
        print(f"[{args.tag}{stage}] {timings[args.tag + stage]['wall_clock_seconds']} s", flush=True)
    (out / "timings.json").write_text(json.dumps(timings, indent=1), encoding="utf-8")
    (out / f"{args.tag}{args.stage}_run_args.json").write_text(json.dumps({**vars(args), "targets": targets}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
