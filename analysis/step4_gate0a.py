"""Step 4, gate 0a: does information a parent could give help its child? (CPU, scripted agents)

Design and pass rule: ``docs/V2_PARENT_CHILD_MEDIA.md``. The loop reproduces
``calibrate_v2_ecology.simulate("teacherproxy")`` exactly when no child gets a message (same RNG streams;
tested in ``tests/test_step4_gate0a.py``). Messages never change the environment, only what a child knows.

A message is a list over grid cells: the global step from which the cell is believed to hold food, or ``INF``
if the cell is not believed to be a food site.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

from calibrate_v2_ecology import TEACHER_CEILINGS  # noqa: E402
from envs.viability_world_v2 import ViabilityWorldV2  # noqa: E402

INF = float("inf")
FORAGE, WAIT, REPRODUCE = 4, 6, 7
SIGNAL_PROB = 0.02
DONOR_WINDOW = 50
NOTE_STEPS = 8
RUN_TYPES = {
    "R1": ("none", "wrong", "oracle"),
    "R2": ("none", "own", "shuffled_rel", "shuffled_abs"),
    "R3": ("none", "oracle8", "live"),
    "baseline": ("none",),
    "A3": ("none", "own", "shuffled_rel"),
}
CONFIGS = {"c134": "configs/v2_1r3_calibrated_teacher.yaml", "c044": "configs/v2_2_llm_lora_smoke_c044.yaml"}


class QuietWorld(ViabilityWorldV2):
    """Same dynamics; skips building the numeric observations, which scripted agents do not use."""

    def get_observations(self):
        return np.zeros((0,), dtype=np.float32)


def load_env_config(world: str) -> Dict[str, object]:
    return dict(json.loads((ROOT / CONFIGS[world]).read_text())["env"])


class Geometry:
    """For each cell: the cells in its window, sorted as the teacher ranks visible food (distance, row, column)."""

    def __init__(self, size: int, radius: int) -> None:
        self.size, self.radius = size, radius
        n = size * size
        self.window: List[List[Tuple[int, int, int, int]]] = []
        self.all: List[List[Tuple[int, int, int]]] = []
        for c in range(n):
            x, y = divmod(c, size)
            rows, every = [], []
            for d in range(n):
                dx, dy = d // size - x, d % size - y
                dist = abs(dx) + abs(dy)
                every.append((dist, dx, dy))
                if max(abs(dx), abs(dy)) <= radius:
                    rows.append((dist, dx, dy, d))
            self.window.append(sorted(rows))
            self.all.append(every)


def direction(dx: int, dy: int) -> int:
    if abs(dx) >= abs(dy) and dx != 0:
        return 2 if dx > 0 else 0
    if dy != 0:
        return 1 if dy > 0 else 3
    return WAIT


def choose(cell: int, energy: float, ceiling: float, may_reproduce: bool, food: Sequence[bool], geo: Geometry,
           now: int, known: Optional[Sequence[float]] = None, seen: Optional[Sequence[bool]] = None,
           only_when_blind: bool = False, heading: int = 0) -> int:
    """Teacher rule (``CalibrationPolicy``) when ``known`` is None; otherwise believed sites are extra targets.

    ``seen`` (planner only): with no target, go to the nearest cell not seen yet.
    ``only_when_blind``: use believed sites only when no food is in view. ``heading``: the move with no target at
    all (0 = north, the teacher's rule).
    """
    if may_reproduce:
        return REPRODUCE
    if energy > ceiling:
        return WAIT
    if food[cell]:
        return FORAGE
    best = None
    for dist, dx, dy, d in geo.window[cell]:
        if food[d]:
            best = (dist, dist, dx, dy)
            break
    if known is not None and not (only_when_blind and best is not None):
        dists = geo.all[cell]
        for d, avail in enumerate(known):
            if avail != INF:
                dist, dx, dy = dists[d]
                wait = avail - now
                cand = (dist if dist >= wait else wait, dist, dx, dy)
                if best is None or cand < best:
                    best = cand
    if best is not None:
        return direction(best[2], best[3])
    if seen is not None:
        unseen = [geo.all[cell][d] for d, s in enumerate(seen) if not s]
        if unseen:
            _, dx, dy = min(unseen)
            return direction(dx, dy)
    return heading  # the teacher's rule with no food in view: all moves tie, the first one (north) wins


def measured_action(table: Mapping[str, object], cell: int, energy: float, may_reproduce: bool, food: Sequence[bool],
                    geo: Geometry, now: int, known: Optional[Sequence[float]], follow: float,
                    action_rng: np.random.RandomState, follow_rng: np.random.RandomState) -> int:
    """Act as the LLM genomes were measured to act: forage/wait/signal rates by food on own cell and energy bin,
    reproduce at a fixed rate when legal, and a uniform move direction. With a message, no food underfoot and a
    would-be move (or useless forage), go to (or wait at) the cheapest told cell with probability ``follow``."""
    if may_reproduce and action_rng.random_sample() < table["reproduce"]:
        return REPRODUCE
    cdf = table["cdf"][int(food[cell])][int(np.searchsorted(table["bins"], energy, side="right"))]
    action = int(np.searchsorted(cdf, action_rng.random_sample(), side="right"))
    if action <= 3:
        action = int(action_rng.randint(4))
    if known is not None and not food[cell] and action in (0, 1, 2, 3, FORAGE) and follow_rng.random_sample() < follow:
        best = min(((max(geo.all[cell][d][0], avail - now),) + geo.all[cell][d] for d, avail in enumerate(known)
                    if avail != INF), default=None)
        if best is not None:
            return direction(best[2], best[3])
    return action


def look(known: List[float], cell: int, food: Sequence[bool], geo: Geometry, now: int, regrow: int,
         learn: bool) -> None:
    """Update beliefs from the window. ``learn``: also add newly seen food sites (else only correct known ones)."""
    for _, _, _, d in geo.window[cell]:
        if food[d]:
            if learn or known[d] != INF:
                known[d] = now
        elif known[d] <= now:  # believed to hold food, but empty: eaten since
            known[d] = now + regrow


def truth(env: ViabilityWorldV2) -> List[float]:
    now = env.global_step
    active, timer = env.food_active.ravel(), env.food_timer.ravel()
    return [now if a else (now + int(t) if t > 0 else INF) for a, t in zip(active, timer)]


def shift(message: Sequence[float], size: int, dx: int, dy: int, dt: int) -> List[float]:
    out = [INF] * (size * size)
    for c, avail in enumerate(message):
        if avail != INF:
            x, y = c // size + dx, c % size + dy
            if 0 <= x < size and 0 <= y < size:
                out[x * size + y] = avail + dt
    return out


def write_note(cell: int, food: Sequence[bool], known: Sequence[float], now: int, geo: Geometry, source: str,
               accuracy: float, rng: np.random.RandomState) -> Optional[int]:
    """The cell a parent standing on ``cell`` names: its nearest listed food, or (1 - ``accuracy``) a random other cell of
    its view without food. None if its list is empty. ``source``: "view" or "episode" (see the design document)."""
    if source == "view":
        listed = [d for _, _, _, d in geo.window[cell] if food[d] and d != cell]
    elif source == "episode":
        listed = sorted((d for d, avail in enumerate(known) if avail <= now and d != cell), key=lambda d: geo.all[cell][d])
    else:
        raise ValueError(source)
    wrong = [d for _, _, _, d in geo.window[cell] if not food[d] and d != cell]
    slip, pick = rng.random_sample(), rng.random_sample()  # always two draws, so arms and settings stay comparable
    if not listed:
        return None
    return wrong[int(pick * len(wrong))] if slip >= accuracy and wrong else listed[0]


def moved_place(place: int, size: int, from_cell: int, to_cell: int) -> Optional[int]:
    """The place with the same offset from ``to_cell``. None if that is outside the world."""
    x = place // size - from_cell // size + to_cell // size
    y = place % size - from_cell % size + to_cell % size
    return x * size + y if 0 <= x < size and 0 <= y < size else None


def run(env_config: Mapping[str, object], arms: Sequence[str], seed: int, horizon: int = 2000,
        planner: bool = False, only_when_blind: bool = False, wander: bool = False,
        measured: Optional[Mapping[str, object]] = None, follow: float = 1.0, note_steps: Optional[int] = None,
        parent_sight: str = "window", scope: str = "all", literal: bool = False,
        text_note: Optional[Mapping[str, object]] = None) -> Dict[str, object]:
    """One lineage run. Returns per-child rows and the lineage table.

    Exploratory options, off in the pre-registered runs: ``only_when_blind`` (see :func:`choose`); ``wander``: every
    agent with no target walks in a random direction until it meets the edge, instead of always going north;
    ``measured``: every agent draws actions from this table of LLM probabilities (see :func:`measured_action`) and a
    child acts on its message with probability ``follow`` per step; ``note_steps``: messages are forgotten after this
    many steps; ``parent_sight`` "cell": parents know only the cells they stood on; ``scope`` "unseen" / "seen": the
    message keeps only cells outside / inside the child's own window at birth; ``literal``: the child reads "2 cells
    north" from wherever it stands now, as an agent that is not told its position must, and never corrects the message;
    ``text_note`` (``source``, ``accuracy``, ``once``): messages are single places that a parent writes after each birth
    (see :func:`write_note`), with directions kept up to date and no word on whether food is there; ``once``: the note ends
    when the child first reaches the place.
    """
    env = QuietWorld(seed=seed, **dict(env_config))
    env.reset(seed=seed)
    size, n_cells = env.grid_size, env.grid_size ** 2
    geo = Geometry(size, env.obs_radius)
    regrow = int(np.ceil(env.regen_base))
    action_rng = np.random.RandomState([seed, 1])
    assign_rng, redraw_rng = np.random.RandomState([seed, 6]), np.random.RandomState([seed, 7])
    arm_rng, wrong_rng = np.random.RandomState([seed, 11]), np.random.RandomState([seed, 12])
    wander_rng, follow_rng = np.random.RandomState([seed, 13]), np.random.RandomState([seed, 14])
    own_cell = Geometry(size, 0)
    note_rng = np.random.RandomState([seed, 15])
    place: Dict[int, int] = {}  # text notes: the cell each child's note names
    headings: Dict[int, int] = {}

    # The policy puts 1 - SIGNAL_PROB on its action and the rest uniformly on the signals.
    cdfs = []
    for a in range(8):
        p = np.zeros(env.action_space_n)
        p[a] = 1.0 - SIGNAL_PROB
        p[env.signal_offset:env.signal_offset + env.num_symbols] += SIGNAL_PROB / env.num_symbols
        c = (p / p.sum()).cumsum()
        cdfs.append(c / c[-1])

    ceilings = {uid: float(TEACHER_CEILINGS[assign_rng.randint(len(TEACHER_CEILINGS))]) for uid in sorted(env.lineage)}
    family = {uid: uid for uid in env.lineage}
    own: Dict[int, List[float]] = {uid: [INF] * n_cells for uid in env.lineage}  # what each agent has seen itself
    seen: Dict[int, List[bool]] = {uid: [False] * n_cells for uid in env.lineage}
    told: Dict[int, List[float]] = {}  # message beliefs of each child that got one
    children: Dict[int, Dict[str, object]] = {}
    recent: List[Dict[str, object]] = []  # births of this episode, with what their parent knew
    steps = 0
    episodes = max(1, int(np.ceil(horizon / env.max_steps)))
    for episode in range(episodes):
        if episode > 0:
            env.start_next_episode()  # new food layout: everything known about the old one is void
            for table in (own, told):
                for uid in table:
                    table[uid] = [INF] * n_cells
            for uid in seen:
                seen[uid] = [False] * n_cells
            recent, place = [], {}
        done = False
        while not done and steps < horizon:
            live = env.live_slots()
            if not live:
                break
            now = env.global_step
            food = env.food_active.ravel().tolist()
            actual = truth(env) if "live" in arms else None
            actions = np.full(env.num_agents, WAIT, dtype=int)
            before = {}
            for slot in live:
                agent = env.agents[slot]
                uid, cell = agent.uid, agent.position[0] * size + agent.position[1]
                before[slot] = uid
                look(own[uid], cell, food, own_cell if parent_sight == "cell" else geo, now, regrow, learn=True)
                for _, _, _, d in geo.window[cell]:
                    seen[uid][d] = True
                row = children.get(uid)
                age = now - row["birth_step"] - 1 if row else None  # 0 at the child's first decision
                known = None
                if row is not None and uid in told:
                    if row["arm"] == "live":
                        told[uid] = actual
                    elif age >= (NOTE_STEPS if row["arm"] == "oracle8" else note_steps or INF):
                        told[uid] = [INF] * n_cells
                    elif not literal:
                        look(told[uid], cell, food, own_cell if measured else geo, now, regrow, learn=False)
                    known = told[uid]
                    if literal:
                        known = shift(known, size, cell // size - row["born_cell"] // size,
                                      cell % size - row["born_cell"] % size, 0)
                if uid in place:
                    if cell == place[uid]:
                        row["reached"] = min(row["reached"], age) if row["reached"] >= 0 else age
                        if text_note.get("once"):
                            del place[uid]
                    else:
                        known = [INF] * n_cells
                        known[place[uid]] = now
                if planner:
                    # what an agent has seen itself overrides a message about the same cell
                    known = own[uid] if known is None else [o if o != INF else k for o, k in zip(own[uid], known)]
                if row is not None and age < 50:
                    row["steps50"] += 1
                    row["blind50"] += not any(food[d] for _, _, _, d in geo.window[cell])
                if measured is not None:
                    actions[slot] = measured_action(measured, cell, agent.energy, env.reproduce_eligible(slot), food,
                                                    geo, now, known, follow, action_rng, follow_rng)
                    continue
                heading = 0
                if wander:
                    x, y = agent.position
                    open_moves = [a for a, ok in enumerate((x > 0, y < size - 1, x < size - 1, y > 0)) if ok]
                    if headings.get(uid) not in open_moves:
                        headings[uid] = open_moves[wander_rng.randint(len(open_moves))]
                    heading = headings[uid]
                action = choose(cell, agent.energy, ceilings[uid], env.reproduce_eligible(slot), food, geo, now,
                                known, seen[uid] if planner else None, only_when_blind, heading)
                if row is not None and age < 50:
                    row["idle50"] += action == WAIT and agent.energy <= ceilings[uid]
                    row["near50"] += sum(1 for s2 in live if s2 != slot and max(
                        abs(env.agents[s2].position[0] - agent.position[0]),
                        abs(env.agents[s2].position[1] - agent.position[1])) <= 1)
                    row["away20"] = max(row["away20"], geo.all[row["born_cell"]][cell][0]) if age < 20 else row["away20"]
                actions[slot] = int(cdfs[action].searchsorted(action_rng.random_sample(), side="right"))
            energy_food = {}
            eaten = env.food_active.copy()
            for slot in live:  # who eats: slot order, first forager on a cell (as the environment resolves it)
                if actions[slot] == FORAGE and eaten[env.agents[slot].position]:
                    eaten[env.agents[slot].position] = False
                    energy_food[before[slot]] = 1
            _, _, done, info = env.step(actions)
            if len(energy_food) != int(info["successful_forages"]):
                raise RuntimeError("forage bookkeeping disagrees with the environment")
            for uid in energy_food:
                row = children.get(uid)
                if row is not None and now - row["birth_step"] - 1 < 50:
                    row["food50"] += 1
            for event in info["births"]:
                uid, parent = int(event["child_uid"]), int(event["parent_uid"])
                ceilings[uid] = float(TEACHER_CEILINGS[redraw_rng.randint(len(TEACHER_CEILINGS))])
                family[uid] = family[parent]
                cell = event["position"][0] * size + event["position"][1]
                born = int(event["global_step"])
                donors = [b for b in recent if b["parent"] != parent and born - b["step"] <= DONOR_WINDOW]
                donor = donors[-1] if donors else None
                arm = arms[arm_rng.randint(len(arms))] if len(arms) > 1 else arms[0]
                t = env.global_step
                message = None
                if arm in ("oracle", "oracle8", "live"):
                    message = truth(env)
                elif arm == "wrong":
                    message = [truth(env)[i] for i in wrong_rng.permutation(n_cells)]
                elif arm == "own":
                    message = list(own[parent])
                elif arm == "shuffled_abs" and donor:
                    message = list(donor["known"])
                elif arm == "shuffled_rel" and donor:
                    message = shift(donor["known"], size, cell // size - donor["cell"] // size,
                                    cell % size - donor["cell"] % size, t - donor["now"])
                named = given = None
                if text_note is not None:
                    message = None
                    slot_of = {env.agents[s].uid: s for s in env.live_slots()}
                    pos = env.agents[slot_of[parent]].position if parent in slot_of else event["position"]
                    p_cell = pos[0] * size + pos[1]
                    named = write_note(p_cell, env.food_active.ravel().tolist(), own[parent], t, geo,
                                       str(text_note["source"]), float(text_note["accuracy"]), note_rng)
                    fits = [(b, moved_place(b["named"], size, b["p_cell"], p_cell)) for b in donors if b["named"] is not None]
                    fits = [q for _, q in fits if q is not None and q != p_cell]
                    given = {"own": named, "shuffled_rel": fits[-1] if fits else None}.get(arm)
                    donor = donor if fits else None
                    if given is not None:
                        place[uid] = given
                window = {d for _, _, _, d in geo.window[cell]}
                if message is not None:
                    if scope != "all":
                        message = [a if (d in window) == (scope == "seen") else INF for d, a in enumerate(message)]
                    told[uid] = message
                own[uid], seen[uid] = [INF] * n_cells, [False] * n_cells
                real = truth(env)
                children[uid] = {
                    "seed": seed, "uid": uid, "parent": parent, "family": family[uid], "arm": arm, "birth_step": born,
                    "episode_left": int(env.max_steps - event["step"] - 1), "has_donor": donor is not None,
                    "donor_other_family": bool(donor and donor["family"] != family[uid]),
                    "cells_seen": len(window),
                    "food_seen": sum(1 for d in window if real[d] <= t),
                    "food_unseen": sum(1 for d in range(n_cells) if d not in window and real[d] <= t),
                    "parent_knows_unseen": sum(1 for d in range(n_cells) if d not in window and own[parent][d] != INF),
                    "sites_unseen": sum(1 for d in range(n_cells) if d not in window and real[d] != INF),
                    "steps50": 0, "blind50": 0, "food50": 0, "idle50": 0, "near50": 0, "away20": 0, "born_cell": cell,
                    "has_note": named is not None, "note_true": named is not None and real[named] <= t, "reached": -1,
                    "note_given": given is not None,
                }
                recent.append({"parent": parent, "family": family[uid], "step": born, "now": t, "cell": cell,
                               "known": list(own[parent]), "named": named, "p_cell": p_cell if text_note is not None else None})
            steps += 1
        if not env.live_slots() or steps >= horizon:
            break
    offspring: Dict[int, int] = {}
    for rec in env.lineage.values():
        if rec["parent_uid"] is not None:
            offspring[int(rec["parent_uid"])] = offspring.get(int(rec["parent_uid"]), 0) + 1
    for uid, row in children.items():
        rec = env.lineage[uid]
        row["death_step"] = -1 if rec["death_step"] is None else int(rec["death_step"])
        row["death_cause"] = rec["death_cause"] or ""
        row["offspring"] = offspring.get(uid, 0)
    return {"children": list(children.values()), "lineage": env.lineage, "steps": steps,
            "extinct": not env.live_slots(), "max_age": env.max_age, "horizon": horizon}


def job(args) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """(world, run type, seed, planner, env overrides[, run options]) -> (child rows, run row)."""
    world, run_type, seed, planner, overrides = args[:5]
    options = dict(args[5]) if len(args) > 5 else {}
    config = load_env_config(world)
    config.update(overrides or {})
    out = run(config, RUN_TYPES[run_type], seed, planner=planner, **options)
    tag = {"world": world, "run_type": run_type, "policy": "planner" if planner else "llm_like",
           **{f"env_{k}": v for k, v in (overrides or {}).items()}, **options}
    rows = [{**tag, **r} for r in out["children"]]
    live = np.zeros(out["steps"])
    for rec in out["lineage"].values():
        end = out["steps"] if rec["death_step"] is None else int(rec["death_step"]) + 1
        live[int(rec["birth_step"]) + (rec["parent_uid"] is not None): end] += 1
    return rows, {**tag, "seed": seed, "births": len(rows), "extinct": out["extinct"], "steps": out["steps"],
                  "mean_live": float(live.mean()), "max_age": out["max_age"], "horizon": out["horizon"]}
