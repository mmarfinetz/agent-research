"""Deterministic text renderer: agent view + memory -> LLM prompt.

The prompt states the world's rules (costs, death, what each action does) and the
agent's current perception. It does not say what symbols mean or what strategy to use.

Action labels (single characters, chosen to be one token in common tokenizers)::

    N move_N   E move_E   S move_S   W move_W
    F forage   G share    Z wait     R reproduce
    0..9 signal_0..signal_9

Map glyphs, highest priority first when a cell holds several things::

    @ self, 0-9 an agent that emitted that symbol last step, K a related agent
    (only when observe_kinship is on), A another living agent, X corpse, F food,
    . empty, # outside the world

Because ``@`` hides the agent's own cell, the prompt always carries explicit
``Food on your cell: yes|no`` and ``Others on your cell: ...`` lines.

Rows run north (top) to south; columns run west (left) to east.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

ACTION_DESCRIPTIONS = {
    "move_N": "move north",
    "move_E": "move east",
    "move_S": "move south",
    "move_W": "move west",
    "forage": "forage",
    "share": "share",
    "wait": "wait",
    "reproduce": "reproduce",
}


def fmt(value: float) -> str:
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def offset_text(dx: int, dy: int) -> str:
    parts = []
    if dx:
        parts.append(f"{abs(dx)} {'south' if dx > 0 else 'north'}")
    if dy:
        parts.append(f"{abs(dy)} {'east' if dy > 0 else 'west'}")
    return " ".join(parts) if parts else "your cell"


def view_grid(view: Dict[str, object]) -> List[List[str]]:
    radius = int(view["obs_radius"])
    grid = [list(row) for row in view["cells"]]
    # lowest priority first; later writes win
    for item in view["agents"]:
        if not item["alive"]:
            grid[item["dx"] + radius][item["dy"] + radius] = "X"
    for item in view["agents"]:
        if item["alive"]:
            grid[item["dx"] + radius][item["dy"] + radius] = "K" if item["kin"] else "A"
    for msg in sorted(view["heard"], key=lambda m: -m["symbol"]):  # smallest symbol wins a shared cell
        grid[msg["dx"] + radius][msg["dy"] + radius] = str(msg["symbol"])
    grid[radius][radius] = "@"
    return grid


def summarize_view(view: Dict[str, object]) -> str:
    """Compact one-line map used in memory entries, e.g. ``"..F../.A.../..@../...../#####"``."""
    return "/".join("".join(row) for row in view_grid(view))


def heard_strings(view: Dict[str, object]) -> List[str]:
    return [f"{m['symbol']}@{m['dx']:+d},{m['dy']:+d}" for m in view["heard"]]


def own_cell_has_food(view: Dict[str, object]) -> bool:
    radius = int(view["obs_radius"])
    return bool(view["food"][radius][radius])


def own_cell_others(view: Dict[str, object]) -> str:
    live = sum(1 for a in view["agents"] if a["alive"] and a["dx"] == 0 and a["dy"] == 0)
    dead = sum(1 for a in view["agents"] if not a["alive"] and a["dx"] == 0 and a["dy"] == 0)
    parts = []
    if live:
        parts.append(f"{live} agent" + ("s" if live > 1 else ""))
    if dead:
        parts.append(f"{dead} corpse" + ("s" if dead > 1 else ""))
    return ", ".join(parts) if parts else "none"


def _rule_lines(view: Dict[str, object]) -> List[str]:
    rules = view["rules"]
    labels = {row["name"]: row["label"] for row in view["action_table"]}
    lines = [
        "World rules:",
        f"- Every step each living agent loses {fmt(rules['metabolic_cost'])} energy.",
        f"- An agent whose energy falls to {fmt(rules['death_threshold'])} or below dies and leaves a corpse.",
        f"- Energy cannot exceed {fmt(rules['max_energy'])}.",
        "- Moving into the edge of the world leaves you where you are.",
    ]
    if rules.get("max_age") is not None:
        lines.append(f"- An agent dies when its age reaches {int(rules['max_age'])} steps.")
    lines += [
        "- What each action does:",
        f"  {labels['move_N']}: move north. {labels['move_E']}: move east. "
        f"{labels['move_S']}: move south. {labels['move_W']}: move west.",
        f"  {labels['forage']}: if there is food on your cell, eat it and gain {fmt(rules['food_gain'])} energy. "
        "Eaten food grows back after a delay.",
        f"  {labels['share']}: give up to {fmt(rules['share_amount'])} energy to the living agent next to you "
        f"(north, east, south or west) with the lowest energy, paying an extra {fmt(rules['share_overhead'])}. "
        f"If no living agent is next to you, you lose {fmt(rules['share_idle_cost'])} instead.",
        f"  {labels['wait']}: do nothing.",
    ]
    if rules["births_enabled"]:
        lines.append(
            f"  {labels['reproduce']}: create an offspring in a free cell next to you. Needs energy of at least "
            f"{fmt(rules['birth_threshold'])} and no successful reproduction in the last {int(rules['birth_cooldown'])} "
            f"steps. Costs {fmt(rules['birth_cost'])} plus {fmt(rules['child_endowment'])}, which becomes the "
            f"offspring's energy. Fails and costs {fmt(rules['share_idle_cost'])} if there is no free cell next to "
            "you, the population is full, or paying would leave you with "
            f"{fmt(rules['death_threshold'])} energy or less."
            + (
                f" A new offspring cannot reproduce during its first {int(rules['child_initial_cooldown'])} steps."
                if int(rules["child_initial_cooldown"]) > 0
                else ""
            )
        )
    if rules["message_mode"] == "symbol":
        k = int(rules["num_symbols"])
        span = "0" if k == 1 else f"0-{k - 1}"
        lines.append(
            f"  {span}: emit that symbol. Costs {fmt(rules['message_cost'])}. Every other living agent within "
            f"{int(rules['message_radius'])} steps (north/south plus east/west distance) sees it at your position "
            "on the next step. Symbols have no effect on the world."
        )
    return lines


def _legend(view: Dict[str, object]) -> str:
    parts = ["@ you"]
    rules = view["rules"]
    if rules["message_mode"] == "symbol":
        k = int(rules["num_symbols"])
        parts.append(("0" if k == 1 else f"0-{k - 1}") + " agent that emitted that symbol last step")
    if view["observe_kinship"]:
        parts.append("K related agent")
    parts += ["A agent", "X corpse", "F food", ". empty", "# outside the world"]
    return "Legend: " + ", ".join(parts)


def _memory_lines(memory: Sequence[Dict[str, object]], limit: Optional[int]) -> List[str]:
    entries = list(memory)
    if limit is not None:
        entries = entries[-int(limit):] if limit > 0 else []
    if not entries:
        return ["Recent memory: none"]
    lines = ["Recent memory (oldest first):"]
    for e in entries:
        heard = " ".join(e["heard"]) if e["heard"] else "none"
        lines.append(
            f"- episode {e['episode']} step {e['step']}: map {e['view']}; "
            f"food on your cell {'yes' if e.get('food_here') else 'no'}; action {e['action']}; "
            f"energy {fmt(e['energy_before'])} -> {fmt(e['energy_after'])}; heard {heard}"
        )
    return lines


def legal_action_labels(view: Dict[str, object]) -> List[str]:
    return [row["label"] for row in view["action_table"] if view["action_mask"][row["id"]]]


def render_prompt(agent_view: Dict[str, object], memory: Sequence[Dict[str, object]], config: Optional[Dict[str, object]] = None) -> str:
    """Render a deterministic prompt. ``config`` keys (all optional):

    * ``include_rules`` (bool, default True)
    * ``memory_in_prompt`` (int or None, default None = every entry given)
    * ``section_order`` (``"observation_first"`` default, or ``"memory_first"``):
      ``memory_first`` puts the memory block before the map and status lines, so the
      prompt runs rules -> memory -> current observation (friendlier to prefix caching).
      The default keeps the original layout byte for byte.
    """
    config = dict(config or {})
    order = str(config.get("section_order", "observation_first"))
    if order not in ("observation_first", "memory_first"):
        raise ValueError(f"Unknown section_order {order!r}")
    view = agent_view
    lines: List[str] = ["You are one agent in a grid world shared with other agents.", ""]
    if config.get("include_rules", True):
        lines += _rule_lines(view) + [""]
    obs: List[str] = ["Map (north is up, you are @ at the center):"]
    obs += [" ".join(row) for row in view_grid(view)]
    obs.append(_legend(view))
    obs.append(f"Food on your cell: {'yes' if own_cell_has_food(view) else 'no'}")
    obs.append(f"Others on your cell: {own_cell_others(view)}")
    if view["rules"]["message_mode"] == "symbol":
        if view["heard"]:
            heard = "; ".join(f"symbol {m['symbol']} from {offset_text(m['dx'], m['dy'])}" for m in view["heard"])
        else:
            heard = "none"
        obs.append(f"Heard last step: {heard}")
    obs.append(f"Your energy: {fmt(view['energy'])}")
    obs.append(f"Energy setpoint: {fmt(view['setpoint'])}")
    obs.append(f"Step: {view['step']} of {view['max_steps']} (episode {view['episode']})")
    if view["rules"]["births_enabled"]:
        obs.append(f"Steps until reproduction is off cooldown: {view['cooldown_remaining']}")
    if view["rules"].get("max_age") is not None:
        obs.append(f"Your age: {view['age']} of {int(view['rules']['max_age'])} steps")
    mem = _memory_lines(memory, config.get("memory_in_prompt"))
    if order == "observation_first":
        lines += obs + [""] + mem + [""]
    else:
        lines += mem + [""] + obs + [""]
    names = {row["label"]: row["name"] for row in view["action_table"]}
    legal = []
    for label in legal_action_labels(view):
        name = names[label]
        legal.append(f"{label} ({ACTION_DESCRIPTIONS.get(name, name.replace('_', ' '))})")
    lines.append("Legal actions: " + ", ".join(legal))
    lines.append("Reply with exactly one action label.")
    lines.append("Action:")
    return "\n".join(lines)
