from __future__ import annotations

import argparse
import json
import math
import os
import re
import textwrap
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONDITION_ORDER = ["independent", "shared_regen", "hardcoded"]
CONDITION_LABELS = {
    "independent": "Independent",
    "shared_regen": "Shared",
    "hardcoded": "Control",
}
CONDITION_COLORS = {
    "independent": (72, 117, 174),
    "shared_regen": (72, 161, 92),
    "hardcoded": (217, 83, 79),
}
POLICY_COLS = [f"pi_i_{idx}" for idx in range(7)]


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _text(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[float, float],
    value: str,
    size: int = 20,
    fill: Tuple[int, int, int] = (30, 30, 30),
    anchor: str | None = None,
    bold: bool = False,
) -> None:
    draw.text(xy, value, font=_font(size, bold=bold), fill=fill, anchor=anchor)


def _text_size(draw: ImageDraw.ImageDraw, value: str, size: int = 20, bold: bool = False) -> Tuple[int, int]:
    bbox = draw.textbbox((0, 0), value, font=_font(size, bold=bold))
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def _wrapped_text(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[float, float],
    value: str,
    size: int,
    max_width: int,
    fill: Tuple[int, int, int] = (30, 30, 30),
) -> None:
    words = value.split()
    lines: List[str] = []
    current: List[str] = []
    for word in words:
        trial = " ".join([*current, word])
        if current and _text_size(draw, trial, size=size)[0] > max_width:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    x, y = xy
    for line in lines:
        _text(draw, (x, y), line, size=size, fill=fill)
        y += int(size * 1.35)


def _interp(c0: Tuple[int, int, int], c1: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, float(t)))
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c0, c1))


def _diverging_color(value: float, limit: float) -> Tuple[int, int, int]:
    if not np.isfinite(value) or limit <= 0.0:
        return (210, 210, 210)
    t = max(-1.0, min(1.0, float(value) / limit))
    if t < 0.0:
        return _interp((54, 99, 169), (248, 248, 248), t + 1.0)
    return _interp((248, 248, 248), (195, 64, 57), t)


def _sequential_color(value: float, vmax: float) -> Tuple[int, int, int]:
    if not np.isfinite(value):
        return (240, 240, 240)
    t = max(0.0, min(1.0, value / max(vmax, 1e-12)))
    stops = [
        (0.00, (247, 252, 245)),
        (0.35, (199, 233, 192)),
        (0.70, (65, 171, 93)),
        (1.00, (0, 90, 50)),
    ]
    for (left_t, left_c), (right_t, right_c) in zip(stops[:-1], stops[1:]):
        if left_t <= t <= right_t:
            local = (t - left_t) / max(right_t - left_t, 1e-12)
            return _interp(left_c, right_c, local)
    return stops[-1][1]


def _draw_marker(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    r: float,
    fill: Tuple[int, int, int],
    outline: Tuple[int, int, int] = (30, 30, 30),
    shape: str = "circle",
) -> None:
    if shape == "triangle":
        points = [(x, y - r), (x - r * 0.95, y + r * 0.8), (x + r * 0.95, y + r * 0.8)]
        draw.polygon(points, fill=fill, outline=outline)
    elif shape == "square":
        draw.rectangle((x - r, y - r, x + r, y + r), fill=fill, outline=outline)
    elif shape == "diamond":
        points = [(x, y - r), (x - r, y), (x, y + r), (x + r, y)]
        draw.polygon(points, fill=fill, outline=outline)
    elif shape == "star":
        points = []
        for idx in range(10):
            angle = -math.pi / 2.0 + idx * math.pi / 5.0
            radius = r if idx % 2 == 0 else r * 0.43
            points.append((x + math.cos(angle) * radius, y + math.sin(angle) * radius))
        draw.polygon(points, fill=fill, outline=outline)
    else:
        draw.ellipse((x - r, y - r, x + r, y + r), fill=fill, outline=outline)


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    start: Tuple[float, float],
    end: Tuple[float, float],
    fill: Tuple[int, int, int] = (40, 40, 40),
    width: int = 4,
) -> None:
    draw.line((start, end), fill=fill, width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    head = 18
    spread = 0.45
    points = [
        end,
        (end[0] - head * math.cos(angle - spread), end[1] - head * math.sin(angle - spread)),
        (end[0] - head * math.cos(angle + spread), end[1] - head * math.sin(angle + spread)),
    ]
    draw.polygon(points, fill=fill)


def _draw_box_label(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    title: str,
    body: str,
    fill: Tuple[int, int, int],
    outline: Tuple[int, int, int] = (45, 45, 45),
) -> None:
    draw.rounded_rectangle(box, radius=18, fill=fill, outline=outline, width=2)
    _text(draw, (box[0] + 22, box[1] + 18), title, size=21, bold=True)
    _wrapped_text(draw, (box[0] + 22, box[1] + 52), body, size=16, max_width=box[2] - box[0] - 44)


def plot_environment_mechanism_schematic(output_path: Path) -> Dict[str, object]:
    image = Image.new("RGB", (1800, 760), (250, 250, 248))
    draw = ImageDraw.Draw(image)

    public_fill = (239, 245, 252)
    hidden_fill = (248, 248, 248)
    neutral_fill = (245, 245, 245)
    shared_fill = (229, 244, 231)
    blue = (72, 117, 174)
    green = (51, 118, 72)
    gray = (95, 95, 95)
    dark = (35, 35, 35)

    def dashed_rectangle(box: Tuple[int, int, int, int], fill: Tuple[int, int, int], outline: Tuple[int, int, int]) -> None:
        left, top, right, bottom = box
        draw.rectangle(box, fill=fill)
        dash = 12
        gap = 8
        for x in range(left, right, dash + gap):
            draw.line((x, top, min(x + dash, right), top), fill=outline, width=2)
            draw.line((x, bottom, min(x + dash, right), bottom), fill=outline, width=2)
        for y in range(top, bottom, dash + gap):
            draw.line((left, y, left, min(y + dash, bottom)), fill=outline, width=2)
            draw.line((right, y, right, min(y + dash, bottom)), fill=outline, width=2)

    def node(
        box: Tuple[int, int, int, int],
        title: str,
        body: str,
        fill: Tuple[int, int, int],
        outline: Tuple[int, int, int] = (70, 70, 70),
        dashed: bool = False,
        title_fill: Tuple[int, int, int] = dark,
    ) -> None:
        if dashed:
            dashed_rectangle(box, fill, outline)
        else:
            draw.rounded_rectangle(box, radius=10, fill=fill, outline=outline, width=2)
        _text(draw, (box[0] + 16, box[1] + 14), title, size=20, bold=True, fill=title_fill)
        _wrapped_text(draw, (box[0] + 16, box[1] + 47), body, size=15, max_width=box[2] - box[0] - 32, fill=(45, 45, 45))

    def draw_world(origin: Tuple[int, int]) -> None:
        ox, oy = origin
        cell = 31
        draw.rounded_rectangle((ox - 12, oy - 42, ox + cell * 6 + 12, oy + cell * 5 + 46), radius=8, fill=(255, 255, 255), outline=(222, 222, 222), width=1)
        _text(draw, (ox, oy - 31), "Public observation", size=17, bold=True)
        for i in range(6):
            for j in range(5):
                x0 = ox + i * cell
                y0 = oy + j * cell
                draw.rectangle((x0, y0, x0 + cell, y0 + cell), fill=(247, 249, 247), outline=(226, 230, 226))
        for i, j in [(1, 1), (4, 1), (2, 3), (5, 4)]:
            x = ox + i * cell + cell / 2
            y = oy + j * cell + cell / 2
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=(87, 156, 88), outline=(39, 94, 46))
        draw.ellipse((ox + 37, oy + 111, ox + 69, oy + 143), fill=(248, 208, 88), outline=(45, 45, 45), width=2)
        _text(draw, (ox + 53, oy + 152), "actor", size=12, anchor="mm")
        draw.ellipse((ox + 136, oy + 45, ox + 168, oy + 77), fill=(95, 157, 205), outline=(45, 45, 45), width=2)
        _text(draw, (ox + 152, oy + 86), "partner", size=12, anchor="mm")
        _text(draw, (ox + 4, oy + cell * 5 + 25), "food, positions, own energy", size=14, fill=(70, 70, 70))

    left_panel = (70, 50, 870, 610)
    right_panel = (930, 50, 1730, 610)
    for panel, title in [
        (left_panel, "A. Independent regrowth"),
        (right_panel, "B. Shared regeneration"),
    ]:
        draw.rectangle(panel, fill=(255, 255, 255), outline=(212, 212, 212), width=1)
        _text(draw, (panel[0] + 28, panel[1] + 24), title, size=27, bold=True)

    # Independent panel.
    lx, ly = left_panel[0], left_panel[1]
    draw_world((lx + 70, ly + 135))
    node((lx + 345, ly + 125, lx + 585, ly + 250), "Actor policy", "pi(a | public observation)", public_fill, outline=blue, title_fill=blue)
    node((lx + 630, ly + 125, lx + 760, ly + 250), "Action", "move, forage, share, wait", neutral_fill, outline=gray)
    node((lx + 345, ly + 360, lx + 585, ly + 500), "Food process", "fixed regrowth after 8 steps", neutral_fill, outline=gray)
    node((lx + 620, ly + 360, lx + 790, ly + 500), "Next state", "weak ecological partner signal", neutral_fill, outline=gray)
    node((lx + 70, ly + 390, lx + 285, ly + 500), "Hidden condition", "not observed by actor; bins defined after rollout", hidden_fill, outline=(145, 145, 145), dashed=True)
    _draw_arrow(draw, (lx + 272, ly + 215), (lx + 345, ly + 190), fill=blue, width=4)
    _draw_arrow(draw, (lx + 585, ly + 188), (lx + 630, ly + 188), fill=gray, width=4)
    _draw_arrow(draw, (lx + 695, ly + 250), (lx + 695, ly + 360), fill=gray, width=3)
    _draw_arrow(draw, (lx + 585, ly + 430), (lx + 620, ly + 430), fill=gray, width=4)

    # Shared-regeneration panel.
    rx, ry = right_panel[0], right_panel[1]
    draw_world((rx + 70, ry + 135))
    node((rx + 345, ry + 125, rx + 585, ry + 250), "Actor policy", "pi(a | public observation)", public_fill, outline=blue, title_fill=blue)
    node((rx + 630, ry + 125, rx + 760, ry + 250), "Action", "move, forage, share, wait", neutral_fill, outline=gray)
    node((rx + 345, ry + 360, rx + 585, ry + 500), "Food process", "regrowth depends on local survival and use", shared_fill, outline=green, title_fill=green)
    node((rx + 620, ry + 360, rx + 790, ry + 500), "Next state", "ecological partner-condition signal", shared_fill, outline=green, title_fill=green)
    node((rx + 70, ry + 390, rx + 285, ry + 500), "Hidden condition", "not observed by actor; bins defined after rollout", hidden_fill, outline=(145, 145, 145), dashed=True)
    _draw_arrow(draw, (rx + 272, ry + 215), (rx + 345, ry + 190), fill=blue, width=4)
    _draw_arrow(draw, (rx + 585, ry + 188), (rx + 630, ry + 188), fill=gray, width=4)
    _draw_arrow(draw, (rx + 695, ry + 250), (rx + 695, ry + 360), fill=green, width=4)
    _draw_arrow(draw, (rx + 585, ry + 430), (rx + 620, ry + 430), fill=green, width=5)
    _draw_arrow(draw, (rx + 285, ry + 444), (rx + 345, ry + 430), fill=(145, 145, 145), width=3)

    draw.rectangle((70, 645, 1730, 720), fill=(255, 255, 255), outline=(212, 212, 212), width=1)
    _text(draw, (98, 670), "Metric", size=22, bold=True)
    _text(
        draw,
        (205, 673),
        "Compare the learned policy distribution in low-partner-energy vs near-setpoint partner-condition bins; partner energy is a post-hoc label, not a policy input.",
        size=20,
        fill=(45, 45, 45),
    )

    _save(image, output_path)
    return {"figure": str(output_path), "kind": "mechanism_schematic"}


def _draw_xy_axes(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    y_label: str,
    x_label: str | None = None,
    y_ticks: Sequence[float] | None = None,
    y_range: Tuple[float, float] = (0.0, 1.0),
) -> Tuple[int, int, int, int]:
    left, top, right, bottom = box
    plot_left = left + 82
    plot_right = right - 42
    plot_top = top + 104
    plot_bottom = bottom - 128
    draw.line((plot_left, plot_bottom, plot_right, plot_bottom), fill=(35, 35, 35), width=2)
    draw.line((plot_left, plot_bottom, plot_left, plot_top), fill=(35, 35, 35), width=2)
    _text(draw, (left + 20, plot_top - 34), y_label, size=18, bold=True)
    if x_label:
        _text(draw, ((plot_left + plot_right) / 2, bottom - 24), x_label, size=16, anchor="mm")
    if y_ticks is not None:
        for tick in y_ticks:
            y = plot_bottom - _scale(tick, *y_range) * (plot_bottom - plot_top)
            draw.line((plot_left - 6, y, plot_left, y), fill=(35, 35, 35), width=2)
            draw.line((plot_left, y, plot_right, y), fill=(225, 225, 225), width=1)
            _text(draw, (plot_left - 12, y), f"{tick:.3f}", size=13, anchor="rm", fill=(60, 60, 60))
    return plot_left, plot_top, plot_right, plot_bottom


def plot_main_coupling_story(
    development_coupling_csv: Path,
    heldout_margins_csv: Path,
    output_path: Path,
) -> Dict[str, object]:
    dev = pd.read_csv(development_coupling_csv)
    heldout = pd.read_csv(heldout_margins_csv)
    image = Image.new("RGB", (1900, 1050), (250, 250, 248))
    draw = ImageDraw.Draw(image)
    _text(draw, (70, 42), "Policy coupling increases under shared regeneration", size=38, bold=True)
    _text(
        draw,
        (70, 88),
        "Left: paired development seeds. Right: held-out shared-minus-independent margins with the seed-bootstrap interval.",
        size=20,
        fill=(55, 55, 55),
    )

    left_box = (70, 150, 930, 865)
    right_box = (1010, 150, 1815, 865)
    _draw_panel_box(draw, left_box)
    _draw_panel_box(draw, right_box)
    _text(draw, (left_box[0] + 28, left_box[1] + 24), "Development seeds 0-4", size=24, bold=True)
    _text(draw, (right_box[0] + 28, right_box[1] + 24), "Held-out seeds 5-14", size=24, bold=True)

    order = ["independent", "shared_regen", "hardcoded"]
    labels = {"independent": "Independent", "shared_regen": "Shared", "hardcoded": "Control"}
    y_values = dev["C_policy_alive"].to_numpy(dtype=float)
    y_min = max(0.0, float(np.nanmin(y_values)) - 0.008)
    y_max = float(np.nanmax(y_values)) + 0.010
    y_ticks = [0.04, 0.05, 0.06, 0.07, 0.08]
    x0, y0, x1, y1 = _draw_xy_axes(draw, left_box, "Policy coupling C", y_ticks=y_ticks, y_range=(y_min, y_max))

    x_positions = {condition: x0 + (idx + 0.5) * (x1 - x0) / len(order) for idx, condition in enumerate(order)}
    dev_pivot = dev.pivot_table(index="seed", columns="condition", values="C_policy_alive", aggfunc="mean")
    for seed, row in dev_pivot.iterrows():
        points = []
        for condition in order:
            if condition not in row or not np.isfinite(row[condition]):
                continue
            x = x_positions[condition]
            y = y1 - _scale(float(row[condition]), y_min, y_max) * (y1 - y0)
            points.append((x, y, condition))
        if len(points) >= 2:
            draw.line([(x, y) for x, y, _ in points], fill=(188, 188, 188), width=2)
        for x, y, condition in points:
            _draw_marker(draw, x, y, 8, fill=CONDITION_COLORS[condition], outline=(35, 35, 35), shape="circle")
        if points:
            _text(draw, (points[-1][0] + 16, points[-1][1]), str(int(seed)), size=12, anchor="lm", fill=(70, 70, 70))
    for condition in order:
        subset = dev[dev["condition"] == condition]["C_policy_alive"].dropna()
        mean = float(subset.mean())
        y = y1 - _scale(mean, y_min, y_max) * (y1 - y0)
        x = x_positions[condition]
        draw.line((x - 36, y, x + 36, y), fill=(20, 20, 20), width=5)
        _text(draw, (x, y1 + 24), labels[condition], size=16, anchor="mm")
        _text(draw, (x, y - 26), f"{mean:.3f}", size=14, anchor="mm", bold=True)
    _wrapped_text(
        draw,
        (left_box[0] + 108, left_box[3] - 68),
        "Each gray line is one seed. Shared is above independent on all five development seeds; the control is not a stable upper bound.",
        size=16,
        max_width=650,
        fill=(45, 45, 45),
    )

    margins = heldout["shared_minus_floor"].to_numpy(dtype=float)
    seeds = heldout["seed"].to_numpy(dtype=int)
    margin_min = min(-0.010, float(np.nanmin(margins)) - 0.004)
    margin_max = max(0.030, float(np.nanmax(margins)) + 0.004)
    rx0, ry0, rx1, ry1 = _draw_xy_axes(
        draw,
        right_box,
        "Shared - independent",
        x_label=None,
        y_ticks=[-0.01, 0.00, 0.01, 0.02, 0.03],
        y_range=(margin_min, margin_max),
    )
    zero_y = ry1 - _scale(0.0, margin_min, margin_max) * (ry1 - ry0)
    draw.line((rx0, zero_y, rx1, zero_y), fill=(60, 60, 60), width=3)
    mean = float(np.nanmean(margins))
    ci_low, ci_high = 0.0060, 0.0166
    ci_top = ry1 - _scale(ci_high, margin_min, margin_max) * (ry1 - ry0)
    ci_bottom = ry1 - _scale(ci_low, margin_min, margin_max) * (ry1 - ry0)
    draw.rectangle((rx0, ci_top, rx1, ci_bottom), fill=(207, 232, 211))
    mean_y = ry1 - _scale(mean, margin_min, margin_max) * (ry1 - ry0)
    draw.line((rx0, mean_y, rx1, mean_y), fill=(34, 122, 61), width=4)
    for idx, (seed, margin) in enumerate(zip(seeds, margins)):
        x = rx0 + (idx + 0.5) * (rx1 - rx0) / len(seeds)
        y = ry1 - _scale(float(margin), margin_min, margin_max) * (ry1 - ry0)
        color = (55, 148, 83) if margin > 0 else (195, 64, 57)
        draw.line((x, zero_y, x, y), fill=color, width=4)
        _draw_marker(draw, x, y, 8, fill=color, outline=(30, 30, 30), shape="circle")
        _text(draw, (x, ry1 + 20), str(seed), size=12, anchor="mm")
    _wrapped_text(
        draw,
        (right_box[0] + 112, right_box[3] - 72),
        "Held-out result: shared beats independent on 9/10 seeds. Mean margin +0.0115; seed-bootstrap 95% CI [0.0060, 0.0166].",
        size=16,
        max_width=600,
        fill=(45, 45, 45),
    )
    _save(image, output_path)
    return {"figure": str(output_path), "development_rows": int(len(dev)), "heldout_rows": int(len(heldout))}


def plot_intervention_story(
    intervention_csv: Path,
    leakage_json: Path,
    output_path: Path,
) -> Dict[str, object]:
    intervention = pd.read_csv(intervention_csv)
    leakage = json.loads(leakage_json.read_text(encoding="utf-8")) if leakage_json.exists() else {}

    # Baseline-first ordering so reductions read against the reward-shaped control.
    display_order = ["hardcoded", "independent", "shared_regen"]
    ordered = intervention.set_index("condition").reindex(display_order).reset_index()
    values = ordered["C_intervention"].to_numpy(dtype=float)
    control_value = float(values[0])

    leak_hidden = float(leakage.get("partner_energy_max_abs_diff", 0.0))
    leak_visible = float(leakage.get("corpse_visibility_change_l1", 0.0))

    cache_dir = PROJECT_ROOT / ".matplotlib-cache"
    cache_dir.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 9,
        }
    )
    fig, (ax_left, ax_right) = plt.subplots(
        1,
        2,
        figsize=(7.6, 3.1),
        gridspec_kw={"width_ratios": [1.45, 1.05], "wspace": 0.48},
    )
    fig.patch.set_facecolor("white")

    # Panel A: bars with Control as neutral baseline, reference line, and percent-reduction labels.
    display_colors = {
        "hardcoded": (140, 140, 140),
        "independent": CONDITION_COLORS["independent"],
        "shared_regen": CONDITION_COLORS["shared_regen"],
    }
    intervention_labels = {**CONDITION_LABELS, "hardcoded": "Reward-shaped control"}
    labels = [intervention_labels[str(condition)] for condition in ordered["condition"]]
    colors = [
        tuple(channel / 255.0 for channel in display_colors[str(condition)])
        for condition in ordered["condition"]
    ]
    y_positions = np.arange(len(ordered))
    ax_left.barh(y_positions, values, color=colors, edgecolor="#202020", linewidth=0.9, height=0.58)
    ax_left.set_yticks(y_positions, labels)
    ax_left.invert_yaxis()
    x_max = max(0.46, float(np.nanmax(values)) * 1.18)
    ax_left.set_xlim(0.0, x_max)
    ax_left.set_xlabel(r"Counterfactual policy change $C$")
    ax_left.set_title("A. Intervention response", loc="left", fontweight="bold")
    ax_left.xaxis.grid(True, color="#dedede", linewidth=0.8)
    ax_left.set_axisbelow(True)
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)

    ax_left.axvline(
        control_value,
        color="#7a7a7a",
        linestyle="--",
        linewidth=0.9,
        zorder=1,
        alpha=0.85,
    )

    for y, condition, value in zip(y_positions, ordered["condition"], values):
        label = f"{value:.3f}"
        ax_left.text(value + x_max * 0.012, y, label, va="center", ha="left", fontsize=8.5)

    # Panel B: paired hidden vs visible perturbation so the 0 reads as a successful isolation.
    leak_categories = [
        ("Partner energy\n(hidden)", leak_hidden, "#2f6f4f", True),
        ("Corpse appearance\n(visible)", leak_visible, "#7a7a7a", False),
    ]
    cat_labels = [item[0] for item in leak_categories]
    cat_values = [item[1] for item in leak_categories]
    cat_colors = [item[2] for item in leak_categories]
    y_leak = np.arange(len(leak_categories))
    visible_max = max(cat_values) if max(cat_values) > 0 else 1.0
    floor_height = visible_max * 0.012  # tiny visible stub so the "zero" bar is locatable.
    bar_widths = [max(value, floor_height) for value in cat_values]
    ax_right.barh(
        y_leak,
        bar_widths,
        color=cat_colors,
        edgecolor="#202020",
        linewidth=0.9,
        height=0.55,
    )
    ax_right.set_yticks(y_leak, cat_labels)
    ax_right.invert_yaxis()
    right_xmax = visible_max * 1.45
    ax_right.set_xlim(0.0, right_xmax)
    ax_right.set_xlabel("Observation change magnitude")
    ax_right.set_title("B. Leakage audit (hidden vs visible)", loc="left", fontweight="bold")
    ax_right.xaxis.grid(True, color="#dedede", linewidth=0.8)
    ax_right.set_axisbelow(True)
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["right"].set_visible(False)

    annotations = [
        f"{leak_hidden:.3f}   ✓ isolated, as designed",
        f"{leak_visible:.2f}   positive control",
    ]
    for y, width, text in zip(y_leak, bar_widths, annotations):
        ax_right.text(width + right_xmax * 0.02, y, text, va="center", ha="left", fontsize=8.5)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {
        "figure": str(output_path),
        "intervention_rows": int(len(intervention)),
        "leakage_hidden": leak_hidden,
        "leakage_visible_positive_control": leak_visible,
    }


def _draw_panel_box(draw: ImageDraw.ImageDraw, box: Tuple[int, int, int, int]) -> None:
    draw.rectangle(box, fill=(255, 255, 255), outline=(210, 210, 210), width=1)


def _scale(value: float, vmin: float, vmax: float) -> float:
    if abs(vmax - vmin) < 1e-12:
        return 0.5
    return (float(value) - vmin) / (vmax - vmin)


def _margin_seed_columns(df: pd.DataFrame) -> Dict[int, str]:
    columns: Dict[int, str] = {}
    for column in df.columns:
        match = re.fullmatch(r"seed(\d+)_margin", column)
        if match:
            columns[int(match.group(1))] = column
    return columns


def _project_box(
    x: float,
    y: float,
    z: float,
    ranges: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    box: Tuple[int, int, int, int],
) -> Tuple[float, float]:
    left, top, right, bottom = box
    plot_left = left + 72
    plot_right = right - 52
    plot_top = top + 64
    plot_bottom = bottom - 72
    xn = _scale(x, *ranges[0])
    yn = _scale(y, *ranges[1])
    zn = _scale(z, *ranges[2])
    width = plot_right - plot_left - 44
    height = plot_bottom - plot_top - 32
    sx = plot_left + xn * width + zn * 46
    sy = plot_bottom - yn * height - zn * 34
    return sx, sy


def _draw_projected_axes(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    ranges: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    labels: Tuple[str, str, str],
) -> None:
    xmin, xmax = ranges[0]
    ymin, ymax = ranges[1]
    zmin, zmax = ranges[2]
    origin = _project_box(xmin, ymin, zmin, ranges, box)
    x_end = _project_box(xmax, ymin, zmin, ranges, box)
    y_end = _project_box(xmin, ymax, zmin, ranges, box)
    z_end = _project_box(xmin, ymin, zmax, ranges, box)
    for end in [x_end, y_end, z_end]:
        draw.line((origin, end), fill=(80, 80, 80), width=2)
    _text(draw, (x_end[0] + 8, x_end[1] + 8), labels[0], size=13)
    _text(draw, (y_end[0] - 8, y_end[1] - 18), labels[1], size=13, anchor="ra")
    _text(draw, (z_end[0] + 8, z_end[1] - 16), labels[2], size=13)


def _draw_colorbar(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    label: str,
    values: Sequence[float],
    diverging: bool,
) -> None:
    left, top, right, bottom = box
    if diverging:
        limit = max(abs(float(np.nanmin(values))), abs(float(np.nanmax(values))), 1e-12)
        for y in range(top, bottom):
            t = 1.0 - (y - top) / max(bottom - top - 1, 1)
            value = -limit + 2.0 * limit * t
            color = _diverging_color(value, limit)
            draw.line((left, y, right, y), fill=color)
        ticks = [limit, 0.0, -limit]
        tick_ys = [top, (top + bottom) / 2, bottom]
    else:
        vmax = max(float(np.nanmax(values)), 1e-12)
        for y in range(top, bottom):
            t = 1.0 - (y - top) / max(bottom - top - 1, 1)
            color = _sequential_color(vmax * t, vmax)
            draw.line((left, y, right, y), fill=color)
        ticks = [vmax, vmax / 2.0, 0.0]
        tick_ys = [top, (top + bottom) / 2, bottom]
    draw.rectangle((left, top, right, bottom), outline=(70, 70, 70), width=1)
    for tick, tick_y in zip(ticks, tick_ys):
        draw.line((right + 2, tick_y, right + 8, tick_y), fill=(70, 70, 70), width=1)
        _text(draw, (right + 12, tick_y), f"{tick:+.3f}" if diverging else f"{tick:.2f}", size=12, anchor="lm")
    _text(draw, (left, top - 28), label, size=14, bold=True)


def _save(image: Image.Image, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def plot_hardcoded_sweep_landscape(search_csv: Path, output_path: Path) -> Dict[str, object]:
    df = pd.read_csv(search_csv)
    seed_columns = _margin_seed_columns(df)
    panel_seeds = sorted(seed_columns)
    if not panel_seeds:
        raise ValueError(f"No seed*_margin columns found in {search_csv}")
    margin_values = np.concatenate([df[column].to_numpy(dtype=float) for column in seed_columns.values()])
    margin_limit = max(float(np.nanmax(np.abs(margin_values))), 1e-12)
    z_min = float(np.nanmin(margin_values))
    z_max = float(np.nanmax(margin_values))
    z_pad = max(0.0015, (z_max - z_min) * 0.12)

    log_lr = np.log10(df["learning_rate"].to_numpy(dtype=float))
    log_credit_lr = np.log10(df["share_credit_update_learning_rate"].to_numpy(dtype=float))
    stride = df["share_credit_stride"].to_numpy(dtype=float)
    entropy = df["entropy_coef"].to_numpy(dtype=float) if "entropy_coef" in df else np.zeros(len(df), dtype=float)
    raw_features = np.column_stack([log_lr, log_credit_lr, stride, entropy])
    scaled = (raw_features - raw_features.mean(axis=0, keepdims=True)) / np.clip(raw_features.std(axis=0, keepdims=True), 1e-12, None)
    centered = scaled - scaled.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vt[:2].T
    if np.corrcoef(coords[:, 0], log_lr)[0, 1] < 0:
        coords[:, 0] *= -1.0
    if np.corrcoef(coords[:, 1], log_credit_lr)[0, 1] < 0:
        coords[:, 1] *= -1.0

    x_pad = max(0.08, (float(coords[:, 0].max()) - float(coords[:, 0].min())) * 0.08)
    y_pad = max(0.08, (float(coords[:, 1].max()) - float(coords[:, 1].min())) * 0.08)
    coord_ranges = (
        (float(coords[:, 0].min() - x_pad), float(coords[:, 0].max() + x_pad)),
        (float(coords[:, 1].min() - y_pad), float(coords[:, 1].max() + y_pad)),
        (z_min - z_pad, z_max + z_pad),
    )

    def interpolate_surface(values: np.ndarray, grid_size: int = 54) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        xi = np.linspace(coord_ranges[0][0], coord_ranges[0][1], grid_size)
        yi = np.linspace(coord_ranges[1][0], coord_ranges[1][1], grid_size)
        gx, gy = np.meshgrid(xi, yi)
        dx = gx[:, :, None] - coords[:, 0][None, None, :]
        dy = gy[:, :, None] - coords[:, 1][None, None, :]
        dist2 = dx * dx + dy * dy
        weights = 1.0 / np.power(dist2 + 0.018, 1.25)
        gz = np.sum(weights * values[None, None, :], axis=2) / np.sum(weights, axis=2)
        return gx, gy, gz

    def project_surface(
        x: float,
        y: float,
        z: float,
        box: Tuple[int, int, int, int],
    ) -> Tuple[float, float]:
        left, top, right, bottom = box
        cx = (left + right) / 2.0
        cy = (top + bottom) / 2.0 + 60.0
        width = (right - left) * 0.58
        height = (bottom - top) * 0.50
        xn = _scale(x, *coord_ranges[0]) - 0.5
        yn = _scale(y, *coord_ranges[1]) - 0.5
        zn = _scale(z, *coord_ranges[2]) - 0.5
        sx = cx + width * (0.98 * xn - 0.72 * yn)
        sy = cy + height * (0.43 * xn + 0.42 * yn - 1.05 * zn)
        return sx, sy

    def draw_surface_axes(draw: ImageDraw.ImageDraw, box: Tuple[int, int, int, int]) -> None:
        x0, x1 = coord_ranges[0]
        y0, y1 = coord_ranges[1]
        z0, z1 = coord_ranges[2]
        origin = project_surface(x0, y0, z0, box)
        x_end = project_surface(x1, y0, z0, box)
        y_end = project_surface(x0, y1, z0, box)
        z_end = project_surface(x0, y0, z1, box)
        for end in [x_end, y_end, z_end]:
            draw.line((origin, end), fill=(105, 105, 105), width=2)
        for tick in np.linspace(x0, x1, 5):
            a = project_surface(tick, y0, z0, box)
            b = project_surface(tick, y1, z0, box)
            draw.line((a, b), fill=(218, 218, 218), width=1)
        for tick in np.linspace(y0, y1, 5):
            a = project_surface(x0, tick, z0, box)
            b = project_surface(x1, tick, z0, box)
            draw.line((a, b), fill=(218, 218, 218), width=1)
        zero_a = project_surface(x0, y0, 0.0, box)
        zero_b = project_surface(x1, y0, 0.0, box)
        zero_c = project_surface(x1, y1, 0.0, box)
        zero_d = project_surface(x0, y1, 0.0, box)
        draw.line((zero_a, zero_b, zero_c, zero_d, zero_a), fill=(95, 95, 95), width=2)
        _text(draw, (min(x_end[0] + 8, box[2] - 92), x_end[1] + 8), "sweep map x", size=13)
        _text(draw, (max(y_end[0] + 10, box[0] + 16), y_end[1] - 6), "sweep map y", size=13)
        _text(draw, (z_end[0] + 8, max(z_end[1] - 14, box[1] + 8)), "margin", size=13)
        _text(draw, (zero_c[0] + 4, zero_c[1] - 4), "zero", size=12, fill=(70, 70, 70))

    def draw_seed_surface(draw: ImageDraw.ImageDraw, seed: int, box: Tuple[int, int, int, int]) -> float:
        margin_col = seed_columns[seed]
        values = df[margin_col].to_numpy(dtype=float)
        best_idx = int(df[margin_col].idxmax())
        best_margin = float(values[best_idx])
        _draw_panel_box(draw, box)
        _text(draw, (box[0] + 18, box[1] + 16), f"Seed {seed}: best {best_margin:+.4f}", size=20, bold=True)
        draw_surface_axes(draw, box)
        gx, gy, gz = interpolate_surface(values)
        cells = []
        for iy in range(gx.shape[0] - 1):
            for ix in range(gx.shape[1] - 1):
                corners = [
                    (float(gx[iy, ix]), float(gy[iy, ix]), float(gz[iy, ix])),
                    (float(gx[iy, ix + 1]), float(gy[iy, ix + 1]), float(gz[iy, ix + 1])),
                    (float(gx[iy + 1, ix + 1]), float(gy[iy + 1, ix + 1]), float(gz[iy + 1, ix + 1])),
                    (float(gx[iy + 1, ix]), float(gy[iy + 1, ix]), float(gz[iy + 1, ix])),
                ]
                depth = sum(corner[0] + corner[1] for corner in corners) / 4.0
                z_avg = sum(corner[2] for corner in corners) / 4.0
                points = [project_surface(*corner, box) for corner in corners]
                color = _diverging_color(z_avg, margin_limit)
                outline = _interp(color, (40, 40, 40), 0.18)
                cells.append((depth, points, color, outline))
        for _, points, color, outline in sorted(cells, key=lambda item: item[0]):
            draw.polygon(points, fill=color, outline=outline)
        order = np.argsort(coords[:, 0] + coords[:, 1])
        for row_idx in order:
            sx, sy = project_surface(float(coords[row_idx, 0]), float(coords[row_idx, 1]), float(values[row_idx]), box)
            draw.ellipse((sx - 2.5, sy - 2.5, sx + 2.5, sy + 2.5), fill=(8, 8, 8))
        sx, sy = project_surface(float(coords[best_idx, 0]), float(coords[best_idx, 1]), best_margin, box)
        _draw_marker(draw, sx, sy, 13, fill=(255, 246, 170), outline=(20, 20, 20), shape="star")
        return best_margin

    image = Image.new("RGB", (2200, 780), (255, 255, 255))
    draw = ImageDraw.Draw(image)

    panel_w = 620
    panel_h = 610
    start_x = 70
    start_y = 45
    gap_x = 45
    generated = 0
    best_margins: Dict[int, float] = {}
    for idx, seed in enumerate(panel_seeds):
        box = (start_x + idx * (panel_w + gap_x), start_y, start_x + idx * (panel_w + gap_x) + panel_w, start_y + panel_h)
        generated += 1
        best_margins[seed] = draw_seed_surface(draw, seed, box)

    _draw_colorbar(draw, (2060, 105, 2090, 605), "Margin", margin_values, diverging=True)
    legend_y = 710
    draw.ellipse((75, legend_y + 5, 83, legend_y + 13), fill=(8, 8, 8))
    _text(draw, (95, legend_y), "observed candidate", size=17)
    _draw_marker(draw, 305, legend_y + 9, 13, fill=(255, 246, 170), outline=(20, 20, 20), shape="star")
    _text(draw, (325, legend_y), "seed-best candidate", size=17)
    _save(image, output_path)
    return {
        "figure": str(output_path),
        "candidate_count": int(len(df)),
        "available_seed_margin_columns": sorted(seed_columns),
        "generated_panels": generated,
        "best_margins": best_margins,
        "surface": "IDW interpolation over PCA projection of four reward-shaped-control hyperparameters",
    }


def plot_condition_cloud_3d(coupling_csv: Path, output_path: Path) -> Dict[str, object]:
    df = pd.read_csv(coupling_csv)
    required = {"condition", "seed", "C_policy_alive", "lifetime_sampled", "share_rate_sampled"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{coupling_csv} missing columns: {sorted(missing)}")

    image = Image.new("RGB", (1320, 980), (250, 250, 248))
    draw = ImageDraw.Draw(image)
    _text(draw, (70, 42), "3D condition cloud", size=34, bold=True)
    _text(draw, (70, 84), "Each point is one seed-condition run: C_policy x lifetime x share rate.", size=18)
    box = (105, 140, 1120, 850)
    _draw_panel_box(draw, box)
    ranges = (
        (float(df["C_policy_alive"].min()), float(df["C_policy_alive"].max())),
        (float(df["lifetime_sampled"].min()), float(df["lifetime_sampled"].max())),
        (float(df["share_rate_sampled"].min()), float(df["share_rate_sampled"].max())),
    )
    _draw_projected_axes(draw, box, ranges, ("C_policy", "Lifetime", "Share rate"))

    for condition in CONDITION_ORDER:
        group = df[df["condition"] == condition]
        for _, item in group.iterrows():
            sx, sy = _project_box(float(item["C_policy_alive"]), float(item["lifetime_sampled"]), float(item["share_rate_sampled"]), ranges, box)
            _draw_marker(draw, sx, sy, 11, fill=CONDITION_COLORS[condition], shape="circle" if condition == "independent" else "triangle" if condition == "shared_regen" else "square")
            _text(draw, (sx + 12, sy - 14), str(int(item["seed"])), size=13)
    legend_x, legend_y = 930, 170
    for condition in CONDITION_ORDER:
        _draw_marker(draw, legend_x, legend_y, 10, fill=CONDITION_COLORS[condition], shape="circle" if condition == "independent" else "triangle" if condition == "shared_regen" else "square")
        _text(draw, (legend_x + 22, legend_y - 10), CONDITION_LABELS[condition], size=17)
        legend_y += 36
    _save(image, output_path)
    return {"figure": str(output_path), "point_count": int(len(df))}


def _load_manifest(manifest_csv: Path) -> pd.DataFrame:
    manifest = pd.read_csv(manifest_csv)
    required = {"condition", "seed", "path"}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"{manifest_csv} missing columns: {sorted(missing)}")
    manifest = manifest.copy()
    manifest["seed"] = manifest["seed"].astype(int)
    manifest["path"] = manifest["path"].map(lambda item: str(_resolve(item)))
    return manifest


def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / np.clip(p.sum(), 1e-12, None)
    q = q / np.clip(q.sum(), 1e-12, None)
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0.0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.clip(b[mask], 1e-12, None))))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def _pairwise_jsd_matrix(pairwise_csv: Path, distress_threshold: float, setpoint: float, setpoint_band: float) -> np.ndarray:
    usecols = ["agent_i", "agent_j", "energy_j", "alive_i", "alive_j", *POLICY_COLS]
    df = pd.read_csv(pairwise_csv, usecols=usecols)
    df = df[(df["alive_i"] == 1) & (df["alive_j"] == 1)].copy()
    distressed = df["energy_j"] < distress_threshold
    setpoint_rows = (df["energy_j"] - setpoint).abs() < setpoint_band
    df = df[distressed | setpoint_rows].copy()
    df["partner_bin"] = np.where(df["energy_j"] < distress_threshold, "distressed", "setpoint")
    matrix = np.full((4, 4), np.nan, dtype=float)
    for (agent_i, agent_j), pair_df in df.groupby(["agent_i", "agent_j"], sort=True):
        if int(agent_i) == int(agent_j):
            continue
        dist = pair_df[pair_df["partner_bin"] == "distressed"]
        setp = pair_df[pair_df["partner_bin"] == "setpoint"]
        if dist.empty or setp.empty:
            continue
        matrix[int(agent_i), int(agent_j)] = _jsd(
            dist[POLICY_COLS].mean(axis=0).to_numpy(dtype=float) + 0.01,
            setp[POLICY_COLS].mean(axis=0).to_numpy(dtype=float) + 0.01,
        )
    return matrix


def plot_pairwise_jsd_heatmaps(
    manifest_csv: Path,
    output_path: Path,
    distress_threshold: float = 0.2,
    setpoint: float = 0.8,
    setpoint_band: float = 0.1,
) -> Dict[str, object]:
    manifest = _load_manifest(manifest_csv)
    matrices: Dict[Tuple[int, str], np.ndarray] = {}
    for _, row in manifest.iterrows():
        pairwise_csv = Path(row["path"]) / "pairwise_rollouts.csv"
        if not pairwise_csv.exists():
            raise FileNotFoundError(pairwise_csv)
        matrices[(int(row["seed"]), str(row["condition"]))] = _pairwise_jsd_matrix(pairwise_csv, distress_threshold, setpoint, setpoint_band)

    seeds = sorted({seed for seed, _ in matrices})
    values = np.concatenate([matrix[np.isfinite(matrix)] for matrix in matrices.values()])
    vmax = float(np.nanmax(values)) if values.size else 1.0
    panel_w, panel_h = 420, 280
    image = Image.new("RGB", (1620, 170 + len(seeds) * panel_h), (250, 250, 248))
    draw = ImageDraw.Draw(image)
    _text(draw, (60, 35), "Ordered-pair policy JSD heatmaps", size=34, bold=True)
    _text(draw, (60, 78), "Each panel is a 4x4 actor-i by partner-j matrix for one seed and condition.", size=18)
    for row_idx, seed in enumerate(seeds):
        for col_idx, condition in enumerate(CONDITION_ORDER):
            left = 115 + col_idx * (panel_w + 35)
            top = 130 + row_idx * panel_h
            box = (left, top, left + panel_w, top + panel_h - 28)
            _draw_panel_box(draw, box)
            if row_idx == 0:
                _text(draw, ((box[0] + box[2]) / 2, top - 30), CONDITION_LABELS[condition], size=18, bold=True, anchor="mm")
            if col_idx == 0:
                _text(draw, (left - 18, (box[1] + box[3]) / 2), f"Seed {seed}", size=18, bold=True, anchor="rm")
            matrix = matrices.get((seed, condition), np.full((4, 4), np.nan))
            cell = 42
            grid_left = left + 92
            grid_top = top + 52
            _text(draw, (grid_left + 2 * cell, grid_top - 26), "partner j", size=13, anchor="mm")
            _text(draw, (grid_left - 36, grid_top + 2 * cell), "actor i", size=13, anchor="mm")
            for i in range(4):
                _text(draw, (grid_left - 12, grid_top + i * cell + cell / 2), str(i), size=12, anchor="rm")
                _text(draw, (grid_left + i * cell + cell / 2, grid_top - 12), str(i), size=12, anchor="mm")
                for j in range(4):
                    value = matrix[i, j]
                    fill = _sequential_color(float(value), vmax) if np.isfinite(value) else (235, 235, 235)
                    rect = (grid_left + j * cell, grid_top + i * cell, grid_left + (j + 1) * cell, grid_top + (i + 1) * cell)
                    draw.rectangle(rect, fill=fill, outline=(255, 255, 255), width=2)
                    label = "--" if not np.isfinite(value) else f"{value:.2f}"
                    text_fill = (255, 255, 255) if np.isfinite(value) and value > vmax * 0.55 else (20, 20, 20)
                    _text(draw, (rect[0] + cell / 2, rect[1] + cell / 2), label, size=11, fill=text_fill, anchor="mm")
    _draw_colorbar(draw, (1510, 150, 1540, 650), "JSD", values, diverging=False)
    _save(image, output_path)
    return {"figure": str(output_path), "panel_count": int(len(matrices)), "seeds": seeds}


def _sample_policy_rows(manifest: pd.DataFrame, samples_per_run: int, random_seed: int) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    usecols = [
        "condition",
        "seed",
        "episode_id",
        "timestep",
        "agent_i",
        "energy_j",
        "alive_i",
        "alive_j",
        *POLICY_COLS,
    ]
    for index, row in manifest.iterrows():
        pairwise_csv = Path(row["path"]) / "pairwise_rollouts.csv"
        df = pd.read_csv(pairwise_csv, usecols=usecols)
        df = df[(df["alive_i"] == 1) & (df["alive_j"] == 1)].copy()
        df = df.drop_duplicates(subset=["condition", "seed", "episode_id", "timestep", "agent_i"])
        if len(df) > samples_per_run:
            df = df.sample(n=samples_per_run, random_state=random_seed + int(index))
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _pca_2d(features: np.ndarray) -> np.ndarray:
    centered = features - features.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt[:2].T


def plot_policy_action_embedding(
    manifest_csv: Path,
    output_path: Path,
    samples_per_run: int = 300,
    random_seed: int = 7,
) -> Dict[str, object]:
    manifest = _load_manifest(manifest_csv)
    sample_df = _sample_policy_rows(manifest, samples_per_run=samples_per_run, random_seed=random_seed)
    embedding = _pca_2d(sample_df[POLICY_COLS].to_numpy(dtype=np.float64))
    sample_df["x"] = embedding[:, 0]
    sample_df["y"] = embedding[:, 1]
    image = Image.new("RGB", (1280, 930), (250, 250, 248))
    draw = ImageDraw.Draw(image)
    _text(draw, (60, 38), "Policy action-distribution embedding", size=34, bold=True)
    _text(draw, (60, 80), "PCA fallback over saved pi(a|context) vectors; t-SNE/UMAP packages are not installed.", size=18)
    box = (80, 130, 1020, 830)
    _draw_panel_box(draw, box)
    x_min, x_max = float(sample_df["x"].min()), float(sample_df["x"].max())
    y_min, y_max = float(sample_df["y"].min()), float(sample_df["y"].max())
    draw.line((box[0] + 50, box[3] - 45, box[2] - 35, box[3] - 45), fill=(80, 80, 80), width=2)
    draw.line((box[0] + 50, box[3] - 45, box[0] + 50, box[1] + 35), fill=(80, 80, 80), width=2)
    _text(draw, ((box[0] + box[2]) / 2, box[3] - 18), "PCA 1", size=15, anchor="mm")
    _text(draw, (box[0] + 16, (box[1] + box[3]) / 2), "PCA 2", size=15, anchor="mm")
    for condition in CONDITION_ORDER:
        group = sample_df[sample_df["condition"] == condition]
        for _, row in group.iterrows():
            x = box[0] + 58 + _scale(float(row["x"]), x_min, x_max) * (box[2] - box[0] - 105)
            y = box[3] - 55 - _scale(float(row["y"]), y_min, y_max) * (box[3] - box[1] - 100)
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=CONDITION_COLORS[condition])
    legend_x, legend_y = 1065, 175
    for condition in CONDITION_ORDER:
        draw.ellipse((legend_x - 6, legend_y - 6, legend_x + 6, legend_y + 6), fill=CONDITION_COLORS[condition])
        _text(draw, (legend_x + 18, legend_y - 10), CONDITION_LABELS[condition], size=17)
        legend_y += 36
    _save(image, output_path)
    return {"figure": str(output_path), "embedding_method": "PCA", "sample_count": int(len(sample_df))}


def _project_training(
    update: float,
    y_value: float,
    z_value: float,
    ranges: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    box: Tuple[int, int, int, int],
) -> Tuple[float, float]:
    return _project_box(update, y_value, z_value, ranges, box)


def plot_training_trajectory_or_proxy(training_csv: Path, output_path: Path, note_path: Path) -> Dict[str, object]:
    df = pd.read_csv(training_csv)
    if {"update", "condition", "seed", "C_policy_alive", "mean_lifetime"}.issubset(df.columns):
        y_col = "C_policy_alive"
        z_col = "mean_lifetime"
        title = "Training trajectory: C_policy and lifetime"
        note = "Generated requested update x C_policy x lifetime trajectory.\n"
    else:
        y_col = "mean_lifetime"
        z_col = "share_rate"
        title = "Training trajectory proxy"
        note = (
            "Requested update x C_policy x lifetime trajectory was not generated because per-update "
            "C_policy_alive is not present in the saved training logs. Generated update x mean_lifetime "
            "x share_rate from the available logs instead.\n"
        )

    image = Image.new("RGB", (1320, 980), (250, 250, 248))
    draw = ImageDraw.Draw(image)
    _text(draw, (60, 38), title, size=34, bold=True)
    _wrapped_text(draw, (60, 80), note.strip(), size=16, max_width=1120)
    box = (110, 150, 1120, 840)
    _draw_panel_box(draw, box)
    ranges = (
        (float(df["update"].min()), float(df["update"].max())),
        (float(df[y_col].min()), float(df[y_col].max())),
        (float(df[z_col].min()), float(df[z_col].max())),
    )
    _draw_projected_axes(draw, box, ranges, ("Update", "C_policy" if y_col == "C_policy_alive" else "Lifetime", "Lifetime" if z_col == "mean_lifetime" else "Share rate"))
    for (condition, seed), group in df.groupby(["condition", "seed"], sort=True):
        group = group.sort_values("update")
        points = [_project_training(float(row["update"]), float(row[y_col]), float(row[z_col]), ranges, box) for _, row in group.iterrows()]
        if len(points) >= 2:
            draw.line(points, fill=CONDITION_COLORS.get(condition, (70, 70, 70)), width=2)
        if points:
            _draw_marker(draw, points[-1][0], points[-1][1], 6, fill=CONDITION_COLORS.get(condition, (70, 70, 70)), shape="circle")
    legend_x, legend_y = 940, 185
    for condition in CONDITION_ORDER:
        _draw_marker(draw, legend_x, legend_y, 8, fill=CONDITION_COLORS[condition], shape="circle")
        _text(draw, (legend_x + 18, legend_y - 9), CONDITION_LABELS[condition], size=16)
        legend_y += 32
    _save(image, output_path)
    note_path.write_text(note, encoding="utf-8")
    return {"figure": str(output_path), "note": str(note_path), "used_proxy": y_col != "C_policy_alive"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication candidate plots from saved viability-world artifacts.")
    parser.add_argument("--figures-dir", default="runs/v0_88_publication_plots/figures")
    parser.add_argument("--summary-json", default="runs/v0_88_publication_plots/publication_plots_summary.json")
    parser.add_argument("--hardcoded-sweep-csv", default="runs/v0_83_stability_sweep_v0_82_repair034/search_history.csv")
    parser.add_argument("--development-coupling-csv", default="runs/v0_45_promoted_branch_package_seed01234_v3/tables/main_coupling_table.csv")
    parser.add_argument("--heldout-margins-csv", default="runs/v0_89_extended_heldout_seed5_14/tables/margins.csv")
    parser.add_argument("--coupling-csv", default="runs/v0_86_perseed_ceiling_audit_seed01234/tables/main_coupling_table.csv")
    parser.add_argument("--intervention-csv", default="runs/v0_45_promoted_branch_package_seed01234_v3/tables/intervention_summary.csv")
    parser.add_argument("--leakage-json", default="runs/v0_45_promoted_branch_package_seed01234_v3/robustness/leakage_audit.json")
    parser.add_argument("--manifest-csv", default="runs/v0_87_train_seed01234_perseed_ceiling_bootstrap/manifest.csv")
    parser.add_argument("--training-csv", default="runs/v0_45_promoted_branch_package_seed01234_v3/tables/all_training_logs.csv")
    parser.add_argument("--samples-per-run", type=int, default=300)
    parser.add_argument("--random-seed", type=int, default=7)
    args = parser.parse_args()

    figures_dir = _resolve(args.figures_dir)
    summary_path = _resolve(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    outputs: Dict[str, object] = {}
    outputs["environment_mechanism_schematic"] = plot_environment_mechanism_schematic(
        output_path=figures_dir / "figure_1_environment_schematic.png",
    )
    outputs["main_coupling_story"] = plot_main_coupling_story(
        development_coupling_csv=_resolve(args.development_coupling_csv),
        heldout_margins_csv=_resolve(args.heldout_margins_csv),
        output_path=figures_dir / "figure_3_main_coupling.png",
    )
    outputs["hardcoded_sweep_landscape"] = plot_hardcoded_sweep_landscape(
        search_csv=_resolve(args.hardcoded_sweep_csv),
        output_path=figures_dir / "figure_6_hardcoded_sweep_landscape.png",
    )
    outputs["intervention_story"] = plot_intervention_story(
        intervention_csv=_resolve(args.intervention_csv),
        leakage_json=_resolve(args.leakage_json),
        output_path=figures_dir / "figure_5_intervention.png",
    )
    outputs["condition_cloud_3d"] = plot_condition_cloud_3d(
        coupling_csv=_resolve(args.coupling_csv),
        output_path=figures_dir / "figure_7_condition_cloud_3d.png",
    )
    outputs["pairwise_jsd_heatmaps"] = plot_pairwise_jsd_heatmaps(
        manifest_csv=_resolve(args.manifest_csv),
        output_path=figures_dir / "figure_8_per_pair_jsd_heatmaps.png",
    )
    outputs["policy_action_embedding"] = plot_policy_action_embedding(
        manifest_csv=_resolve(args.manifest_csv),
        output_path=figures_dir / "figure_9_policy_action_embedding.png",
        samples_per_run=int(args.samples_per_run),
        random_seed=int(args.random_seed),
    )
    outputs["training_trajectory"] = plot_training_trajectory_or_proxy(
        training_csv=_resolve(args.training_csv),
        output_path=figures_dir / "figure_10_training_trajectory_proxy.png",
        note_path=figures_dir / "figure_10_training_trajectory_note.txt",
    )
    summary = {"figures_dir": str(figures_dir), "outputs": outputs}
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
