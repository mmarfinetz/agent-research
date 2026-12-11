"""Policies for the Viability World II harness.

Interface: ``Policy.action_probs(prompts, masks, views=None) -> np.ndarray`` of shape
``(batch, action_space_n)``. One call covers every live agent at a step. Rows are
probability distributions with zero mass on illegal actions. The runner samples from
them with its own seeded RNG, so policies here hold no RNG.

``views`` (structured per-agent views from ``ViabilityWorldV2.get_agent_view``) are
optional side information for scripted baselines. Text policies (``LLMLogitPolicy``)
ignore them and see only the prompt.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

WAIT = 6
FORAGE = 4
MOVES = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}


def _normalize_rows(probs: np.ndarray, masks: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float64) * (np.asarray(masks) > 0)
    totals = probs.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("A policy produced zero probability on every legal action")
    return probs / totals


class Policy(ABC):
    @abstractmethod
    def action_probs(
        self,
        prompts: List[str],
        masks: np.ndarray,
        views: Optional[Sequence[Dict[str, object]]] = None,
    ) -> np.ndarray:
        """Return ``(len(prompts), masks.shape[1])`` action probabilities."""


class RandomPolicy(Policy):
    """Uniform over legal actions."""

    def action_probs(self, prompts, masks, views=None) -> np.ndarray:
        masks = np.asarray(masks, dtype=np.float64)
        return _normalize_rows(np.ones_like(masks), masks)


def direction_toward(dx: int, dy: int) -> int:
    """Same rule as ``ScriptedPolicySet._direction_toward`` for an offset (row, col)."""
    if abs(dx) >= abs(dy) and dx != 0:
        return 2 if dx > 0 else 0
    if dy != 0:
        return 1 if dy > 0 else 3
    return WAIT


class HomeostaticPolicy(Policy):
    """Mirror of ``train.policies.ScriptedPolicySet.homeostatic_forage``, computed from the view.

    Default behaviour (all knobs off):
      1. energy > setpoint -> wait
      2. food on own cell -> forage
      3. move toward the nearest visible food (ties: distance, then row, then column offset)
      4. otherwise pick among N, E, S, W, wait the move whose resulting window contains
         the most food (first maximum in that order).

    Deviation: in step 4 the Paper 1 code counts food in the full window around the
    *new* position, which reaches one column/row beyond what the agent can see. Here
    only food inside the agent's own window is counted.

    Smoke-test-only knobs (defaults reproduce the mirror; they are not a model of behaviour):
      * ``forage_ceiling``: wait only when energy > this value (default: the setpoint)
      * ``reproduce_when_legal``: choose ``reproduce`` whenever it is legal
      * ``signal_prob``: move this much probability mass uniformly onto legal signal actions
    """

    def __init__(
        self,
        forage_ceiling: Optional[float] = None,
        reproduce_when_legal: bool = False,
        signal_prob: float = 0.0,
    ) -> None:
        self.forage_ceiling = forage_ceiling
        self.reproduce_when_legal = bool(reproduce_when_legal)
        self.signal_prob = float(signal_prob)

    def choose(self, view: Dict[str, object]) -> int:
        mask = view["action_mask"]
        names = {row["name"]: row["id"] for row in view["action_table"]}
        if self.reproduce_when_legal and "reproduce" in names and mask[names["reproduce"]]:
            return names["reproduce"]
        ceiling = float(view["setpoint"]) if self.forage_ceiling is None else float(self.forage_ceiling)
        if float(view["energy"]) > ceiling:
            return WAIT
        radius = int(view["obs_radius"])
        food = view["food"]
        if food[radius][radius]:
            return FORAGE
        visible = []
        width = 2 * radius + 1
        for px in range(width):
            for py in range(width):
                if food[px][py] and (px, py) != (radius, radius):
                    dx, dy = px - radius, py - radius
                    visible.append((abs(dx) + abs(dy), dx, dy))
        if visible:
            _, dx, dy = min(visible)
            return direction_toward(dx, dy)
        cells = view["cells"]
        best_action, best_score = WAIT, -1
        for action in (0, 1, 2, 3, WAIT):
            ox, oy = MOVES.get(action, (0, 0))
            if cells[radius + ox][radius + oy] == "#":
                ox, oy = 0, 0  # the move is clipped at the edge
            score = 0
            for px in range(width):
                for py in range(width):
                    if food[px][py] and abs(px - radius - ox) <= radius and abs(py - radius - oy) <= radius:
                        score += 1
            if score > best_score:
                best_action, best_score = action, score
        return best_action

    def action_probs(self, prompts, masks, views=None) -> np.ndarray:
        if views is None:
            raise ValueError("HomeostaticPolicy needs structured views")
        masks = np.asarray(masks, dtype=np.float64)
        probs = np.zeros_like(masks)
        for i, view in enumerate(views):
            probs[i, self.choose(view)] = 1.0
            signal_ids = [row["id"] for row in view["action_table"] if row["name"].startswith("signal_")]
            legal_signals = [a for a in signal_ids if masks[i, a] > 0]
            if self.signal_prob > 0 and legal_signals:
                probs[i] *= 1.0 - self.signal_prob
                probs[i, legal_signals] += self.signal_prob / len(legal_signals)
        return _normalize_rows(probs, masks)


class CalibrationPolicy(HomeostaticPolicy):
    """Fixed scripted reference used to calibrate the V2 ecology (``docs/V2_CALIBRATION_MEMO.md``).

    Built on :class:`HomeostaticPolicy` with three fixed changes:

    * reproduces whenever ``reproduce`` is legal (energy >= birth_threshold, off cooldown);
    * forages up to ``forage_ceiling``; the default (``None``) is the view's ``max_energy``,
      so the agent never idles while it can still gain energy;
    * emits a uniformly chosen legal signal with fixed probability ``signal_prob``
      (default 0.02), so the ecology has to absorb the cost of signalling.

    It is a competent-but-simple reference for calibration, not a model of LLM behaviour.
    Its parameters are part of the calibration protocol and should stay fixed across runs.
    """

    def __init__(self, forage_ceiling: Optional[float] = None, signal_prob: float = 0.02) -> None:
        super().__init__(forage_ceiling=forage_ceiling, reproduce_when_legal=True, signal_prob=signal_prob)
        self._ceiling_from_view = forage_ceiling is None

    def choose(self, view: Dict[str, object]) -> int:
        if self._ceiling_from_view:
            self.forage_ceiling = float(view["max_energy"])
        return super().choose(view)


class EpsilonNoisyPolicy(Policy):
    """Mix a base policy with uniform-over-legal noise: ``(1 - epsilon) * base + epsilon * uniform``.

    Used for graded-selection checks. ``epsilon = 0`` returns the base probabilities unchanged.
    """

    def __init__(self, base: Policy, epsilon: float) -> None:
        if not 0.0 <= float(epsilon) <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        self.base = base
        self.epsilon = float(epsilon)

    def action_probs(self, prompts, masks, views=None) -> np.ndarray:
        probs = self.base.action_probs(prompts, masks, views=views)
        if self.epsilon == 0.0:
            return probs
        uniform = RandomPolicy().action_probs(prompts, masks)
        return _normalize_rows((1.0 - self.epsilon) * probs + self.epsilon * uniform, masks)


LogitsFn = Callable[[List[str]], np.ndarray]


class LLMLogitPolicy(Policy):
    """Scores each action label's next-token logit after the prompt, renormalized over legal actions.

    ``logits_fn(prompts) -> (batch, vocab)`` next-token logits; ``label_token_ids[i]`` is the
    token id of action ``i``'s label. The policy sees text only: ``views`` is ignored.

    Use :meth:`from_pretrained` to build ``logits_fn`` from a Hugging Face causal LM.
    torch / transformers / peft are imported only inside that method.
    """

    def __init__(self, logits_fn: LogitsFn, label_token_ids: Sequence[int], temperature: float = 1.0) -> None:
        self.logits_fn = logits_fn
        self.label_token_ids = np.asarray(label_token_ids, dtype=int)
        self.temperature = float(temperature)

    def action_probs(self, prompts, masks, views=None) -> np.ndarray:
        del views  # text only
        masks = np.asarray(masks, dtype=np.float64)
        if masks.shape[1] != len(self.label_token_ids):
            raise ValueError("mask width does not match the number of action labels")
        logits = np.asarray(self.logits_fn(list(prompts)), dtype=np.float64)
        scores = logits[:, self.label_token_ids] / self.temperature
        scores = np.where(masks > 0, scores, -np.inf)
        scores -= scores.max(axis=1, keepdims=True)
        probs = np.exp(scores)
        return _normalize_rows(probs, masks)

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        action_labels: Sequence[str],
        label_prefix: str = " ",
        adapter_path: Optional[str] = None,
        device: str = "cpu",
        temperature: float = 1.0,
    ) -> "LLMLogitPolicy":
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - exercised only without the deps
            raise ImportError(
                "LLMLogitPolicy.from_pretrained needs the optional packages 'torch' and 'transformers'"
            ) from exc
        import torch

        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path).to(device)
        if adapter_path is not None:
            try:
                from peft import PeftModel
            except ImportError as exc:  # pragma: no cover
                raise ImportError("Loading an adapter needs the optional package 'peft'") from exc
            model = PeftModel.from_pretrained(model, adapter_path)
        model.eval()

        token_ids = []
        for label in action_labels:
            ids = tokenizer.encode(label_prefix + label, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"Action label {label!r} is not a single token for this tokenizer: {ids}")
            token_ids.append(ids[0])

        def logits_fn(prompts: List[str]) -> np.ndarray:
            batch = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                out = model(**batch)
            return out.logits[:, -1, :].float().cpu().numpy()

        return cls(logits_fn=logits_fn, label_token_ids=token_ids, temperature=temperature)


POLICIES = {"random": RandomPolicy, "homeostatic": HomeostaticPolicy, "calibration": CalibrationPolicy}


def build_policy(spec: Dict[str, object]) -> Policy:
    name = str(spec.get("name", "homeostatic"))
    kwargs = dict(spec.get("kwargs", {}))
    if name == "llm_logit":
        return LLMLogitPolicy.from_pretrained(**kwargs)
    if name not in POLICIES:
        raise KeyError(f"Unknown policy: {name}")
    return POLICIES[name](**kwargs)
