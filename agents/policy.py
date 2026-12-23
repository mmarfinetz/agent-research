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
    """Mix a base policy with uniform noise: ``(1 - epsilon) * base + epsilon * uniform``.

    The uniform part covers the legal actions, or only the legal actions in
    ``noise_action_ids`` when given (e.g. movement only, or everything except share). If a
    row has no legal action in that set, the row is the base distribution unchanged.
    Used for graded-selection checks. ``epsilon = 0`` returns the base probabilities unchanged.
    """

    def __init__(self, base: Policy, epsilon: float, noise_action_ids: Optional[Sequence[int]] = None) -> None:
        if not 0.0 <= float(epsilon) <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        self.base = base
        self.epsilon = float(epsilon)
        self.noise_action_ids = None if noise_action_ids is None else sorted({int(a) for a in noise_action_ids})

    def action_probs(self, prompts, masks, views=None) -> np.ndarray:
        probs = self.base.action_probs(prompts, masks, views=views)
        if self.epsilon == 0.0:
            return probs
        masks = np.asarray(masks, dtype=np.float64)
        noise_mask = (masks > 0).astype(np.float64)
        if self.noise_action_ids is not None:
            allowed = np.zeros(masks.shape[1], dtype=np.float64)
            allowed[[a for a in self.noise_action_ids if a < masks.shape[1]]] = 1.0
            noise_mask = noise_mask * allowed
        counts = noise_mask.sum(axis=1, keepdims=True)
        uniform = np.divide(noise_mask, counts, out=np.zeros_like(noise_mask), where=counts > 0)
        eps = np.where(counts > 0, self.epsilon, 0.0)
        return _normalize_rows((1.0 - eps) * probs + eps * uniform, masks)


LogitsFn = Callable[[List[str]], np.ndarray]


class LLMLogitPolicy(Policy):
    """Action probabilities from an LLM's next-token distribution at the action-label position.

    The policy sees text only: ``views`` is always ignored. Two ways to build it:

    * ``LLMLogitPolicy(logits_fn, label_token_ids)``: ``logits_fn(prompts) -> (batch, vocab)``
      next-token logits for the given prompt strings (used by the CPU tests).
    * ``LLMLogitPolicy.from_pretrained(model, action_labels, backend="transformers"|"vllm")``:
      a scorer from :mod:`agents.llm_policy` that applies the chat template, runs each
      prompt under its agent's LoRA adapter (``genome_ids``), and returns full-vocabulary
      log-probabilities of the label tokens.

    Probabilities: label scores are masked to legal actions and renormalised with a
    softmax (temperature ``temperature``). ``last_diagnostics`` keeps, per row, the raw
    label log-probabilities, the full-vocabulary mass on all label tokens and on legal
    ones, the entropy of the returned distribution, and extra diagnostic token log-probs,
    so a model that ignores the format is visible in the logs.

    Genome adapters: the runner calls :meth:`attach_genome_source` with functions that
    materialise a genome's adapter directory and release a dead genome. On each call the
    policy registers adapters of genome ids it has not seen and unregisters (then
    releases) ids no longer live. A genome id is never shared by two agents.
    """

    def __init__(self, logits_fn: Optional[LogitsFn] = None, label_token_ids: Sequence[int] = (),
                 temperature: float = 1.0, scorer=None, tokenizer=None, label_texts: Optional[Sequence[str]] = None,
                 extra_token_ids: Sequence[int] = (), assistant_prefix: str = "Action:",
                 system_prompt: Optional[str] = None, capture_hidden: bool = False) -> None:
        if (logits_fn is None) == (scorer is None):
            raise ValueError("Give exactly one of logits_fn or scorer")
        self.logits_fn = logits_fn
        self.scorer = scorer
        self.tokenizer = tokenizer
        self.label_token_ids = np.asarray(label_token_ids, dtype=int)
        self.label_texts = list(label_texts) if label_texts is not None else None
        self.extra_token_ids = [int(i) for i in extra_token_ids]
        self.temperature = float(temperature)
        self.assistant_prefix = assistant_prefix
        self.system_prompt = system_prompt
        self.capture_hidden = bool(capture_hidden)
        self.uses_genomes = scorer is not None
        self._adapter_path_fn = None
        self._release_fn = None
        self.last_diagnostics: Optional[Dict[str, np.ndarray]] = None
        self.last_hidden: Optional[np.ndarray] = None
        self.last_score = None

    def attach_genome_source(self, adapter_path_fn, release_fn=None) -> None:
        self._adapter_path_fn = adapter_path_fn
        self._release_fn = release_fn

    def close(self) -> None:
        """Release the scorer's engine, if it has one to release (see ``VLLMScorer.close``)."""
        close = getattr(self.scorer, "close", None)
        if close is not None:
            close()

    def _sync_adapters(self, genome_ids: Sequence[Optional[str]]) -> None:
        if self._adapter_path_fn is None:
            if any(g is not None for g in genome_ids):
                raise RuntimeError("genome_ids given but no genome source attached")
            return
        live = {g: str(self._adapter_path_fn(g)) for g in dict.fromkeys(genome_ids) if g is not None}
        before = set(self.scorer.adapters.registered)
        self.scorer.sync_adapters(live)
        if self._release_fn is not None:
            for gid in sorted(before - set(live)):
                self._release_fn(gid)

    def chat_token_ids(self, prompts: Sequence[str]) -> List[List[int]]:
        from agents.llm_policy import build_chat_prompt

        texts = [build_chat_prompt(self.tokenizer, p, self.assistant_prefix, self.system_prompt) for p in prompts]
        return [self.tokenizer.encode(t, add_special_tokens=False) for t in texts]

    def action_probs(self, prompts, masks, views=None, genome_ids=None) -> np.ndarray:
        from agents.llm_policy import log_softmax_rows, scores_from_label_logprobs

        del views  # text only
        masks = np.asarray(masks, dtype=np.float64)
        if masks.shape[1] != len(self.label_token_ids):
            raise ValueError("mask width does not match the number of action labels")
        prompts = list(prompts)
        label_logits = None
        extra = np.zeros((len(prompts), 0))
        if self.scorer is None:
            logits = np.asarray(self.logits_fn(prompts), dtype=np.float64)
            lp_full = log_softmax_rows(logits)
            label_lp = lp_full[:, self.label_token_ids]
            label_logits = logits[:, self.label_token_ids]
            if self.extra_token_ids:
                extra = lp_full[:, self.extra_token_ids]
            self.last_score = None
            self.last_hidden = None
        else:
            gids = list(genome_ids) if genome_ids is not None else [None] * len(prompts)
            if len(gids) != len(prompts):
                raise ValueError("genome_ids must align with prompts")
            self._sync_adapters(gids)
            result = self.scorer.score(self.chat_token_ids(prompts), gids)
            label_lp, extra, label_logits = result.label_logprobs, result.extra_logprobs, result.label_logits
            self.last_score = result
            self.last_hidden = result.hidden
        diag = scores_from_label_logprobs(label_lp, masks, self.temperature)
        diag["label_logprobs"] = label_lp
        diag["extra_logprobs"] = extra
        diag["label_logits"] = label_logits
        self.last_diagnostics = diag
        return diag["probs"]

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        action_labels: Sequence[str],
        backend: str = "transformers",
        label_mode: str = "auto_space",
        temperature: float = 1.0,
        system_prompt: Optional[str] = None,
        backend_kwargs: Optional[Dict[str, object]] = None,
        capture_layers: Optional[Sequence[int]] = None,
        device: Optional[str] = None,
    ) -> "LLMLogitPolicy":
        """Build the policy on the ``transformers`` reference or the ``vllm`` backend.

        Optional dependencies are imported here; without them this raises ImportError.
        """
        from agents.llm_policy import LLMPolicyConfig, build_scorer_and_tokens

        kwargs = dict(backend_kwargs or {})
        if device is not None:
            kwargs["device"] = device
        if capture_layers:
            if backend != "transformers":
                raise ValueError("Hidden-state capture is only implemented on the transformers backend")
            kwargs["capture_layers"] = list(capture_layers)
        cfg = LLMPolicyConfig(backend=backend, model=model_name_or_path, label_mode=label_mode,
                              system_prompt=system_prompt, temperature=temperature, backend_kwargs=kwargs)
        tokenizer, labels, extra_ids, scorer = build_scorer_and_tokens(cfg, action_labels)
        return cls(scorer=scorer, tokenizer=tokenizer, label_token_ids=labels.token_ids, label_texts=labels.texts,
                   extra_token_ids=extra_ids, temperature=temperature, system_prompt=system_prompt,
                   capture_hidden=bool(capture_layers))


POLICIES = {"random": RandomPolicy, "homeostatic": HomeostaticPolicy, "calibration": CalibrationPolicy}


def build_policy(spec: Dict[str, object]) -> Policy:
    name = str(spec.get("name", "homeostatic"))
    kwargs = dict(spec.get("kwargs", {}))
    if name == "llm_logit":
        return LLMLogitPolicy.from_pretrained(**kwargs)
    if name not in POLICIES:
        raise KeyError(f"Unknown policy: {name}")
    return POLICIES[name](**kwargs)
