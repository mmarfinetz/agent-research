"""LLM action scoring for Viability World II: prompt format, label tokens, and two backends.

The policy turns each agent's rendered observation into a chat prompt, runs one forward
pass under the agent's LoRA adapter, and reads the next-token distribution at the
position where the action label is generated. Design and measurements are in
``docs/V2_LLM_POLICY.md``.

Pieces
------
* :func:`select_label_tokens` picks, per action label, a variant (with or without a
  leading space) that is exactly one token, and checks the ids are distinct.
* :func:`build_chat_prompt` applies the tokenizer's chat template with the rendered
  observation as the user turn and opens the assistant turn with a fixed prefix
  (``"Action:"``), so the next token is the action label.
* :func:`scores_from_label_logprobs` masks illegal actions, renormalises over the legal
  ones, and returns the diagnostics that renormalisation would otherwise hide
  (probability mass that the full vocabulary puts on label tokens).
* :class:`TransformersScorer` (reference; ``torch``/``transformers``/``peft``) and
  :class:`VLLMScorer` (production; ``vllm``) both return full-vocabulary
  log-probabilities of the label tokens for a batch of token-id prompts, each prompt
  with its own adapter.

Every heavy dependency is imported inside the function or class that needs it, so this
module imports with numpy only.
"""

from __future__ import annotations

import multiprocessing
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

ASSISTANT_PREFIX = "Action:"
BASE_ADAPTER = None  # a genome id of None scores with the base model


# ---------------------------------------------------------------- tokenization
@dataclass
class LabelTokens:
    labels: List[str]
    texts: List[str]  # the exact string scored for each label (e.g. " N" or "0")
    token_ids: List[int]
    mode: str


def select_label_tokens(tokenizer, labels: Sequence[str], mode: str = "auto_space") -> LabelTokens:
    """Choose a single-token text for every action label.

    ``mode``:
      * ``"auto_space"`` (default): ``" " + label`` if that is one token, else ``label``.
        After ``"Action:"`` a letter is naturally written with a leading space; Qwen2.5
        splits digits into separate tokens, so ``" 0"`` is two tokens and the digit
        labels are scored without the space.
      * ``"space"``: always ``" " + label``. ``"no_space"``: always ``label``.

    Raises ``ValueError`` if any chosen text is not exactly one token or two labels share
    a token id.
    """
    if mode not in ("auto_space", "space", "no_space"):
        raise ValueError(f"Unknown label mode {mode!r}")
    texts, ids = [], []
    for label in labels:
        candidates = {"auto_space": [" " + label, label], "space": [" " + label], "no_space": [label]}[mode]
        chosen = None
        for text in candidates:
            enc = tokenizer.encode(text, add_special_tokens=False)
            if len(enc) == 1:
                chosen = (text, int(enc[0]))
                break
        if chosen is None:
            raise ValueError(f"No single-token variant of label {label!r} in mode {mode!r}")
        texts.append(chosen[0])
        ids.append(chosen[1])
    if len(set(ids)) != len(ids):
        raise ValueError(f"Action labels share token ids: {dict(zip(labels, ids))}")
    return LabelTokens(labels=list(labels), texts=texts, token_ids=ids, mode=mode)


def strip_trailing_prefix(rendered: str, prefix: str = ASSISTANT_PREFIX) -> str:
    """Drop the renderer's final ``Action:`` line; the assistant turn supplies it."""
    text = rendered.rstrip()
    if text.endswith(prefix):
        text = text[: -len(prefix)].rstrip()
    return text


def build_chat_prompt(tokenizer, rendered: str, assistant_prefix: str = ASSISTANT_PREFIX,
                      system_prompt: Optional[str] = None) -> str:
    """Chat-template text whose next token is the action label.

    The rendered observation is the user turn. ``system_prompt=None`` keeps the
    template's own default (for Qwen2.5 this inserts its default system message).
    """
    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": strip_trailing_prefix(rendered, assistant_prefix)})
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return text + assistant_prefix


# ---------------------------------------------------------------- probabilities
def scores_from_label_logprobs(label_logprobs: np.ndarray, masks: np.ndarray,
                               temperature: float = 1.0) -> Dict[str, np.ndarray]:
    """Masked, renormalised action probabilities plus format diagnostics.

    ``label_logprobs[b, k]`` is the full-vocabulary log-probability of label ``k``'s token
    (equivalently the raw logit minus the log-partition over the vocabulary; softmax over
    labels is unchanged by that constant). Returns:

    * ``probs``: softmax over legal labels of ``label_logprobs / temperature``; 0 elsewhere.
    * ``entropy``: entropy (nats) of ``probs``.
    * ``label_mass``: sum over **all** labels of ``exp(label_logprobs)``.
    * ``legal_mass``: the same sum over legal labels only.
    """
    lp = np.asarray(label_logprobs, dtype=np.float64)
    masks = np.asarray(masks, dtype=np.float64)
    if lp.shape != masks.shape:
        raise ValueError(f"label_logprobs {lp.shape} and masks {masks.shape} differ in shape")
    if np.any(masks.sum(axis=1) <= 0):
        raise ValueError("every row needs at least one legal action")
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    legal = masks > 0
    scores = np.where(legal, lp / temperature, -np.inf)
    scores = scores - scores.max(axis=1, keepdims=True)
    expd = np.where(legal, np.exp(scores), 0.0)
    probs = expd / expd.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        plogp = np.where(probs > 0, probs * np.log(probs), 0.0)
    full = np.exp(lp)
    return {
        "probs": probs,
        "entropy": -plogp.sum(axis=1),
        "label_mass": full.sum(axis=1),
        "legal_mass": np.where(legal, full, 0.0).sum(axis=1),
    }


def log_softmax_rows(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    m = logits.max(axis=1, keepdims=True)
    return logits - (m + np.log(np.exp(logits - m).sum(axis=1, keepdims=True)))


# ------------------------------------------------------------------- backends
@dataclass
class ScoreResult:
    label_logprobs: np.ndarray  # (B, K) full-vocabulary log-probs of label tokens
    extra_logprobs: np.ndarray  # (B, E) same for diagnostic tokens (e.g. the bare space)
    label_logits: Optional[np.ndarray] = None  # (B, K) raw logits (reference backend only)
    hidden: Optional[np.ndarray] = None  # (B, L, H) residual stream at the last prompt token
    cached_tokens: Optional[np.ndarray] = None  # (B,) prefix-cache hits (vLLM only)
    prompt_tokens: Optional[np.ndarray] = None  # (B,)
    seconds: float = 0.0


class _AdapterSync:
    """Shared bookkeeping: which genome adapters are registered with a backend."""

    def __init__(self) -> None:
        self.registered: Dict[str, str] = {}
        self.added = 0
        self.removed = 0

    def sync(self, live: Dict[str, str]) -> Tuple[List[str], List[str]]:
        new = [g for g in live if g not in self.registered]
        dead = [g for g in self.registered if g not in live]
        return new, dead


class TransformersScorer:
    """Reference backend: Hugging Face model + PEFT multi-adapter, mixed-adapter batches.

    Each genome adapter is loaded under its genome id with ``PeftModel.load_adapter``;
    a batch mixing adapters is run in one forward pass with PEFT's ``adapter_names``
    argument (``"__base__"`` for prompts without a genome). Batches are left-padded with
    explicit ``position_ids`` so padding does not shift positions.

    Hidden-state capture: with ``capture_layers`` set, the last-token residual stream
    **before the final norm** is returned for every listed ``l`` (``HIDDEN_CONVENTION``):
    0 = embedding output, ``l`` = output of decoder layer ``l``. Hugging Face's
    ``hidden_states[-1]`` is the final-norm *output* (measured: ``lm_head`` of it equals
    the logits exactly; analysis/llm_cpu_checks/results.json), so for ``l`` = number of
    layers the input to the final norm is taken with a forward pre-hook instead.
    """

    def __init__(self, model_name: str, label_ids: Sequence[int], extra_ids: Sequence[int] = (),
                 device: str = "cpu", dtype: str = "float32", lora_rank: int = 8,
                 target_modules: Sequence[str] = ("q_proj", "v_proj"),
                 capture_layers: Optional[Sequence[int]] = None, max_batch: int = 16,
                 tokenizer=None) -> None:
        try:
            import torch
            from peft import LoraConfig, get_peft_model
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - exercised only without the deps
            raise ImportError("TransformersScorer needs the optional packages torch, transformers and peft") from exc
        self.torch = torch
        self.device = device
        self.tokenizer = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(model_name)
        torch_dtype = getattr(torch, dtype)
        base = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch_dtype).to(device)
        base.eval()
        # An identity "anchor" adapter (lora_B = 0) so the PeftModel exists before any genome.
        anchor = LoraConfig(r=lora_rank, lora_alpha=2 * lora_rank, target_modules=list(target_modules),
                            lora_dropout=0.0, bias="none", init_lora_weights=True, task_type="CAUSAL_LM")
        self.model = get_peft_model(base, anchor, adapter_name="_anchor")
        self.model.eval()
        self.label_ids = [int(i) for i in label_ids]
        self.extra_ids = [int(i) for i in extra_ids]
        self.capture_layers = list(capture_layers) if capture_layers else None
        self.max_batch = int(max_batch)
        self.adapters = _AdapterSync()
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        self.num_layers = int(base.config.num_hidden_layers)
        self._prenorm_last = None
        if self.capture_layers is not None:
            bad = [l for l in self.capture_layers if not 0 <= int(l) <= self.num_layers]
            if bad:
                raise ValueError(f"capture_layers {bad} outside 0..{self.num_layers}")
            final_norm = base.model.norm

            def _grab(_module, inputs):
                self._prenorm_last = inputs[0]

            final_norm.register_forward_pre_hook(_grab)

    def sync_adapters(self, live: Dict[str, str]) -> None:
        new, dead = self.adapters.sync(live)
        for gid in dead:
            self.model.delete_adapter(gid)
            del self.adapters.registered[gid]
            self.adapters.removed += 1
        for gid in new:
            self.model.load_adapter(live[gid], adapter_name=gid, is_trainable=False)
            self.adapters.registered[gid] = live[gid]
            self.adapters.added += 1

    def score(self, token_ids: List[List[int]], adapters: List[Optional[str]]) -> ScoreResult:
        torch = self.torch
        t0 = time.perf_counter()
        lp_rows, ex_rows, logit_rows, hid_rows = [], [], [], []
        for start in range(0, len(token_ids), self.max_batch):
            ids = token_ids[start:start + self.max_batch]
            names = ["__base__" if a is None else a for a in adapters[start:start + self.max_batch]]
            width = max(len(x) for x in ids)
            input_ids = torch.full((len(ids), width), self.pad_id, dtype=torch.long)
            mask = torch.zeros((len(ids), width), dtype=torch.long)
            for i, row in enumerate(ids):
                input_ids[i, width - len(row):] = torch.tensor(row, dtype=torch.long)
                mask[i, width - len(row):] = 1
            position_ids = (mask.cumsum(dim=1) - 1).clamp(min=0)
            with torch.no_grad():
                out = self.model(
                    input_ids=input_ids.to(self.device), attention_mask=mask.to(self.device),
                    position_ids=position_ids.to(self.device), adapter_names=names,
                    output_hidden_states=self.capture_layers is not None, use_cache=False,
                    logits_to_keep=1,  # only the last position is scored; skips the lm_head on the rest
                )
            logits = out.logits[:, -1, :].float()
            logz = torch.logsumexp(logits, dim=-1, keepdim=True)
            lp = (logits - logz).double().cpu().numpy()
            lp_rows.append(lp[:, self.label_ids])
            ex_rows.append(lp[:, self.extra_ids] if self.extra_ids else np.zeros((len(ids), 0)))
            logit_rows.append(logits[:, self.label_ids].double().cpu().numpy())
            if self.capture_layers is not None:
                hs = out.hidden_states
                layer_out = lambda l: self._prenorm_last if int(l) == self.num_layers else hs[int(l)]
                hid_rows.append(np.stack([layer_out(l)[:, -1, :].float().cpu().numpy() for l in self.capture_layers],
                                         axis=1))
        return ScoreResult(
            label_logprobs=np.concatenate(lp_rows), extra_logprobs=np.concatenate(ex_rows),
            label_logits=np.concatenate(logit_rows),
            hidden=np.concatenate(hid_rows) if hid_rows else None,
            prompt_tokens=np.array([len(x) for x in token_ids]),
            seconds=time.perf_counter() - t0,
        )

    def close(self) -> None:
        """Nothing to stop: the model runs in this process."""


def stop_processes(procs, timeout: float = 5.0) -> list:
    """Terminate, then kill, every process in ``procs`` that is still alive. Returns those it had to stop."""
    left = [p for p in procs if p.is_alive()]
    for p in left:
        p.terminate()
    deadline = time.monotonic() + timeout
    for p in left:
        p.join(max(0.0, deadline - time.monotonic()))
    for p in left:
        if p.is_alive():
            p.kill()
            p.join(timeout)
    return left


class VLLMScorer:
    """Production backend: one vLLM engine with LoRA and prefix caching.

    Log-probability method (verified against the installed vLLM's source; see the docs):
    each request is ``SamplingParams(max_tokens=1, logprob_token_ids=<label ids + extra
    ids>)`` with the engine in ``logprobs_mode="raw_logprobs"``. vLLM then returns, for
    the single generated position, ``log_softmax(raw_logits)`` over the **full**
    vocabulary gathered at exactly the requested ids (plus the sampled token), so every
    label gets an exact value, not just those in a top-k. The sampled token itself is
    ignored; actions are sampled by the harness from the returned probabilities.

    Adapters are registered with ``llm.llm_engine.add_lora`` when a genome first appears
    and removed with ``remove_lora`` when it is no longer live; each genome keeps its own
    ``lora_int_id`` (never reused, since vLLM rejects reuse of an id for another path).

    Call :meth:`close` when done. vLLM runs its engine in a child process and otherwise stops it only from a
    cleanup hook while Python exits. On Colab on 2026-12-21 a finished lineage run got stuck at exit before that
    hook ran, and blocked the next run until its engine was stopped by hand.
    """

    def __init__(self, model_name: str, label_ids: Sequence[int], extra_ids: Sequence[int] = (),
                 max_loras: int = 16, max_lora_rank: int = 8, max_model_len: int = 4096,
                 gpu_memory_utilization: float = 0.85, dtype: str = "bfloat16", seed: int = 0,
                 enable_prefix_caching: bool = True, enforce_eager: bool = False,
                 tokenizer=None, **engine_kwargs) -> None:
        try:
            from vllm import LLM, SamplingParams
            from vllm.lora.request import LoRARequest
        except ImportError as exc:  # pragma: no cover - exercised only without the deps
            raise ImportError("VLLMScorer needs the optional package vllm") from exc
        self._LoRARequest = LoRARequest
        self.label_ids = [int(i) for i in label_ids]
        self.extra_ids = [int(i) for i in extra_ids]
        already_running = multiprocessing.active_children()
        self.llm = LLM(
            model=model_name, enable_lora=True, max_loras=int(max_loras), max_lora_rank=int(max_lora_rank),
            max_cpu_loras=int(max_loras), enable_prefix_caching=bool(enable_prefix_caching),
            logprobs_mode="raw_logprobs", max_model_len=int(max_model_len),
            gpu_memory_utilization=float(gpu_memory_utilization), dtype=dtype, seed=int(seed),
            enforce_eager=bool(enforce_eager), **engine_kwargs,
        )
        self._engine_procs = [p for p in multiprocessing.active_children() if p not in already_running]
        self._closed = False
        self.tokenizer = tokenizer if tokenizer is not None else self.llm.get_tokenizer()
        self.params = SamplingParams(
            max_tokens=1, temperature=0.0, logprob_token_ids=self.label_ids + self.extra_ids, detokenize=False,
        )
        self.adapters = _AdapterSync()
        self.requests: Dict[str, object] = {}
        self.max_loras = int(max_loras)

    @staticmethod
    def lora_int_id(genome_id: str) -> int:
        return int(genome_id.lstrip("g")) + 1

    def sync_adapters(self, live: Dict[str, str]) -> None:
        new, dead = self.adapters.sync(live)
        engine = self.llm.llm_engine
        for gid in dead:
            engine.remove_lora(self.requests[gid].lora_int_id)
            del self.requests[gid]
            del self.adapters.registered[gid]
            self.adapters.removed += 1
        if len(self.adapters.registered) + len(new) > self.max_loras:
            raise RuntimeError(f"{len(self.adapters.registered) + len(new)} live adapters exceed max_loras={self.max_loras}")
        for gid in new:
            req = self._LoRARequest(lora_name=gid, lora_int_id=self.lora_int_id(gid), lora_path=str(live[gid]))
            engine.add_lora(req)
            self.requests[gid] = req
            self.adapters.registered[gid] = live[gid]
            self.adapters.added += 1

    def registered_engine_ids(self) -> set:
        return set(self.llm.llm_engine.list_loras())

    def close(self, timeout: float = 30.0) -> None:
        """Stop the engine process and free its GPU memory. The scorer cannot be used afterwards.

        Uses vLLM's own shutdown (SIGTERM, then SIGKILL after ``timeout`` seconds), then makes sure no engine
        process is left. Never raises, so it cannot turn a finished run into a failed one. Safe to call twice.
        """
        if self._closed:
            return
        self._closed = True
        try:
            self.llm.llm_engine.engine_core.shutdown(timeout=timeout)
        except Exception as exc:
            print(f"WARNING: vLLM engine shutdown failed ({type(exc).__name__}: {exc})", file=sys.stderr, flush=True)
        left = stop_processes(self._engine_procs)
        if left:
            print(f"WARNING: stopped {len(left)} vLLM engine process(es) that outlived shutdown",
                  file=sys.stderr, flush=True)

    def score(self, token_ids: List[List[int]], adapters: List[Optional[str]]) -> ScoreResult:
        t0 = time.perf_counter()
        prompts = [{"prompt_token_ids": list(map(int, ids))} for ids in token_ids]
        loras = [None if a is None else self.requests[a] for a in adapters]
        outputs = self.llm.generate(prompts, self.params, lora_request=loras, use_tqdm=False)
        k, e = len(self.label_ids), len(self.extra_ids)
        lp = np.full((len(outputs), k), -np.inf)
        ex = np.full((len(outputs), e), -np.inf)
        cached = np.zeros(len(outputs), dtype=np.int64)
        for i, out in enumerate(outputs):
            row = out.outputs[0].logprobs[0]
            for j, tid in enumerate(self.label_ids):
                lp[i, j] = row[tid].logprob
            for j, tid in enumerate(self.extra_ids):
                ex[i, j] = row[tid].logprob
            cached[i] = out.num_cached_tokens or 0
        return ScoreResult(
            label_logprobs=lp, extra_logprobs=ex, cached_tokens=cached,
            prompt_tokens=np.array([len(x) for x in token_ids]), seconds=time.perf_counter() - t0,
        )


# ------------------------------------------------------------------ factory
@dataclass
class LLMPolicyConfig:
    backend: str = "transformers"  # "transformers" | "vllm"
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    label_mode: str = "auto_space"
    assistant_prefix: str = ASSISTANT_PREFIX
    system_prompt: Optional[str] = None
    temperature: float = 1.0
    extra_tokens: Tuple[str, ...] = (" ",)  # diagnostic: mass on a bare space after "Action:"
    backend_kwargs: Dict[str, object] = field(default_factory=dict)


def build_scorer_and_tokens(cfg: LLMPolicyConfig, action_labels: Sequence[str]):
    """Load the tokenizer, choose label tokens, and construct the requested backend."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover
        raise ImportError("The LLM policy needs the optional package transformers") from exc
    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    labels = select_label_tokens(tokenizer, action_labels, cfg.label_mode)
    extra_ids = []
    for text in cfg.extra_tokens:
        enc = tokenizer.encode(text, add_special_tokens=False)
        if len(enc) == 1 and enc[0] not in labels.token_ids:
            extra_ids.append(int(enc[0]))
    kwargs = dict(cfg.backend_kwargs)
    if cfg.backend == "transformers":
        scorer = TransformersScorer(cfg.model, labels.token_ids, extra_ids, tokenizer=tokenizer, **kwargs)
    elif cfg.backend == "vllm":
        scorer = VLLMScorer(cfg.model, labels.token_ids, extra_ids, tokenizer=tokenizer, **kwargs)
    else:
        raise ValueError(f"Unknown LLM backend {cfg.backend!r}")
    return tokenizer, labels, extra_ids, scorer


# ------------------------------------------------------------ hidden states
HIDDEN_CONVENTION = "pre_final_norm_residual"


class HiddenStateWriter:
    """Writes captured activations: one compressed ``.npz`` per step.

    File ``<root>/<run_id>/step_<global_step:07d>.npz`` holds ``hidden`` (float16,
    ``[agents, layers, hidden]``), ``uids``, ``layers``, ``genome_ids`` and ``convention``
    (one entry per layer; ``HIDDEN_CONVENTION`` for everything ``TransformersScorer``
    captures), so each row is keyed by (run, step, agent uid).
    """

    def __init__(self, root: Path, run_id: str, layers: Sequence[int], dtype: str = "float16",
                 convention: str = HIDDEN_CONVENTION) -> None:
        self.convention = str(convention)
        self.dir = Path(root) / run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.layers = np.asarray(list(layers), dtype=np.int32)
        self.dtype = np.dtype(dtype)
        self.bytes_written = 0
        self.agent_steps = 0
        self.files = 0

    def write(self, global_step: int, uids: Sequence[int], genome_ids: Sequence[Optional[str]],
              hidden: np.ndarray) -> Path:
        path = self.dir / f"step_{int(global_step):07d}.npz"
        np.savez_compressed(
            path, hidden=np.asarray(hidden).astype(self.dtype), uids=np.asarray(uids, dtype=np.int64),
            layers=self.layers, genome_ids=np.asarray([g or "" for g in genome_ids]),
            convention=np.asarray([self.convention] * len(self.layers)),
        )
        self.bytes_written += path.stat().st_size
        self.agent_steps += len(uids)
        self.files += 1
        return path

    def bytes_per_agent_step(self) -> float:
        return self.bytes_written / self.agent_steps if self.agent_steps else float("nan")


AdapterPathFn = Callable[[str], str]
