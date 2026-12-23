"""LoRA genome backend for Viability World II.

Each agent's genome is a LoRA adapter on a shared base model. A genome is stored as a
**seed chain**: the founder seed followed by one mutation seed per generation. The
adapter tensors are a pure function of (base-model shapes, backend config, seed chain),
so any genome can be rebuilt exactly by replaying its chain. Tensors are only
materialised when needed:

* in memory, through an LRU cache keyed by the seed chain (a child is built from its
  cached parent with one mutation step instead of a full replay; both give bitwise
  identical float32 tensors because the operations and their order are the same);
* on disk, as a PEFT-format adapter directory (``adapter_config.json`` +
  ``adapter_model.safetensors``) under ``<adapter_dir>/<genome_id>/``, written on demand
  by :meth:`LoRAGenomeBackend.materialize` and deleted by :meth:`release` unless
  ``keep_adapter_files`` is set.

Founder initialisation (a deliberate departure from standard LoRA)
------------------------------------------------------------------
Standard LoRA initialisation sets ``lora_B = 0`` so the adapter starts as the identity.
That would make every founder identical to the base model and to each other. Here both
``lora_A`` and ``lora_B`` of a founder are drawn i.i.d. from ``N(0, founder_sigma^2)``,
so founders differ from each other and from the base model from step 0. The weight
delta of one module is ``(lora_alpha / lora_rank) * B @ A``.

Mutation
--------
Asexual: ``child = parent + N(0, mutation_sigma^2)`` added independently to every
element of every adapter tensor (``lora_A`` and ``lora_B`` of every target module).
Crossover is a follow-up.

Random streams
--------------
The registry passes the harness genome RNG (``np.random.RandomState``) to
:meth:`init_founder` / :meth:`mutate`; each call draws one 31-bit seed from it and
appends it to the chain. Tensor noise is drawn from ``np.random.Generator(PCG64(seed))``
in float32, tensors in sorted key order, ``lora_A`` before ``lora_B``.

Only numpy is required for the seed chains and tensors; writing adapter files needs the
optional ``safetensors`` package.
"""

from __future__ import annotations

import json
import shutil
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_TARGET_MODULES = ("q_proj", "v_proj")
_SEED_MAX = 2**31 - 1

TensorDict = "OrderedDict[str, np.ndarray]"


def module_shapes_from_config(config: Dict[str, object], target_modules: Sequence[str]) -> Dict[str, Tuple[int, int]]:
    """``{module_path: (out_features, in_features)}`` for a Llama/Qwen2-style decoder.

    ``config`` is the model's ``config.json`` as a dict. Module paths follow the Hugging
    Face module tree (``model.layers.{i}.self_attn.q_proj``), which is also what PEFT and
    vLLM use for adapter keys.
    """
    hidden = int(config["hidden_size"])
    n_heads = int(config["num_attention_heads"])
    n_kv = int(config.get("num_key_value_heads") or n_heads)
    head_dim = int(config.get("head_dim") or hidden // n_heads)
    inter = int(config.get("intermediate_size") or 0)
    n_layers = int(config["num_hidden_layers"])
    dims = {
        "q_proj": ("self_attn", n_heads * head_dim, hidden),
        "k_proj": ("self_attn", n_kv * head_dim, hidden),
        "v_proj": ("self_attn", n_kv * head_dim, hidden),
        "o_proj": ("self_attn", hidden, n_heads * head_dim),
        "gate_proj": ("mlp", inter, hidden),
        "up_proj": ("mlp", inter, hidden),
        "down_proj": ("mlp", hidden, inter),
    }
    shapes: Dict[str, Tuple[int, int]] = {}
    for layer in range(n_layers):
        for name in target_modules:
            if name not in dims:
                raise ValueError(f"Unsupported target module {name!r}; known: {sorted(dims)}")
            block, out_f, in_f = dims[name]
            if out_f <= 0 or in_f <= 0:
                raise ValueError(f"Config does not give the size of {name}")
            shapes[f"model.layers.{layer}.{block}.{name}"] = (out_f, in_f)
    return shapes


def load_hf_config(base_model: str) -> Dict[str, object]:
    """Read ``config.json`` from a local directory or the Hugging Face Hub (optional deps)."""
    path = Path(base_model)
    if path.is_dir():
        return json.loads((path / "config.json").read_text(encoding="utf-8"))
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - exercised only without the deps
        raise ImportError("Resolving a hub model name needs the optional package 'huggingface_hub'") from exc
    return json.loads(Path(hf_hub_download(base_model, "config.json")).read_text(encoding="utf-8"))


def tensor_keys(module_shapes: Dict[str, Tuple[int, int]], rank: int) -> List[Tuple[str, Tuple[int, int]]]:
    """PEFT safetensors keys and shapes, in the fixed draw order."""
    keys = []
    for module in sorted(module_shapes):
        out_f, in_f = module_shapes[module]
        keys.append((f"base_model.model.{module}.lora_A.weight", (rank, in_f)))
        keys.append((f"base_model.model.{module}.lora_B.weight", (out_f, rank)))
    return keys


def l2_distance(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray]) -> float:
    total = 0.0
    for key in a:
        diff = a[key].astype(np.float64) - b[key].astype(np.float64)
        total += float(np.dot(diff.ravel(), diff.ravel()))
    return float(np.sqrt(total))


def l2_norm(a: Dict[str, np.ndarray]) -> float:
    return float(np.sqrt(sum(float(np.dot(t.astype(np.float64).ravel(), t.astype(np.float64).ravel())) for t in a.values())))


class LoRAGenomeBackend:
    """Genome backend whose payload is a seed chain (see module docstring).

    Payload (JSON-serialisable dict)::

        {"seed_chain": [founder_seed, m1, ...], "generation": g,
         "dist_to_parent": float | None, "dist_to_founder": float}

    The distances are L2 norms over all adapter tensors, computed in float64 at creation.
    """

    def __init__(
        self,
        base_model: str = DEFAULT_BASE_MODEL,
        lora_rank: int = 8,
        lora_alpha: Optional[float] = None,
        target_modules: Sequence[str] = DEFAULT_TARGET_MODULES,
        founder_sigma: float = 0.02,
        mutation_sigma: float = 0.002,
        adapter_dir: Optional[str] = None,
        cache_size: int = 64,
        keep_adapter_files: bool = False,
        module_shapes: Optional[Dict[str, Sequence[int]]] = None,
        model_config: Optional[Dict[str, object]] = None,
        founder_base: Optional[str] = None,
    ) -> None:
        self.base_model = str(base_model)
        self.lora_rank = int(lora_rank)
        if self.lora_rank < 1:
            raise ValueError("lora_rank must be >= 1")
        self.lora_alpha = float(lora_alpha if lora_alpha is not None else 2 * self.lora_rank)
        self.target_modules = tuple(target_modules)
        self.founder_sigma = float(founder_sigma)
        self.mutation_sigma = float(mutation_sigma)
        if self.founder_sigma < 0 or self.mutation_sigma < 0:
            raise ValueError("founder_sigma and mutation_sigma must be >= 0")
        if module_shapes is None:
            config = model_config if model_config is not None else load_hf_config(self.base_model)
            module_shapes = module_shapes_from_config(config, self.target_modules)
        self.module_shapes = {k: (int(v[0]), int(v[1])) for k, v in module_shapes.items()}
        self.keys = tensor_keys(self.module_shapes, self.lora_rank)
        self.num_params = int(sum(int(np.prod(shape)) for _, shape in self.keys))
        self.adapter_dir = Path(adapter_dir) if adapter_dir is not None else None
        self.keep_adapter_files = bool(keep_adapter_files)
        self.cache_size = int(cache_size)
        self._cache: "OrderedDict[Tuple[int, ...], Dict[str, np.ndarray]]" = OrderedDict()
        self.materialized: Dict[str, Path] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.founder_base = str(founder_base) if founder_base else None
        self.founder_base_sha256: Optional[str] = None
        self._base_tensors: Optional[Dict[str, np.ndarray]] = None
        if self.founder_base:
            self._base_tensors, self.founder_base_sha256 = self._load_founder_base(Path(self.founder_base))

    def _load_founder_base(self, directory: Path) -> Tuple[Dict[str, np.ndarray], str]:
        """Load a PEFT LoRA adapter (e.g. the behaviour-cloning warm start) as the founder mean.

        It must have exactly this backend's keys, shapes, rank, alpha and target modules. Tensors are
        cast to float32. Returns the tensors and the SHA-256 of ``adapter_model.safetensors``.
        """
        try:
            from safetensors.numpy import load_file
        except ImportError as exc:  # pragma: no cover - exercised only without the deps
            raise ImportError("founder_base needs the optional package 'safetensors'") from exc
        import hashlib

        weights = directory / "adapter_model.safetensors"
        cfg = json.loads((directory / "adapter_config.json").read_text())
        if int(cfg.get("r", -1)) != self.lora_rank or float(cfg.get("lora_alpha", -1)) != self.lora_alpha:
            raise ValueError(f"founder_base rank/alpha {cfg.get('r')}/{cfg.get('lora_alpha')} != "
                             f"{self.lora_rank}/{self.lora_alpha}")
        if sorted(cfg.get("target_modules") or []) != sorted(self.target_modules):
            raise ValueError(f"founder_base target_modules {cfg.get('target_modules')} != {list(self.target_modules)}")
        raw = load_file(str(weights))
        expected = dict(self.keys)
        if set(raw) != set(expected):
            missing, extra = sorted(set(expected) - set(raw)), sorted(set(raw) - set(expected))
            raise ValueError(f"founder_base keys differ: missing {missing[:3]}..., unexpected {extra[:3]}...")
        out: Dict[str, np.ndarray] = OrderedDict()
        for key, shape in self.keys:
            arr = np.asarray(raw[key], dtype=np.float32)
            if tuple(arr.shape) != tuple(shape):
                raise ValueError(f"founder_base {key} has shape {arr.shape}, expected {shape}")
            out[key] = arr
        return out, hashlib.sha256(weights.read_bytes()).hexdigest()

    # ------------------------------------------------------------ tensors
    def _founder_tensors(self, seed: int) -> Dict[str, np.ndarray]:
        rng = np.random.Generator(np.random.PCG64(int(seed)))
        out: Dict[str, np.ndarray] = OrderedDict()
        sigma = np.float32(self.founder_sigma)
        for key, shape in self.keys:
            out[key] = rng.standard_normal(shape, dtype=np.float32) * sigma
            if self._base_tensors is not None:
                out[key] = self._base_tensors[key] + out[key]
        return out

    def _mutation_noise(self, seed: int) -> Dict[str, np.ndarray]:
        rng = np.random.Generator(np.random.PCG64(int(seed)))
        sigma = np.float32(self.mutation_sigma)
        return OrderedDict((key, rng.standard_normal(shape, dtype=np.float32) * sigma) for key, shape in self.keys)

    def _apply_mutation(self, parent: Dict[str, np.ndarray], seed: int) -> Dict[str, np.ndarray]:
        noise = self._mutation_noise(seed)
        return OrderedDict((key, parent[key] + noise[key]) for key in parent)

    def _cache_put(self, chain: Tuple[int, ...], tensors: Dict[str, np.ndarray]) -> None:
        if self.cache_size <= 0:
            return
        self._cache[chain] = tensors
        self._cache.move_to_end(chain)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    def replay(self, seed_chain: Sequence[int]) -> Dict[str, np.ndarray]:
        """Rebuild tensors from scratch by replaying the chain (no cache)."""
        chain = [int(s) for s in seed_chain]
        tensors = self._founder_tensors(chain[0])
        for seed in chain[1:]:
            tensors = self._apply_mutation(tensors, seed)
        return tensors

    def tensors(self, seed_chain: Sequence[int]) -> Dict[str, np.ndarray]:
        """Tensors for a chain, using the LRU cache (longest cached prefix, then replay)."""
        chain = tuple(int(s) for s in seed_chain)
        if chain in self._cache:
            self.cache_hits += 1
            self._cache.move_to_end(chain)
            return self._cache[chain]
        self.cache_misses += 1
        start = None
        for cut in range(len(chain) - 1, 0, -1):
            if chain[:cut] in self._cache:
                start = cut
                break
        if start is None:
            tensors = self._founder_tensors(chain[0])
            start = 1
        else:
            tensors = self._cache[chain[:start]]
        for i in range(start, len(chain)):
            tensors = self._apply_mutation(tensors, chain[i])
        self._cache_put(chain, tensors)
        return tensors

    # ------------------------------------------------- GenomeRegistry interface
    def init_founder(self, rng: np.random.RandomState) -> Dict[str, object]:
        seed = int(rng.randint(0, _SEED_MAX))
        tensors = self.tensors([seed])
        payload = {"seed_chain": [seed], "generation": 0, "dist_to_parent": None, "dist_to_founder": 0.0,
                   "norm": l2_norm(tensors)}
        if self._base_tensors is not None:
            payload["founder_base_sha256"] = self.founder_base_sha256
            payload["dist_to_founder_base"] = l2_distance(tensors, self._base_tensors)
        return payload

    def mutate(self, parent_payload: Dict[str, object], rng: np.random.RandomState) -> Dict[str, object]:
        seed = int(rng.randint(0, _SEED_MAX))
        parent_chain = [int(s) for s in parent_payload["seed_chain"]]
        chain = parent_chain + [seed]
        parent = self.tensors(parent_chain)
        child = self.tensors(chain)
        founder = self.tensors(chain[:1])
        return {
            "seed_chain": chain,
            "generation": int(parent_payload.get("generation", len(parent_chain) - 1)) + 1,
            "dist_to_parent": l2_distance(child, parent),
            "dist_to_founder": l2_distance(child, founder),
            "norm": l2_norm(child),
        }

    def payload_to_json(self, payload: Dict[str, object]) -> Dict[str, object]:
        return dict(payload)

    def payload_from_json(self, obj: Dict[str, object]) -> Dict[str, object]:
        return dict(obj)

    # ------------------------------------------------------------- adapters
    def adapter_config(self) -> Dict[str, object]:
        """PEFT ``adapter_config.json`` contents (fields read by peft and vLLM)."""
        return {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "base_model_name_or_path": self.base_model,
            "r": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": 0.0,
            "target_modules": list(self.target_modules),
            "bias": "none",
            "fan_in_fan_out": False,
            "use_rslora": False,
            "use_dora": False,
            "inference_mode": True,
            "modules_to_save": None,
        }

    def write_adapter(self, directory: Path, tensors: Dict[str, np.ndarray]) -> Path:
        try:
            from safetensors.numpy import save_file
        except ImportError as exc:  # pragma: no cover - exercised only without the deps
            raise ImportError("Writing adapters needs the optional package 'safetensors'") from exc
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, str(directory / "adapter_model.safetensors"))
        (directory / "adapter_config.json").write_text(json.dumps(self.adapter_config(), indent=1), encoding="utf-8")
        return directory

    def materialize(self, genome_id: str, payload: Dict[str, object]) -> Path:
        """Write (once) and return the PEFT adapter directory for ``genome_id``."""
        if genome_id in self.materialized and self.materialized[genome_id].exists():
            return self.materialized[genome_id]
        if self.adapter_dir is None:
            raise ValueError("LoRAGenomeBackend.adapter_dir is not set")
        path = self.write_adapter(self.adapter_dir / genome_id, self.tensors(payload["seed_chain"]))
        self.materialized[genome_id] = path
        return path

    def release(self, genome_id: str) -> None:
        """Forget the on-disk adapter of a dead genome (deleted unless keep_adapter_files)."""
        path = self.materialized.pop(genome_id, None)
        if path is not None and not self.keep_adapter_files and path.exists():
            shutil.rmtree(path)

    def describe(self) -> Dict[str, object]:
        return {
            "backend": "lora",
            "base_model": self.base_model,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "target_modules": list(self.target_modules),
            "founder_sigma": self.founder_sigma,
            "mutation_sigma": self.mutation_sigma,
            "num_params": self.num_params,
            "num_target_modules": len(self.module_shapes),
            "founder_base": self.founder_base,
            "founder_base_sha256": self.founder_base_sha256,
        }


GENOME_LOG_COLUMNS = [
    "genome_id", "parent_genome_id", "generation", "founder_seed", "seed_chain", "dist_to_parent",
    "dist_to_founder", "norm",
]


def genome_log_rows(registry) -> Iterable[Dict[str, object]]:
    """Rows for ``genomes.csv`` from a GenomeRegistry with a LoRA backend."""
    for gid in sorted(registry.genomes):
        p = registry.genomes[gid]
        yield {
            "genome_id": gid,
            "parent_genome_id": registry.parent_of.get(gid) or "",
            "generation": p["generation"],
            "founder_seed": p["seed_chain"][0],
            "seed_chain": ";".join(str(s) for s in p["seed_chain"]),
            "dist_to_parent": "" if p["dist_to_parent"] is None else p["dist_to_parent"],
            "dist_to_founder": p["dist_to_founder"],
            "norm": p["norm"],
        }
