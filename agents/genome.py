"""Heritable genomes for Viability World II.

The environment never creates genomes. It emits birth events; the harness resolves
each one through a :class:`GenomeRegistry`, which stores the child's genome and its
parent link and returns a ``genome_id`` that the harness writes back into the
environment's lineage record (``env.set_genome_id``).

Backend interface
-----------------
A backend is any object with these methods::

    init_founder(rng: np.random.RandomState) -> payload
    mutate(parent_payload, rng: np.random.RandomState) -> payload
    payload_to_json(payload) -> JSON-serializable object
    payload_from_json(obj) -> payload

``VectorGenomeBackend`` (shipped, CPU, numpy) uses a float vector with Gaussian
mutation. It exists so births can be tested end to end; the shipped policies do not
read it.

A later LoRA backend is expected to use a payload that references an adapter on disk
(e.g. ``{"adapter_path": ..., "base_model": ...}``): ``init_founder`` writes or
selects a founder adapter, ``mutate`` writes a perturbed copy of the parent's adapter
to a new path, and the two JSON hooks round-trip the reference. It is intentionally
not implemented here.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np

MutateFn = Callable[[object, np.random.RandomState], object]


class VectorGenomeBackend:
    def __init__(self, dim: int = 8, init_scale: float = 1.0, sigma: float = 0.05) -> None:
        self.dim = int(dim)
        self.init_scale = float(init_scale)
        self.sigma = float(sigma)

    def init_founder(self, rng: np.random.RandomState) -> np.ndarray:
        return rng.normal(0.0, self.init_scale, size=self.dim)

    def mutate(self, parent_payload: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
        return np.asarray(parent_payload, dtype=float) + rng.normal(0.0, self.sigma, size=self.dim)

    def payload_to_json(self, payload: np.ndarray) -> list:
        return [float(v) for v in np.asarray(payload, dtype=float)]

    def payload_from_json(self, obj: list) -> np.ndarray:
        return np.asarray(obj, dtype=float)


class GenomeRegistry:
    def __init__(self, backend: Optional[object] = None, mutate_fn: Optional[MutateFn] = None) -> None:
        self.backend = backend if backend is not None else VectorGenomeBackend()
        self.mutate_fn: MutateFn = mutate_fn if mutate_fn is not None else self.backend.mutate
        self.genomes: Dict[str, object] = {}
        self.parent_of: Dict[str, Optional[str]] = {}
        self._counter = 0

    def _next_id(self) -> str:
        genome_id = f"g{self._counter:06d}"
        self._counter += 1
        return genome_id

    def create_founder(self, rng: np.random.RandomState) -> str:
        genome_id = self._next_id()
        self.genomes[genome_id] = self.backend.init_founder(rng)
        self.parent_of[genome_id] = None
        return genome_id

    def create_child(self, parent_genome_id: str, rng: np.random.RandomState) -> str:
        if parent_genome_id not in self.genomes:
            raise KeyError(f"Unknown parent genome: {parent_genome_id}")
        genome_id = self._next_id()
        self.genomes[genome_id] = self.mutate_fn(self.genomes[parent_genome_id], rng)
        self.parent_of[genome_id] = parent_genome_id
        return genome_id

    def get(self, genome_id: str) -> object:
        return self.genomes[genome_id]

    def to_dict(self) -> Dict[str, object]:
        return {
            "counter": self._counter,
            "genomes": {gid: self.backend.payload_to_json(p) for gid, p in self.genomes.items()},
            "parent_of": dict(self.parent_of),
        }

    def load_dict(self, state: Dict[str, object]) -> None:
        self._counter = int(state["counter"])
        self.genomes = {gid: self.backend.payload_from_json(p) for gid, p in state["genomes"].items()}
        self.parent_of = dict(state["parent_of"])
