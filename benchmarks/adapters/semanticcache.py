"""semanticcache (fork shubhambaghel34/semanticcache of 0x-bala/semanticcache), package
``semantic_cache``.  Threshold = cosine similarity; the built-in guard is run on and off."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from semantic_cache import SemanticCache, SQLiteStore

NAME = "semanticcache"
# "guard" = defaults (borderline cases need a verifier; with none they count as misses);
# "guard-lenient" = verify_always=False, so only outright REJECT verdicts and very close
# borderline cases (score within guard_buffer of the threshold) are vetoed.
VARIANTS: dict[str, dict] = {
    "guard": {"guard": True},
    "guard-lenient": {"guard": True, "verify_always": False},
    "no-guard": {"guard": False},
}


class DictEmbedder:
    """Embedder that returns the precomputed vector of the text being looked up or stored."""

    def __init__(self) -> None:
        self.vectors: dict[str, np.ndarray] = {}

    def embed(self, text: str) -> np.ndarray:
        return self.vectors[text]

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        return [self.vectors[t] for t in texts]


class Adapter:
    def __init__(self, threshold: float, guard: bool, verify_always: bool) -> None:
        self.embedder = DictEmbedder()
        self.cache = SemanticCache(embedder=self.embedder, store=SQLiteStore(),
                                   threshold=threshold, guard=guard,
                                   verify_always=verify_always)

    def lookup(self, query: str, vector: np.ndarray) -> list[str] | None:
        self.embedder.vectors[query] = vector
        hit = self.cache.get(query)
        return None if hit is None else json.loads(hit.response)

    def insert(self, query: str, value: list[str], vector: np.ndarray) -> None:
        self.embedder.vectors[query] = vector
        # Responses must be non-empty strings, so "nothing found" is stored as "[]".
        self.cache.set(query, json.dumps(value))

    def close(self) -> None:
        self.cache.close()


def make(threshold: float, workdir: str | None = None, **options: Any) -> Adapter:
    return Adapter(threshold, options.get("guard", True), options.get("verify_always", True))
