"""llm-semantic-cache (lucioduran/llm-semantic-cache), package ``semantic_cache``.
Threshold = cosine similarity on unit vectors.  No guards of its own."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
from semantic_cache import Cache, Scope

NAME = "llm_semantic_cache"
VARIANTS: dict[str, dict] = {"default": {}}
DIM = int(os.environ.get("BENCH_DIM", "1024"))  # set by run.py from the data


class Adapter:
    def __init__(self, threshold: float) -> None:
        self.cache = Cache(":memory:", model="voyage-4", dimensions=DIM, threshold=threshold)
        self.scope = Scope(user="u", permissions=("read",), version="1", entity="e", date="d")
        self.ticket = self.cache.ticket()

    def lookup(self, query: str, vector: np.ndarray) -> list[str] | None:
        hit = self.cache.lookup(self.scope, query, vector.tolist())
        return None if hit is None else json.loads(hit.answer)

    def insert(self, query: str, value: list[str], vector: np.ndarray) -> None:
        self.cache.put(self.scope, query, json.dumps(value), vector.tolist(),
                       ttl=1e9, ticket=self.ticket)

    def close(self) -> None:
        self.cache.close()


def make(threshold: float, workdir: str | None = None, **options: Any) -> Adapter:
    return Adapter(threshold)
