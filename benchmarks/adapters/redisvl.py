"""RedisVL (redis/redis-vl-python) SemanticCache, against a local Redis Stack server.

Needs a Redis with the search module on localhost, e.g.
    docker run -d -p 127.0.0.1:6399:6379 redis/redis-stack-server
and REDIS_URL (default redis://127.0.0.1:6399). The runner allows loopback connections only.

Units: ``distance_threshold`` is Redis's cosine distance, 1 - cos, so hit when cos >= c  <=>
distance <= 1 - c. (``run.py``'s two-vector self-test checks this.) No guards of its own.
Vectors are passed in, so the vectorizer is a placeholder that is never used for lookups.
"""

from __future__ import annotations

import json
import os
import uuid
from typing import Any

import numpy as np
from redisvl.extensions.cache.llm import SemanticCache
from redisvl.utils.vectorize import CustomTextVectorizer

NAME = "redisvl"
VARIANTS: dict[str, dict] = {"default": {}}
DIM = int(os.environ.get("BENCH_DIM", "1024"))  # set by run.py from the data
URL = os.environ.get("REDIS_URL", "redis://127.0.0.1:6399")


def native(cosine: float) -> float:
    """RedisVL ``distance_threshold`` equivalent to a cosine similarity."""
    return 1 - cosine


def _placeholder(_text: str) -> list[float]:
    return [1.0 / DIM**0.5] * DIM  # only consulted for the vector size


class Adapter:
    def __init__(self, threshold: float) -> None:
        self.cache = SemanticCache(
            name=f"bench_{uuid.uuid4().hex[:8]}", distance_threshold=native(threshold),
            vectorizer=CustomTextVectorizer(embed=_placeholder), redis_url=URL, overwrite=True)

    def lookup(self, query: str, vector: np.ndarray) -> list[str] | None:
        hits = self.cache.check(vector=vector.tolist(), num_results=1)
        return json.loads(hits[0]["response"]) if hits else None

    def insert(self, query: str, value: list[str], vector: np.ndarray) -> None:
        self.cache.store(query, json.dumps(value), vector=vector.tolist())

    def close(self) -> None:
        self.cache.delete()  # drops the index and its entries


def make(threshold: float, workdir: str | None = None, **options: Any) -> Adapter:
    return Adapter(threshold)
