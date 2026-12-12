"""deja (this repo): Cache + Semantic(mode="on"), with and without its default guards."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

# `run.py` sits one folder up; reuse its grading function so deja's own `agrees` check matches.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import in_fresh_top3

from deja import DEFAULT_GUARDS, MISS, Cache, Semantic, word_order_guard

NAME = "deja"
VARIANTS: dict[str, dict] = {
    "default-guards": {},
    "order-guard": {"guards": [*DEFAULT_GUARDS, word_order_guard]},
    "no-guards": {"guards": []},
}


class Adapter:
    def __init__(self, threshold: float, workdir: str | None, guards: list | None) -> None:
        extra: dict[str, Any] = {} if guards is None else {"guards": guards}
        path = f"{workdir}/deja.db" if workdir else ":memory:"
        self.cache = Cache(path, semantic=Semantic(
            mode="on", model="voyage-4", threshold=threshold, agrees=in_fresh_top3, **extra))

    def lookup(self, query: str, vector: np.ndarray) -> list[str] | None:
        # Same order as live use: exact match first, then meaning.
        hit = self.cache.get(query)
        if hit is MISS:
            hit = self.cache.get_similar(query, vector.tolist())
        return None if hit is MISS else hit

    def insert(self, query: str, value: list[str], vector: np.ndarray) -> None:
        # deja drops "nothing found" values from the meaning index by itself.
        self.cache.set(query, value, vector=vector.tolist())

    def close(self) -> None:
        self.cache.close()


def make(threshold: float, workdir: str | None = None, **options: Any) -> Adapter:
    return Adapter(threshold, workdir, options.get("guards"))
