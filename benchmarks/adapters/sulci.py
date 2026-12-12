"""sulci (sulci-oss), SQLite backend, local only (no connect(), telemetry off).
Threshold = cosine similarity.  Installed WITHOUT the [sqlite] extra: that extra only adds
sentence-transformers (torch), which a precomputed-vector benchmark does not use."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

os.environ.setdefault("SULCI_QUIET", "1")
os.environ.setdefault("SULCI_TELEMETRY", "0")

from sulci import Cache

NAME = "sulci"
VARIANTS: dict[str, dict] = {"default": {}}
DIM = int(os.environ.get("BENCH_DIM", "1024"))  # set by run.py from the data


class DictEmbedder:
    """Returns the precomputed vector for the text being looked up or stored."""

    dimension = DIM

    def __init__(self) -> None:
        self.vectors: dict[str, np.ndarray] = {}

    def embed(self, text: str) -> list[float]:
        return self.vectors[text].tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class Adapter:
    def __init__(self, threshold: float, workdir: str | None) -> None:
        self.embedder = DictEmbedder()
        self.cache = Cache(backend="sqlite", threshold=threshold, embedding_model=self.embedder,
                           db_path=workdir or "./sulci_db", ttl_seconds=None, telemetry=False)

    def lookup(self, query: str, vector: np.ndarray) -> list[str] | None:
        self.embedder.vectors[query] = vector
        response = self.cache.get(query)[0]
        return None if response is None else json.loads(response)

    def insert(self, query: str, value: list[str], vector: np.ndarray) -> None:
        self.embedder.vectors[query] = vector
        self.cache.set(query, json.dumps(value))


def make(threshold: float, workdir: str | None = None, **options: Any) -> Adapter:
    return Adapter(threshold, workdir)
