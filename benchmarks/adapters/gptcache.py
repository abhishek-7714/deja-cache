"""GPTCache (zilliztech), SQLite + FAISS data manager, default SearchDistanceEvaluation.

Units: FAISS (METRIC_L2, "IDMap,Flat") returns squared L2 distance d = 2 - 2*cos on unit vectors.
SearchDistanceEvaluation(max_distance=4) scores 4 - d, and GPTCache hits when
score >= 4 * similarity_threshold, i.e. d <= 4 * (1 - t).  Hit when cos >= c  <=>  t = (1 + c) / 2.
So GPTCache's own 0.9 default means cosine 0.8.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
from gptcache import Cache, Config
from gptcache.adapter.api import get, put
from gptcache.manager import manager_factory
from gptcache.processor.pre import get_prompt
from gptcache.similarity_evaluation import SearchDistanceEvaluation

NAME = "gptcache"
VARIANTS: dict[str, dict] = {"default": {}}
DIM = int(os.environ.get("BENCH_DIM", "1024"))  # set by run.py from the data
MAX_SIZE = 100_000


def native(cosine: float) -> float:
    """GPTCache ``similarity_threshold`` that is equivalent to a cosine similarity."""
    return (1 + cosine) / 2


class Adapter:
    def __init__(self, threshold: float, workdir: str | None) -> None:
        self.vectors: dict[str, np.ndarray] = {}
        self.cache = Cache()
        self.cache.init(
            pre_embedding_func=get_prompt,
            embedding_func=lambda text, **_: self.vectors[text],
            # GPTCache keeps only 1,000 entries by default and evicts the rest; no other tool here
            # evicts, so the cap is lifted. For "sqlite,faiss" the cap is read from
            # eviction_params only: manager_factory's own max_size argument is ignored.
            data_manager=manager_factory("sqlite,faiss", data_dir=workdir or ".",
                                         eviction_params={"max_size": MAX_SIZE},
                                         vector_params={"dimension": DIM}),
            similarity_evaluation=SearchDistanceEvaluation(),
            config=Config(similarity_threshold=native(threshold)),
        )

    def lookup(self, query: str, vector: np.ndarray) -> list[str] | None:
        self.vectors[query] = vector
        hit = get(query, cache_obj=self.cache)
        return None if hit is None else json.loads(hit)

    def insert(self, query: str, value: list[str], vector: np.ndarray) -> None:
        self.vectors[query] = vector
        put(query, json.dumps(value), cache_obj=self.cache)

    def close(self) -> None:
        self.cache.data_manager.close()  # flushes the FAISS index while the folder still exists


def make(threshold: float, workdir: str | None = None, **options: Any) -> Adapter:
    return Adapter(threshold, workdir)
