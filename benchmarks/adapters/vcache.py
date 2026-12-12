"""vCache (vcache-project/vCache, "verified semantic prompt caching"), VerifiedDecisionPolicy.

Not on PyPI and licensed CC BY-NC-ND 3.0: clone it and ``pip install --no-deps -e vCache`` plus
its decision-logic dependencies (see requirements-vcache.txt). Its model backends (vLLM, torch,
LangChain, Chroma) are never called with precomputed vectors, so they are replaced by empty
placeholder modules at import time instead of being installed.

vCache does not take a similarity cutoff: it learns one per stored question from a target error
rate ``delta``, so the sweep is over ``delta`` (CHECK_UNITS = False). It also learns online: on
some lookups it *explores*, i.e. calls the model and compares answers, which is a real model call.
So this adapter gets the fresh answer at lookup time (NEEDS_FRESH), feeds it to vCache's own
benchmark engines exactly as its own benchmark does, and an explore counts as a miss.
Its background learning is made synchronous (best case for vCache: every decision uses all
labels seen so far). vCache inserts on a miss by itself, so ``insert`` does nothing.
"""

from __future__ import annotations

import json
import sys
import types
from typing import Any

import numpy as np


class _Placeholder(types.ModuleType):
    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (), {})


for _mod in ("vllm", "torch", "chromadb", "langchain", "langchain.schema",
             "langchain_community", "langchain_community.embeddings"):
    sys.modules.setdefault(_mod, _Placeholder(_mod))

from vcache import (  # noqa: E402  (after the placeholders)
    BenchmarkComparisonSimilarityEvaluator,
    BenchmarkEmbeddingEngine,
    BenchmarkInferenceEngine,
    HNSWLibVectorDB,
    InMemoryEmbeddingMetadataStorage,
    SimilarityMetricType,
    VCache,
    VCacheConfig,
    VerifiedDecisionPolicy,
)

NAME = "vcache"
VARIANTS: dict[str, dict] = {"default": {}}
SWEEP = (0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12)  # delta: vCache's target error rate
SETTING = "delta"
CHECK_UNITS = False
NEEDS_FRESH = True


class _Now:
    """Runs submitted work at once, so vCache's learning never lags behind the replay."""

    def submit(self, fn: Any, *args: Any, **kwargs: Any) -> None:
        fn(*args, **kwargs)

    def shutdown(self, wait: bool = True) -> None:
        pass


class Adapter:
    def __init__(self, delta: float) -> None:
        self.ids: dict[str, int] = {}
        self.config = VCacheConfig(
            inference_engine=BenchmarkInferenceEngine(),
            embedding_engine=BenchmarkEmbeddingEngine(),
            vector_db=HNSWLibVectorDB(similarity_metric_type=SimilarityMetricType.COSINE,
                                      max_capacity=100_000),
            embedding_metadata_storage=InMemoryEmbeddingMetadataStorage(),
            similarity_evaluator=BenchmarkComparisonSimilarityEvaluator(),
        )
        self.policy = VerifiedDecisionPolicy(delta=delta)
        self.vcache = VCache(self.config, self.policy)
        self.policy.executor.shutdown(wait=True)
        self.policy.executor = _Now()

    def _id_set(self, value: list[str]) -> int:
        key = json.dumps(value)
        return self.ids.setdefault(key, len(self.ids))

    def lookup(self, query: str, vector: np.ndarray, fresh: list[str]) -> list[str] | None:
        self.config.embedding_engine.set_next_embedding(vector.tolist())
        self.config.inference_engine.set_next_response(json.dumps(fresh), cost=1.0)
        hit, response, *_ = self.vcache.infer_with_cache_info(
            prompt=query, id_set=self._id_set(fresh))
        self.policy.callback_queue.join()  # wait for this request's label to be learned
        return json.loads(response) if hit else None

    def insert(self, query: str, value: list[str], vector: np.ndarray) -> None:
        pass  # vCache already stored it during lookup

    def close(self) -> None:
        self.policy.shutdown()


def make(threshold: float, workdir: str | None = None, **options: Any) -> Adapter:
    return Adapter(threshold)
