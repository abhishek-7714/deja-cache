"""Meaning matches: settings, a small in-memory vector index, and threshold calibration."""

from __future__ import annotations

import math
import operator
from array import array
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any

from deja.guards import DEFAULT_GUARDS, Guard

MODES = ("off", "shadow", "on")

try:  # optional speed-up; deja never requires it
    import numpy as _np
except ImportError:  # pragma: no cover - depends on the environment
    _np = None


@dataclass
class Semantic:
    """How (and whether) to reuse answers for questions that *mean* the same.

    Args:
        mode: ``"off"``; ``"shadow"`` (never changes answers, only records what it *would* have
            reused and whether that matched the fresh result); ``"on"`` (reuses).
        model: name of the embedding model. Vectors from different models are never compared.
        threshold: similarity (cosine, -1..1) needed to reuse. Required for ``"on"``; get it from
            ``deja calibrate``. There is no universal default: it depends on the model and data.
        outcome: maps a stored value to what "the same answer" means for you, e.g. the top
            document id. Two values are the same answer when their outcomes are equal.
            Default: the whole value must be equal.
        agrees: ``agrees(cached_value, fresh_value) -> bool``, used instead of ``outcome`` when
            given. Use it when your search itself wobbles between wordings: e.g. "the cached top
            document is in the fresh top 3". Shadow mode grades reuses with it, so a strict
            rule makes ``calibrate`` blame the cache for the search's own noise.
        guards: word checks that veto a match (see :mod:`deja.guards`).
        log_floor: shadow mode only records neighbours at least this similar, to keep the log
            small. Keep it below any threshold you might choose.
        audit_rate: ``"on"`` mode only: share of meaning hits (0..1) to double-check. For those,
            :meth:`Cache.wants_audit` is True: run your search anyway (e.g. in the background)
            and pass the result to :meth:`Cache.set`, which logs whether the reuse was right.
            Keeps evidence coming in after you switch on.
        reword: optional ``reword(question) -> list of rewordings``, e.g. from an LLM (see
            :func:`deja.extras.claude_reworder`). After a fresh answer is saved, deja rewords the
            question in the background, drops rewordings a guard objects to, and stores the rest
            as extra ways to find that answer. Costs one call per *new* answer, never per
            question asked. Needs ``embed``.
        embed: ``embed(list of texts) -> list of vectors``, the same model as ``model``. Used
            only to index rewordings.
        max_rewordings: at most this many rewordings are kept per answer.
    """

    mode: str = "shadow"
    model: str = ""
    threshold: float | None = None
    outcome: Callable[[Any], Any] | None = None
    agrees: Callable[[Any, Any], bool] | None = None
    guards: Sequence[Guard] = field(default_factory=lambda: DEFAULT_GUARDS)
    log_floor: float = 0.80
    audit_rate: float = 0.0
    reword: Callable[[str], Sequence[str]] | None = None
    embed: Callable[[list[str]], Sequence[Sequence[float]]] | None = None
    max_rewordings: int = 4

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {self.mode!r}")
        if not self.model:
            raise ValueError("Semantic needs model=<embedding model name>, so vectors from "
                             "different models are never compared")
        if not 0.0 <= self.audit_rate <= 1.0:
            raise ValueError("audit_rate must be between 0 and 1")
        if self.reword is not None and self.embed is None:
            raise ValueError("reword= needs embed=<function texts -> vectors> (same model), so "
                             "the rewordings can be found by meaning")
        if self.max_rewordings < 0:
            raise ValueError("max_rewordings must be 0 or more")
        if self.mode == "on" and self.threshold is None:
            raise ValueError("mode='on' needs a threshold. Run in mode='shadow' first, then "
                             "`deja calibrate <cache file>` suggests one for your model and data")

    def outcome_of(self, value: Any) -> Any:
        return value if self.outcome is None else self.outcome(value)

    def same(self, cached: Any, fresh: Any) -> bool:
        """Would serving ``cached`` instead of ``fresh`` have been acceptable?"""
        if self.agrees is not None:
            return bool(self.agrees(cached, fresh))
        return self.outcome_of(cached) == self.outcome_of(fresh)


# ---- vectors ---------------------------------------------------------------------------------
def pack(vector: Sequence[float]) -> bytes:
    """Unit-length float32 bytes: cosine similarity becomes a plain dot product."""
    vector = [float(x) for x in vector]
    if not all(map(math.isfinite, vector)):  # NaN would slip past every threshold check
        raise ValueError("vector numbers must be finite (no NaN or infinity)")
    norm = math.hypot(*vector)  # no overflow or underflow on very large or small numbers
    if not math.isfinite(norm):
        raise ValueError("vector length must be finite")
    if not norm:
        raise ValueError("cannot store an all-zero vector")
    return array("f", (x / norm for x in vector)).tobytes()


def unpack(blob: bytes) -> array:
    vec = array("f")
    vec.frombytes(blob)
    return vec


class VectorIndex:
    """All vectors of one scope, kept in memory. Brute force: exact, and fast enough for the
    thousands of entries a cache holds (NumPy is used when installed, never required)."""

    def __init__(self, rows: Sequence[tuple[str, str, bytes]] = ()):
        self.keys: list[str] = []
        self.queries: list[str] = []
        self._blobs: list[bytes] = []
        self._vecs: list[array] = []
        self._matrix: Any = None
        self.dim = 0
        for key, query, blob in rows:
            self.add(key, query, blob)

    def __len__(self) -> int:
        return len(self.keys)

    def add(self, key: str, query: str, blob: bytes) -> None:
        dim = len(blob) // 4
        if self.dim and dim != self.dim:
            raise ValueError(f"vector has {dim} numbers; this cache's vectors for the same "
                             f"model have {self.dim}")
        self.dim = dim
        self.keys.append(key)
        self.queries.append(query)
        if _np is not None:
            self._blobs.append(blob)
            self._matrix = None  # rebuilt on the next lookup
        else:
            self._vecs.append(unpack(blob))

    def nearest(self, blob: bytes) -> tuple[int, float] | None:
        """(position, cosine) of the most similar stored vector, or None if empty."""
        if not self.keys:
            return None
        if len(blob) // 4 != self.dim:
            raise ValueError(f"vector has {len(blob) // 4} numbers; this cache's vectors for "
                             f"the same model have {self.dim}")
        if _np is not None:
            if self._matrix is None:
                self._matrix = _np.frombuffer(b"".join(self._blobs), dtype=_np.float32
                                              ).reshape(len(self._blobs), self.dim)
            sims = self._matrix @ _np.frombuffer(blob, dtype=_np.float32)
            best = int(sims.argmax())
            return best, float(sims[best])
        query = unpack(blob)
        best, best_sim = -1, -2.0
        for i, vec in enumerate(self._vecs):
            sim = sum(map(operator.mul, query, vec))
            if sim > best_sim:
                best, best_sim = i, sim
        return best, best_sim


# ---- calibration -----------------------------------------------------------------------------
def wilson_upper(wrong: int, n: int, z: float = 1.96) -> float:
    """Cautious (95%) upper bound on the true error rate after seeing ``wrong`` out of ``n``.

    0 wrong out of 10 is not proof of safety: the bound is ~28%. Out of 300 it is ~1.3%.
    """
    if n == 0:
        return 1.0
    p = wrong / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, (centre + margin) / (1 + z * z / n))


def calibrate(observations: Sequence[dict], *, max_wrong: float = 0.01,
              confidence: float = 0.95, thresholds: Sequence[float] | None = None,
              with_guards: bool = True) -> dict:
    """Score candidate thresholds on shadow-mode observations.

    Each observation is one cache miss: ``sim`` (nearest neighbour's similarity, or None),
    ``guard`` (a guard's reason to refuse, or None), ``negative`` (the neighbour was "nothing
    found", never reused by meaning) and ``same`` (would reusing it have given the same answer
    as the fresh search?).

    Returns rows per threshold and ``suggested``: the lowest threshold whose *cautious* error
    rate (Wilson upper bound at ``confidence``) stays within ``max_wrong``, or None with a reason.
    Lower ``confidence`` (e.g. 0.8) suggests sooner, with less proof.
    """
    if not 0.5 <= confidence < 1:
        raise ValueError("confidence must be between 0.5 and 1 (e.g. 0.95)")
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    if thresholds is None:
        thresholds = [round(0.80 + 0.01 * i, 2) for i in range(20)]
    total = len(observations)
    rows = []
    for th in sorted(thresholds):
        used = [o for o in observations
                if o.get("sim") is not None and o["sim"] >= th and not o.get("negative")
                and not (with_guards and o.get("guard"))]
        wrong = sum(not o["same"] for o in used)
        rows.append({"threshold": th, "reused": len(used),
                     "reuse_rate": len(used) / total if total else 0.0,
                     "wrong": wrong, "wrong_rate": wrong / len(used) if used else 0.0,
                     "cautious_wrong_rate": wilson_upper(wrong, len(used), z)})
    ok = [r for r in rows if r["reused"] and r["cautious_wrong_rate"] <= max_wrong]
    if ok:
        suggested, reason = ok[0]["threshold"], None
    else:
        best = min(rows, key=lambda r: r["cautious_wrong_rate"]) if rows else None
        suggested = None
        if not total:
            reason = "no observations yet: run in shadow mode first"
        else:
            reason = (f"not enough evidence yet: the safest setting ({best['threshold']}) is "
                      f"only proven to about {best['cautious_wrong_rate']:.1%} wrong; keep shadow "
                      f"mode on to collect more questions")
    return {"observations": total, "max_wrong": max_wrong, "confidence": confidence, "rows": rows,
            "suggested": suggested, "reason": reason}
