import threading

import pytest

from deja import MISS, Cache, normalize
from deja.cli import main as cli


class Clock:
    def __init__(self):
        self.t = 1_000.0

    def __call__(self):
        return self.t


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def cache(clock):
    return Cache(clock=clock)


# ---- normalize ----------------------------------------------------------------------------
def test_normalize_is_cosmetic_only():
    assert normalize("  How do I  FLY a kite?? ") == "how do i fly a kite"
    assert normalize("\uff2b\uff49\uff54\uff45 tails!") == "kite tails"  # unicode width folded
    assert normalize("kite without a tail") != normalize("kite with a tail")
    assert normalize("do not water daily") != normalize("do water daily")
    assert normalize("version 3.11 bug") == "version 3.11 bug"  # inner punctuation kept


# ---- results ------------------------------------------------------------------------------
def test_exact_repeat_hits_after_cosmetic_changes(cache):
    assert cache.get("best kite tail length") is MISS
    cache.set("best kite tail length", ["chat-1", "chat-2"])
    assert cache.get("Best kite tail length?") == ["chat-1", "chat-2"]
    assert cache.get("best kite tail colour") is MISS


def test_none_is_a_real_value_distinct_from_miss(cache):
    cache.set("q", None)
    assert cache.get("q") is None
    assert not MISS


def test_version_change_misses_old_entries(clock, tmp_path):
    path = str(tmp_path / "c.db")
    Cache(path, version={"model": "a"}, clock=clock).set("q", 1)
    assert Cache(path, version={"model": "a"}, clock=clock).get("q") == 1  # persisted
    assert Cache(path, version={"model": "b"}, clock=clock).get("q") is MISS


def test_extra_args_are_part_of_the_key(cache):
    cache.set("q", "ten", extra={"limit": 10})
    assert cache.get("q", extra={"limit": 5}) is MISS
    assert cache.get("q", extra={"limit": 10}) == "ten"


def test_ttl_expires_results(clock):
    c = Cache(ttl=60, clock=clock)
    c.set("q", [1])
    clock.t += 59
    assert c.get("q") == [1]
    clock.t += 2
    assert c.get("q") is MISS


def test_nothing_found_answers_expire_sooner(clock):
    c = Cache(negative_ttl=10, clock=clock)
    c.set("empty", [])
    c.set("full", [1])
    clock.t += 11
    assert c.get("empty") is MISS
    assert c.get("full") == [1]


def test_lru_eviction_keeps_recently_used(clock):
    c = Cache(max_entries=2, clock=clock)
    c.set("a", 1)
    clock.t += 1
    c.set("b", 2)
    clock.t += 1
    c.get("a")
    clock.t += 1  # a is now more recent than b
    c.set("c", 3)
    assert c.get("b") is MISS
    assert c.get("a") == 1 and c.get("c") == 3


def test_only_json_values_are_stored(cache):
    with pytest.raises(TypeError, match="JSON only"):
        cache.set("q", {1, 2})
    with pytest.raises(TypeError, match="JSON only"):
        cache.set("q", float("inf"))


# ---- bump ---------------------------------------------------------------------------------
def test_bump_invalidates_results_but_keeps_embeddings(cache):
    calls = []
    embed = cache.embeddings(lambda ts: calls.append(list(ts)) or [[1.0]] * len(ts), model="m")
    embed(["kite"])
    cache.set("kite", ["chat-1"])
    assert cache.bump() == 1
    assert cache.get("kite") is MISS
    embed(["kite"])
    assert calls == [["kite"]]  # embedding still cached


def test_concurrent_bumps_never_lose_a_generation(tmp_path):
    path = str(tmp_path / "bump.db")
    Cache(path).close()  # create the file once, before the threads race
    seen, errors = [], []

    def work():
        c = Cache(path)  # one connection per worker, like separate processes
        try:
            for _ in range(25):
                seen.append(c.bump())
        except Exception as exc:
            errors.append(exc)
        finally:
            c.close()

    ts = [threading.Thread(target=work) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors
    assert sorted(seen) == list(range(1, 101))  # every bump got its own number
    assert Cache(path).generation == 100


# ---- memoize ------------------------------------------------------------------------------
def test_memoize_calls_function_once_per_query(cache):
    calls = []

    @cache.memoize
    def search(q, limit=10):
        calls.append((q, limit))
        return [q.upper()] * limit

    assert search("kite", limit=2) == ["KITE", "KITE"]
    assert search("Kite?", limit=2) == ["KITE", "KITE"]  # normalized hit, no call
    search("kite", limit=3)                              # different args: new call
    assert calls == [("kite", 2), ("kite", 3)]
    search.fresh("kite", limit=2)
    assert len(calls) == 3
    assert search.__name__ == "search"


def test_memoize_custom_key_and_validation(cache):
    @cache.memoize(key=lambda q, session=None: None)  # ignore the session object
    def search(q, session=None):
        return [q]

    assert search("q", session=object()) == search("q", session=object())
    with pytest.raises(TypeError, match="query text"):
        search(42)


def test_memoized_functions_never_share_answers(cache):
    calls = []

    @cache.memoize
    def search(q):
        calls.append("search")
        return ["kite-doc"]

    @cache.memoize
    def summarize(q):
        calls.append("summarize")
        return "kites need tails"

    assert search("best kite tail") == ["kite-doc"]
    assert summarize("best kite tail") == "kites need tails"  # not search's answer
    assert search("best kite tail") == ["kite-doc"] and summarize("best kite tail")
    assert calls == ["search", "summarize"]


def test_records_time_saved(cache):
    @cache.memoize
    def slow(q):
        return q

    slow("q")
    cache.store.query("UPDATE entries SET cost_ms = 250")
    slow("q")
    s = cache.stats()
    assert (s["hits"], s["misses"], s["results"]) == (1, 1, 1)
    assert s["saved_seconds"] == pytest.approx(0.25)
    assert s["hit_rate"] == 0.5


# ---- embeddings ---------------------------------------------------------------------------
def test_embeddings_sends_only_new_texts_in_one_batch_and_keeps_order(cache):
    batches = []

    def embed(texts):
        batches.append(list(texts))
        return [[float(len(t))] for t in texts]

    e = cache.embeddings(embed, model="tiny")
    assert e(["ab", "abc"]) == [[2.0], [3.0]]
    assert e(["abc", "a", "ab", "a"]) == [[3.0], [1.0], [2.0], [1.0]]
    assert batches == [["ab", "abc"], ["a"]]


def test_embeddings_are_keyed_by_model_and_exact_text(cache):
    calls = []
    fn = lambda ts: calls.append(list(ts)) or [[0.0]] * len(ts)  # noqa: E731
    cache.embeddings(fn, model="m1")(["Kite"])
    cache.embeddings(fn, model="m2")(["Kite"])
    cache.embeddings(fn, model="m1")(["kite"])  # case differs: not normalized for embeddings
    assert calls == [["Kite"], ["Kite"], ["kite"]]


def test_stats_count_results_and_embeddings_separately(cache):
    e = cache.embeddings(lambda ts: [[0.0]] * len(ts))
    e(["a"])
    e(["a"])
    cache.get("q")
    s = cache.stats()
    assert (s["hits"], s["misses"], s["embedding_hits"], s["embedding_misses"]) == (0, 1, 1, 1)


def test_embeddings_reject_wrong_vector_count(cache):
    with pytest.raises(ValueError, match="1 vectors for 2"):
        cache.embeddings(lambda ts: [[0.0]])(["a", "b"])


# ---- switches, hooks, safety --------------------------------------------------------------
def test_env_kill_switch_bypasses_everything(cache, monkeypatch):
    cache.set("q", 1)
    monkeypatch.setenv("DEJA_DISABLED", "1")
    assert cache.get("q") is MISS
    calls = []

    @cache.memoize
    def f(q):
        calls.append(q)
        return 2

    f("q")
    f("q")
    assert calls == ["q", "q"]
    monkeypatch.delenv("DEJA_DISABLED")
    assert cache.get("q") == 1


def test_events_reach_hook_and_broken_hook_is_harmless(clock):
    seen = []
    c = Cache(on_event=lambda e: seen.append(e["event"]), clock=clock)
    c.get("q")
    c.set("q", 1)
    c.get("q")
    assert seen == ["miss", "store", "hit"]
    bad = Cache(on_event=lambda e: 1 / 0, clock=clock)
    bad.set("q", 1)
    assert bad.get("q") == 1


def test_threads_share_one_cache_safely(tmp_path):
    c = Cache(str(tmp_path / "t.db"))
    errors = []

    def work(i):
        try:
            for j in range(50):
                c.set(f"q{i}-{j}", [i, j])
                assert c.get(f"q{i}-{j}") == [i, j]
        except Exception as exc:
            errors.append(exc)

    ts = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors and c.stats()["results"] == 400


def test_clear_and_invalid_size():
    c = Cache()
    c.set("a", 1)
    assert c.clear() == 1 and c.stats()["hits"] == 0
    with pytest.raises(ValueError):
        Cache(max_entries=0)


# ---- cli ----------------------------------------------------------------------------------
def test_cli_stats_inspect_clear(tmp_path, capsys):
    path = tmp_path / "c.db"
    with Cache(str(path)) as c:
        c.set("best kite tail", ["chat-1"])
        c.set("nothing here", [])
        c.get("best kite tail")
    assert cli(["stats", str(path)]) == 0
    assert "hits 1" in capsys.readouterr().out
    assert cli(["inspect", str(path)]) == 0
    out = capsys.readouterr().out
    assert "best kite tail" in out and "(nothing found)" in out
    assert cli(["clear", str(path)]) == 0
    assert "removed 2" in capsys.readouterr().out
    assert cli(["stats", str(tmp_path / "missing.db")]) == 1
