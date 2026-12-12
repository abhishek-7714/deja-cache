"""Phase 2: meaning matches, shadow mode, guards, calibration. Synthetic data only."""

import sqlite3

import pytest

import deja.semantic as sem_mod
from deja import MISS, Cache, Semantic
from deja.semantic import VectorIndex, calibrate, pack, unpack, wilson_upper

BIKE = [1.0, 0.0, 0.0]
BIKE_REWORDED = [0.99, 0.10, 0.0]  # cosine ~0.995
CAKE = [0.0, 1.0, 0.0]
top = lambda v: v[0] if v else None  # noqa: E731  "same answer" = same top document


def cache(mode="on", threshold=0.95, model="toy", path=":memory:", **kw):
    return Cache(path, semantic=Semantic(mode=mode, model=model, threshold=threshold,
                                         outcome=top), **kw)


def test_settings_are_checked():
    with pytest.raises(ValueError, match="threshold"):
        Semantic(mode="on", model="m")
    with pytest.raises(ValueError, match="model"):
        Semantic(mode="shadow")
    with pytest.raises(ValueError, match="mode"):
        Semantic(mode="maybe", model="m")


def test_on_mode_reuses_and_saves_the_wording_as_a_pointer():
    c = cache()
    c.set("when did I fix my bike", ["doc-bike"], vector=BIKE)
    assert c.get_similar("when was my bike repaired", BIKE_REWORDED) == ["doc-bike"]
    assert c.get("When was my bike repaired?") == ["doc-bike"]  # now an exact hit
    s = c.stats()
    assert s["semantic_hits"] == 1 and s["vectors"] == 1  # the borrowed wording has no vector


def test_unrelated_or_below_threshold_is_a_miss():
    c = cache()
    c.set("when did I fix my bike", ["doc-bike"], vector=BIKE)
    assert c.get_similar("chocolate cake recipe", CAKE) is MISS
    assert cache(threshold=0.999).get_similar("x", BIKE) is MISS  # empty cache


def test_guards_veto_close_vectors():
    c = cache()
    c.set("my 2023 taxes", ["doc-2023"], vector=BIKE)
    assert c.get_similar("my 2024 taxes", BIKE_REWORDED) is MISS
    c.set("did I buy the laptop", ["doc-laptop"], vector=CAKE)
    assert c.get_similar("did I not buy the laptop", [0.05, 0.99, 0.0]) is MISS


def test_custom_guard():
    def ticker_guard(a, b):
        return "ticker" if ("aapl" in a) != ("aapl" in b) else None

    c = Cache(semantic=Semantic(mode="on", model="toy", threshold=0.9, guards=[ticker_guard]))
    c.set("price of aapl", [1], vector=BIKE)
    assert c.get_similar("price of msft", BIKE_REWORDED) is MISS


def test_nothing_found_is_never_reused_by_meaning():
    c = cache()
    c.set("did I ever check maps for ads", [], vector=BIKE)
    assert c.stats()["vectors"] == 0
    assert c.get_similar("did i check maps for ads", BIKE_REWORDED) is MISS
    assert c.get("did I ever check maps for ads") == []  # exact repeat still served


def test_models_and_settings_never_mix(tmp_path):
    path = str(tmp_path / "c.db")
    cache(model="model-a", path=path).set("bike", ["doc"], vector=BIKE)
    assert cache(model="model-b", path=path).get_similar("bike!", BIKE) is MISS
    assert cache(model="model-a", path=path, version=2).get_similar("bike!", BIKE) is MISS
    assert cache(model="model-a", path=path).get_similar("bike!", BIKE) == ["doc"]


def test_extra_is_part_of_the_scope():
    c = cache()
    c.set("bike", ["doc"], vector=BIKE, extra={"user": 1})
    assert c.get_similar("bike!", BIKE, extra={"user": 2}) is MISS
    assert c.get_similar("bike!", BIKE, extra={"user": 1}) == ["doc"]


def test_bump_drops_vectors_and_pointers():
    c = cache()
    c.set("bike", ["doc"], vector=BIKE)
    c.get_similar("my bike", BIKE_REWORDED)
    c.bump()
    assert c.get("my bike") is MISS
    assert c.get_similar("my bike", BIKE_REWORDED) is MISS


def test_pointer_dies_with_its_original():
    t = [0.0]
    c = cache(max_entries=2, clock=lambda: t[0])
    c.set("bike", ["doc"], vector=BIKE)
    t[0] = 1
    c.get_similar("my bike", BIKE_REWORDED)  # borrowed wording -> pointer, original touched
    t[0] = 2
    c.set("cake", ["doc-cake"], vector=CAKE)  # cap 2: evicts the least recently used
    t[0] = 3
    with c.store.tx() as db:  # force: original gone, pointer still there
        db.execute("DELETE FROM entries WHERE query = 'bike'")
    assert c.get("my bike") is MISS
    assert c.get_similar("my bike", BIKE_REWORDED) is MISS


def test_index_skips_rows_evicted_after_loading():
    c = cache()
    c.set("bike", ["doc"], vector=BIKE)
    assert c.get_similar("bike?", BIKE) == ["doc"]  # index now loaded
    with c.store.tx() as db:
        db.execute("DELETE FROM entries WHERE query = 'bike'")
    assert c.get_similar("bicycle", BIKE) is MISS  # never a stale or wrong answer


def test_other_process_writes_are_seen(tmp_path):
    path = str(tmp_path / "c.db")
    reader, writer = cache(path=path), cache(path=path)
    assert reader.get_similar("bike", BIKE) is MISS  # loads an empty index
    writer.set("bike", ["doc"], vector=BIKE)
    assert reader.get_similar("my bike", BIKE_REWORDED) == ["doc"]


def test_shadow_mode_never_changes_answers_but_grades_them():
    c = cache(mode="shadow", threshold=None)
    c.set("when did I fix my bike", ["doc-bike", "x"], vector=BIKE)
    assert c.get_similar("when was my bike repaired", BIKE_REWORDED) is MISS
    c.set("when was my bike repaired", ["doc-bike", "y"], vector=BIKE_REWORDED)  # same top doc
    assert c.get_similar("chocolate cake", CAKE) is MISS
    c.set("chocolate cake", ["doc-cake"], vector=CAKE)
    log = c.shadow_log()
    assert [(round(o["sim"], 2), o["same"]) for o in log] == [(0.99, 1), (0.1, 0)]
    assert log[0]["neighbour"] == "when did i fix my bike"
    assert log[1]["neighbour"] is None  # far below log_floor: question text not kept
    assert c.stats()["shadow_observations"] == 2


def test_shadow_grades_a_different_answer_as_wrong():
    c = cache(mode="shadow", threshold=None)
    c.set("my 2023 taxes", ["doc-2023"], vector=BIKE)
    c.get_similar("my 2024 taxes", BIKE_REWORDED)
    c.set("my 2024 taxes", ["doc-2024"], vector=BIKE_REWORDED)
    [obs] = c.shadow_log()
    assert obs["same"] == 0 and obs["guard"] == "number"


def test_disabled_and_off():
    c = cache()
    c.set("bike", ["doc"], vector=BIKE)
    assert Cache(semantic=Semantic(mode="off", model="m")).get_similar("bike", BIKE) is MISS
    import os
    os.environ["DEJA_DISABLED"] = "1"
    try:
        assert c.get_similar("bike", BIKE) is MISS
    finally:
        del os.environ["DEJA_DISABLED"]


def test_dimension_mismatch_is_an_error():
    c = cache()
    c.set("bike", ["doc"], vector=BIKE)
    with pytest.raises(ValueError, match="numbers"):
        c.get_similar("bike", [1.0, 0.0])


def test_wrong_sized_vector_is_refused_before_it_is_saved():
    c = cache()
    c.set("bike", ["doc"], vector=BIKE)
    with pytest.raises(ValueError, match="numbers"):  # index not loaded yet
        c.set("cake", ["doc-cake"], vector=[1.0, 0.0])
    assert c.get("cake") is MISS  # nothing was saved
    assert c.get_similar("my bike", BIKE) == ["doc"]  # later lookups still work
    with pytest.raises(ValueError, match="numbers"):  # index loaded now
        c.set("kite", ["doc-kite"], vector=[1.0, 0.0])
    assert c.get("kite") is MISS
    assert c.stats()["vectors"] == 1
    c.set("bike", ["doc-2d"], vector=[1.0, 0.0])  # the only vector may change size
    assert c.get_similar("bike!", [1.0, 0.0]) == ["doc-2d"]


@pytest.mark.parametrize("bad", [[float("nan"), 1.0, 0.0], [float("inf"), 0.0, 0.0],
                                 [float("-inf"), 1.0, 0.0]])
def test_non_finite_vectors_are_refused(bad):
    with pytest.raises(ValueError, match="finite"):
        pack(bad)
    c = cache()
    with pytest.raises(ValueError, match="finite"):
        c.set("bike", ["doc"], vector=bad)
    assert c.get("bike") is MISS
    c.set("bike", ["doc"], vector=BIKE)
    with pytest.raises(ValueError, match="finite"):
        c.get_similar("my bike", bad)


def test_huge_and_tiny_finite_vectors_still_work():
    assert unpack(pack([1e200, 0.0])).tolist() == [1.0, 0.0]
    assert unpack(pack([1e-200, 0.0])).tolist() == [1.0, 0.0]


def test_nan_similarity_never_passes_the_threshold(monkeypatch):
    c = cache()
    c.set("bike", ["doc"], vector=BIKE)
    monkeypatch.setattr(VectorIndex, "nearest", lambda self, blob: (0, float("nan")))
    assert c.get_similar("my bike", BIKE_REWORDED) is MISS


def test_zero_threshold_is_a_real_threshold():
    c = Cache(semantic=Semantic(mode="on", model="toy", threshold=0.0, guards=[]))
    c.set("when did I fix my bike", ["doc-bike"], vector=BIKE)
    assert c.get_similar("chocolate cake", [0.1, 1.0, 0.0]) == ["doc-bike"]  # cosine ~0.1


def test_replaced_answer_leaves_no_old_vector_behind():
    c = cache()
    c.set("bike", ["doc"], vector=BIKE)
    assert c.get_similar("a bike", BIKE) == ["doc"]  # index now loaded
    c.set("bike", [], vector=BIKE)  # now "nothing found": must not be reused by meaning
    assert c.get_similar("my bike", BIKE_REWORDED) is MISS
    c.set("bike", ["doc-2"], vector=BIKE)
    c.set("bike", ["doc-3"], vector=BIKE)
    assert c.get_similar("my bike", BIKE_REWORDED) == ["doc-3"]
    assert [len(index) for index in c._indexes.values()] == [1]  # no duplicate slots
    c.set("bike", ["doc-4"])  # a write without a vector also drops the old one
    assert c.get_similar("my bike!", BIKE_REWORDED) is MISS


def test_pointer_to_a_nothing_found_answer_is_not_served():
    c = cache()
    c.set("bike", ["doc"], vector=BIKE)
    assert c.get_similar("my bike", BIKE_REWORDED) == ["doc"]  # pointer saved
    c.set("bike", [], vector=BIKE)
    assert c.get("my bike") is MISS  # "nothing found" is never reused by meaning


def test_expired_closest_match_does_not_hide_a_valid_one():
    t = [0.0]
    c = cache(ttl=10, clock=lambda: t[0])
    c.set("when did I fix my bike", ["doc-old"], vector=BIKE)
    t[0] = 5
    c.set("when was my bike repaired", ["doc-bike"], vector=BIKE_REWORDED)
    assert c.get_similar("bike fix date", BIKE) == ["doc-old"]  # index loaded, closest wins
    t[0] = 12  # the closest has expired, the second-best is still valid
    assert c.get_similar("bike fixed when", BIKE) == ["doc-bike"]
    c2 = cache(ttl=10, clock=lambda: t[0])  # same, with the index built after expiry
    t[0] = 0
    c2.set("when did I fix my bike", ["doc-old"], vector=BIKE)
    t[0] = 5
    c2.set("when was my bike repaired", ["doc-bike"], vector=BIKE_REWORDED)
    t[0] = 12
    assert c2.get_similar("bike fixed when", BIKE) == ["doc-bike"]


@pytest.mark.parametrize("numpy", [False, True])
def test_plain_python_and_numpy_agree(monkeypatch, numpy):
    if numpy:
        pytest.importorskip("numpy")
    else:
        monkeypatch.setattr(sem_mod, "_np", None)
    idx = VectorIndex([("a", "a", pack(BIKE)), ("b", "b", pack(CAKE))])
    idx.add("c", "c", pack([0.0, 0.0, 1.0]))
    pos, sim = idx.nearest(pack([0.1, 0.9, 0.1]))
    assert idx.keys[pos] == "b" and sim == pytest.approx(0.9 / (0.83 ** 0.5), abs=1e-4)


def test_wilson_upper_is_cautious_with_few_samples():
    assert wilson_upper(0, 10) > 0.25
    assert wilson_upper(0, 300) < 0.013
    assert wilson_upper(0, 0) == 1.0


def test_calibrate_refuses_without_enough_evidence_then_suggests():
    few = [{"sim": 0.97, "guard": None, "same": True}] * 10
    assert calibrate(few)["suggested"] is None
    assert "not enough evidence" in calibrate(few)["reason"]
    assert calibrate([])["reason"].startswith("no observations")
    # 400 good near matches at 0.95, plus wrong ones at 0.90 that a low threshold would reuse
    many = [{"sim": 0.95, "guard": None, "same": True}] * 400 + \
           [{"sim": 0.90, "guard": None, "same": False}] * 20 + \
           [{"sim": 0.99, "guard": "number", "same": False}] * 50 + \
           [{"sim": None, "guard": None, "same": False}] * 100
    report = calibrate(many, max_wrong=0.02)
    assert report["suggested"] == 0.91
    row = next(r for r in report["rows"] if r["threshold"] == 0.91)
    assert row["reused"] == 400 and row["wrong"] == 0 and row["reuse_rate"] == 400 / 570


def test_cache_calibrate_reads_its_own_log():
    c = cache(mode="shadow", threshold=None)
    c.set("bike", ["doc"], vector=BIKE)
    c.get_similar("my bike", BIKE_REWORDED)
    c.set("my bike", ["doc"], vector=BIKE_REWORDED)
    report = c.calibrate()
    assert report["observations"] == 1 and report["model"] == "toy"
    assert report["suggested"] is None  # 1 question proves nothing
    assert c.reset_shadow_log() == 1


def test_opens_a_version_0_1_cache_file(tmp_path):
    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE entries (key TEXT PRIMARY KEY, kind TEXT NOT NULL, query TEXT NOT "
               "NULL, value TEXT NOT NULL, negative INTEGER NOT NULL DEFAULT 0, cost_ms REAL, "
               "created REAL NOT NULL, last_used REAL NOT NULL, expires REAL, hits INTEGER NOT "
               "NULL DEFAULT 0)")
    db.commit()
    db.close()
    c = cache(path=str(path))
    c.set("bike", ["doc"], vector=BIKE)
    assert c.get_similar("bike!", BIKE) == ["doc"]


def test_cli_calibrate_and_stats(tmp_path, capsys):
    from deja.cli import main

    path = str(tmp_path / "c.db")
    c = cache(mode="shadow", threshold=None, path=path)
    c.set("bike", ["doc"], vector=BIKE)
    c.get_similar("my bike", BIKE_REWORDED)
    c.set("my bike", ["doc"], vector=BIKE_REWORDED)
    c.close()
    assert main(["calibrate", path]) == 0
    out = capsys.readouterr().out
    assert "1 questions observed" in out and "no suggestion: not enough evidence" in out
    assert main(["stats", path]) == 0
    assert "1 shadow observations" in capsys.readouterr().out


def test_agrees_replaces_strict_equality_when_grading():
    in_top2 = lambda cached, fresh: bool(cached and fresh) and cached[0] in fresh[:2]  # noqa: E731
    c = Cache(semantic=Semantic(mode="shadow", model="toy", agrees=in_top2))
    c.set("when did I fix my bike", ["doc-bike", "doc-shop"], vector=BIKE)
    c.get_similar("when was my bike repaired", BIKE_REWORDED)
    c.set("when was my bike repaired", ["doc-shop", "doc-bike"], vector=BIKE_REWORDED)
    assert c.shadow_log()[0]["same"] == 1  # top doc differs, but the fresh search agrees


def test_lower_confidence_suggests_with_less_proof():
    obs = [{"sim": 0.95, "guard": None, "same": True}] * 150 + \
          [{"sim": 0.95, "guard": None, "same": False}] * 1
    assert calibrate(obs, max_wrong=0.03)["suggested"] is None
    assert calibrate(obs, max_wrong=0.03, confidence=0.8)["suggested"] == 0.80
    with pytest.raises(ValueError):
        calibrate(obs, confidence=1.0)


def test_audit_checks_up_on_real_reuses():
    c = Cache(semantic=Semantic(mode="on", model="toy", threshold=0.95, outcome=top,
                                audit_rate=1.0))
    c.set("when did I fix my bike", ["doc-bike"], vector=BIKE)
    assert c.get_similar("when was my bike repaired", BIKE_REWORDED) == ["doc-bike"]
    assert c.wants_audit("when was my bike repaired")
    c.set("when was my bike repaired", ["doc-shop"], vector=BIKE_REWORDED)  # fresh disagrees
    [obs] = c.shadow_log()
    assert obs["kind"] == "audit" and obs["same"] == 0
    assert not c.wants_audit("when was my bike repaired")
    assert c.get("when was my bike repaired") == ["doc-shop"]  # the fresh answer replaced it
    assert c.stats()["vectors"] == 2


def test_no_audit_by_default_and_bad_rate():
    c = cache()
    c.set("bike", ["doc"], vector=BIKE)
    c.get_similar("my bike", BIKE_REWORDED)
    assert not c.wants_audit("my bike")
    with pytest.raises(ValueError, match="audit_rate"):
        Semantic(model="m", audit_rate=2)


def test_meaning_hit_on_its_own_question_keeps_the_answer():
    c = cache()
    c.set("when did I fix my bike", ["doc-bike"], vector=BIKE)
    # Skipping get() and asking by meaning for the very same question must not overwrite the
    # saved answer with a pointer to itself.
    assert c.get_similar("When did I fix my bike?", BIKE) == ["doc-bike"]
    assert c.get("when did I fix my bike") == ["doc-bike"]
    assert c.get_similar("when did I fix my bike", BIKE) == ["doc-bike"]
