"""Rewording after asking: extra wordings stored as findable pointers. Synthetic data only."""

import pytest

from deja import MISS, Cache, Semantic
from deja.extras import claude_reworder

VEC = {  # toy 3-d "embeddings"
    "when did i fix my bike": [1.0, 0.0, 0.0],
    "when was my bike repaired": [0.0, 0.0, 1.0],
    "bike repair date": [0.0, 0.6, 0.8],
    "when did i not fix my bike": [0.0, 1.0, 0.0],
}
embed = lambda texts: [VEC.get(t, [0.5, 0.5, 0.5]) for t in texts]  # noqa: E731


def make(reword, mode="on", **kw):
    return Cache(":memory:", semantic=Semantic(mode=mode, model="toy", threshold=0.95,
                                               reword=reword, embed=embed, **kw))


def test_rewordings_make_new_wordings_findable():
    c = make(lambda q: ["When was my bike repaired?", "bike repair date"])
    c.set("when did I fix my bike", ["doc-bike"], vector=VEC["when did i fix my bike"])
    c.wait()
    # far from the original's vector, but right on a stored rewording
    assert c.get_similar("when was my bike fixed", [0.0, 0.05, 1.0]) == ["doc-bike"]
    assert c.get("when was my bike repaired") == ["doc-bike"]  # exact hit on a rewording
    s = c.stats()
    assert s["rewordings_kept"] == 2 and s["vectors"] == 3


def test_guards_drop_rewordings_that_change_the_meaning():
    c = make(lambda q: ["when did I not fix my bike", "when did I fix my 2 bikes"])
    c.set("when did I fix my bike", ["doc-bike"], vector=VEC["when did i fix my bike"])
    c.wait()
    assert c.get("when did I not fix my bike") is MISS
    assert c.stats()["rewordings_dropped"] == 2 and c.stats()["rewordings_kept"] == 0


def test_no_rewording_for_nothing_found_or_without_a_vector():
    calls = []
    c = make(lambda q: calls.append(q) or ["x"])
    c.set("when did I fix my bike", [], vector=VEC["when did i fix my bike"])
    c.set("something else", ["doc"])  # no vector: not in the meaning index
    c.wait()
    assert calls == []


def test_never_overwrites_an_existing_answer():
    c = make(lambda q: ["bike repair date"])
    c.set("bike repair date", ["doc-other"])
    c.set("when did I fix my bike", ["doc-bike"], vector=VEC["when did i fix my bike"])
    c.wait()
    assert c.get("bike repair date") == ["doc-other"]


def test_rewordings_die_with_their_answer():
    c = make(lambda q: ["when was my bike repaired"])
    c.set("when did I fix my bike", ["doc-bike"], vector=VEC["when did i fix my bike"])
    c.wait()
    c.bump()
    assert c.get("when was my bike repaired") is MISS
    c2 = make(lambda q: ["when was my bike repaired"])
    c2.set("when did I fix my bike", ["doc-bike"], vector=VEC["when did i fix my bike"])
    c2.wait()
    with c2.store.tx() as db:
        db.execute("DELETE FROM entries WHERE origin IS NULL")
    assert c2.get("when was my bike repaired") is MISS
    assert c2.get_similar("x", [0.0, 0.0, 1.0]) is MISS


def test_a_failing_reworder_never_breaks_set():
    def boom(q):
        raise RuntimeError("api down")
    events = []
    c = Cache(":memory:", on_event=events.append, semantic=Semantic(
        mode="on", model="toy", threshold=0.95, reword=boom, embed=embed))
    c.set("when did I fix my bike", ["doc-bike"], vector=VEC["when did i fix my bike"])
    c.wait()
    assert c.get("when did I fix my bike") == ["doc-bike"]
    assert c.stats()["reword_errors"] == 1
    assert any(e["event"] == "reword_error" for e in events)


def test_max_rewordings_and_settings():
    c = make(lambda q: [f"bike question {w}" for w in "abcdefghij"], max_rewordings=3)
    c.set("when did I fix my bike", ["doc-bike"], vector=VEC["when did i fix my bike"])
    c.wait()
    assert c.stats()["rewordings_kept"] == 3
    with pytest.raises(ValueError, match="embed"):
        Semantic(mode="shadow", model="toy", reword=lambda q: [])


def test_shadow_mode_rewords_but_never_changes_answers():
    c = make(lambda q: ["when was my bike repaired"], mode="shadow")
    c.set("when did I fix my bike", ["doc-bike"], vector=VEC["when did i fix my bike"])
    c.wait()
    assert c.get_similar("when was my bike fixed", [0.0, 0.0, 1.0]) is MISS
    c.set("when was my bike fixed", ["doc-bike"], vector=[0.0, 0.0, 1.0])
    c.wait()
    log = c.shadow_log()
    assert log[-1]["sim"] == pytest.approx(1.0) and log[-1]["same"]


def test_claude_reworder_with_a_fake_client():
    class Block:
        type, text = "text", '{"rewordings": ["a", "b", "c", "d", "e"]}'

    class Client:
        class messages:
            @staticmethod
            def create(**kw):
                assert "temperature" not in kw and kw["model"] == "m"
                return type("R", (), {"content": [Block()]})

    assert claude_reworder(model="m", n=4, client=Client())("q") == ["a", "b", "c", "d"]
