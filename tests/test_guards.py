"""word_order_guard: swaps are refused, a phrase moved as a whole is allowed."""

import time

import pytest

from deja import word_order_guard
from deja.guards import _is_one_block_move

SWAPS = [
    ("did Alice beat Bob", "did Bob beat Alice"),
    ("flights from Delhi to Pune", "flights from Pune to Delhi"),
    ("is gold heavier than lead", "is lead heavier than gold"),
    ("convert dollars to euros", "convert euros to dollars"),
]
ALLOWED = [
    ("in 2010 he moved to Paris", "he moved to Paris in 2010"),  # one phrase moved
    ("best laptop for students under 500", "best laptop under 500 for students"),
    ("how do I fix my bike chain", "how to fix bike chain"),  # same order, fewer words
    ("when did I fix my bike", "When did I fix my bike?"),  # identical words
    ("kite tail length", "best kite tail length for beginners"),  # extra words only
    ("", ""),
]


@pytest.mark.parametrize(("earlier", "new"), SWAPS)
def test_swapped_words_are_refused(earlier, new):
    assert word_order_guard(earlier, new) == "word order"
    assert word_order_guard(new, earlier) == "word order"


@pytest.mark.parametrize(("earlier", "new"), ALLOWED)
def test_same_order_or_moved_phrase_is_allowed(earlier, new):
    assert word_order_guard(earlier, new) is None
    assert word_order_guard(new, earlier) is None


def test_repeated_words_count_once():
    assert word_order_guard("tax tax rules for 2023", "tax rules for 2023") is None


# Made-up words "w0", "w1", ...: none are stop words, so all 5,000 are kept.
LONG = [f"w{i}" for i in range(5000)]
MOVED = LONG[:1000] + LONG[3000:3200] + LONG[1000:3000] + LONG[3200:]  # one phrase moved


def _timed(earlier, new):
    start = time.perf_counter()
    reason = word_order_guard(earlier, new)
    return reason, time.perf_counter() - start


@pytest.mark.parametrize(("new", "expected"), [
    (list(reversed(LONG)), "word order"),
    (MOVED, None),
    (LONG, None),
])
def test_long_prompts_are_fast(new, expected):
    for x, y in ((LONG, new), (new, LONG)):
        reason, seconds = _timed(" ".join(x), " ".join(y))
        assert reason == expected
        assert seconds < 0.5


@pytest.mark.parametrize(("a", "b", "expected"), [
    ([], [], True),
    (["x"], ["x"], True),
    (["x", "y", "z"], ["x", "y", "z"], True),  # same order
    (["x", "y", "z", "v"], ["z", "v", "x", "y"], True),  # "z v" moved to the front
    (["x", "y", "z", "v"], ["x", "z", "v", "y"], True),  # "y" moved to the end
    (["x", "y"], ["y", "x"], True),  # two words: either one counts as the moved stretch
    (["x", "y", "z"], ["z", "y", "x"], False),  # reversed
    (["x", "y", "z", "v"], ["y", "x", "v", "z"], False),  # two separate swaps
    (["x", "y"], ["x"], False),  # not the same words
    (["x", "y"], ["x", "v"], False),
])
def test_is_one_block_move(a, b, expected):
    assert _is_one_block_move(a, b) is expected
