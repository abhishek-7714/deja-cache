"""Guards: negation, numbers, and word order (swaps refused, a moved phrase allowed)."""

import time

import pytest

from deja import negation_guard, number_guard, word_order_guard
from deja.guards import _is_one_block_move

SWAPS = [
    ("did Alice beat Bob", "did Bob beat Alice"),
    ("flights from Delhi to Pune", "flights from Pune to Delhi"),
    ("is gold heavier than lead", "is lead heavier than gold"),
    ("convert dollars to euros", "convert euros to dollars"),
    ("convert USD to EUR", "convert EUR to USD"),  # role word "to" anchors the swap
    ("flights from New York to Los Angeles", "flights from Los Angeles to New York"),
]
ALLOWED = [
    ("in 2010 he moved to Paris", "he moved to Paris in 2010"),  # one phrase moved
    ("best laptop for students under 500", "best laptop under 500 for students"),
    ("how do I fix my bike chain", "how to fix bike chain"),  # same order, fewer words
    ("when did I fix my bike", "When did I fix my bike?"),  # identical words
    ("kite tail length", "best kite tail length for beginners"),  # extra words only
    ("", ""),
    ("", "kite tail length"),
    ("what is it", "is it what"),  # filler words only: nothing to compare
    ("don\u2019t fix the bike chain", "don't fix the bike chain"),  # curly apostrophe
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


# Known limits, pinned so a change in behaviour is a deliberate choice (see the docstring).
@pytest.mark.parametrize(("earlier", "new"), [
    ("convert USD EUR", "convert EUR USD"),  # two neighbours trade places, nothing anchors them
    ("did he call her", "did she call him"),  # pronouns are filler words
])
def test_known_limits_are_allowed(earlier, new):
    assert word_order_guard(earlier, new) is None


def test_repeated_word_counts_at_its_first_place():
    long_one, short_one = "Bob beat Alice and Alice beat Bob", "Alice beat Bob"
    assert word_order_guard(long_one, short_one) == "word order"
    assert word_order_guard(short_one, long_one) == "word order"


@pytest.mark.parametrize(("earlier", "new", "expected"), [
    ("when did I fix my bike", "when did I not fix my bike", "negation"),
    ("bike repair without tools", "bike repair with tools", "negation"),
    ("don't oil the chain", "dont oil the chain", None),  # apostrophes do not matter
    ("kite tail length", "kite tail length", None),
])
def test_negation_guard(earlier, new, expected):
    assert negation_guard(earlier, new) == expected


@pytest.mark.parametrize(("earlier", "new", "expected"), [
    ("taxes for 2023", "taxes for 2024", "number"),
    ("first kite flight", "second kite flight", "number"),
    ("bike repair", "bike repair", None),
    ("kite at -5 degrees", "kite at 5 degrees", "number"),       # the sign counts
    ("bike pump version 1.2", "bike pump version 2.1", "number"),  # digit order counts
    ("tax rate 1.5", "tax rate 15", "number"),                    # the decimal point counts
    ("tax years 2023-2024", "tax years 2023 to 2024", None),      # a dash between is no sign
    ("kite model x-7 tails", "kite model x 7 tails", None),
    ("bike pump version 1.2", "is bike pump version 1.2 out yet?", None),
])
def test_number_guard(earlier, new, expected):
    assert number_guard(earlier, new) == expected
