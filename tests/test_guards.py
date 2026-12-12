"""word_order_guard: swaps are refused, a phrase moved as a whole is allowed."""

import pytest

from deja import word_order_guard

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
