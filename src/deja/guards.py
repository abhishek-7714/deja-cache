"""Guards: cheap word checks that veto a meaning match even when the vectors look close.

A guard is any function ``guard(earlier_query, new_query) -> str | None``: return a short reason to
refuse the match, or None to allow it. Add your own for traps in your field (doses, tickers,
version numbers) by passing ``guards=[*DEFAULT_GUARDS, my_guard]``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

Guard = Callable[[str, str], "str | None"]

NEGATION = frozenset({
    "no", "not", "without", "never", "none", "nothing", "cant", "cannot", "dont", "doesnt",
    "didnt", "wont", "isnt", "arent", "wasnt", "werent", "shouldnt", "couldnt", "wouldnt",
    "stop", "less", "fewer", "un", "anti", "except", "excluding",
})
NUMBER_WORDS = frozenset({
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "twenty", "thirty", "forty", "fifty", "hundred", "thousand", "million",
    "first", "second", "third", "half", "double", "triple", "single",
})
_WORD = re.compile(r"[^\W_]+")


def words(text: str) -> set[str]:
    """Lower-case words; apostrophes dropped so "don't" == "dont"."""
    return set(_WORD.findall(text.casefold().replace("'", "").replace("\u2019", "")))


def _numbers(w: set[str]) -> set[str]:
    return {x for x in w if x.isdigit() or x in NUMBER_WORDS}


def negation_guard(earlier: str, new: str) -> str | None:
    """Refuse when one question has a negating word ("not", "without") the other lacks."""
    a, b = words(earlier) & NEGATION, words(new) & NEGATION
    return None if a == b else "negation"


def number_guard(earlier: str, new: str) -> str | None:
    """Refuse when the numbers differ ("2023" vs "2024", "first" vs "second")."""
    return None if _numbers(words(earlier)) == _numbers(words(new)) else "number"


DEFAULT_GUARDS: tuple[Guard, ...] = (negation_guard, number_guard)


def check(guards: Sequence[Guard], earlier: str, new: str) -> str | None:
    """The first guard's reason to refuse, or None when every guard allows the match."""
    for guard in guards:
        reason = guard(earlier, new)
        if reason:
            return reason
    return None
