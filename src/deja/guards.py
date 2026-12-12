"""Guards: cheap word checks that veto a meaning match even when the vectors look close.

A guard is any function ``guard(earlier_query, new_query) -> str | None``: return a short reason to
refuse the match, or None to allow it. Add your own for traps in your field (doses, tickers,
version numbers) by passing ``guards=[*DEFAULT_GUARDS, my_guard]``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from itertools import pairwise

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
# A whole number as written: "-5", "1.2", "1,000". A minus counts only when it starts the
# number, so the dash in "2023-2024" or "covid-19" is not a sign. Digits glued to letters
# ("mp3", "2nd") are not numbers here, as before.
_NUMBER = re.compile(r"(?<![\w.,])-?\d+(?:[.,]\d+)*(?!\w)")


def _tokens(text: str) -> list[str]:
    """Lower-case words in reading order; apostrophes dropped so "don't" == "dont"."""
    return _WORD.findall(text.casefold().replace("'", "").replace("\u2019", ""))


def words(text: str) -> set[str]:
    """The distinct lower-case words of ``text``."""
    return set(_tokens(text))


def _numbers(text: str) -> set[str]:
    """Complete numbers (sign and decimals kept) and number words of ``text``."""
    digits = set(_NUMBER.findall(text.replace("\u2212", "-")))  # unicode minus sign
    return digits | (words(text) & NUMBER_WORDS)


# Filler words dropped before comparing word order. Role words ("from", "to", "than", "by")
# are kept on purpose: they carry who-does-what, as in "from Delhi to Pune".
STOP_WORDS = frozenset({
    "a", "an", "the", "of", "in", "on", "at", "for", "with", "and", "or", "but", "is", "are",
    "was", "were", "be", "been", "being", "do", "does", "did", "has", "have", "had", "it", "its",
    "this", "that", "these", "those", "as", "about", "so", "if", "what", "which", "who", "whom",
    "whose", "when", "where", "why", "how", "i", "me", "my", "we", "our", "you", "your", "he",
    "him", "his", "she", "her", "they", "them", "their", "there", "here", "can", "could",
    "should", "would", "will", "shall", "may", "might", "must", "just", "also", "very", "then",
})


def _ordered_words(text: str) -> list[str]:
    """Meaningful words in reading order, each kept once (its first place)."""
    seen: set[str] = set()
    out = []
    for w in _tokens(text):
        if w not in STOP_WORDS and w not in seen:
            seen.add(w)
            out.append(w)
    return out


def _is_one_block_move(a: list[str], b: list[str]) -> bool:
    """True when ``b`` has the same distinct words as ``a`` in the same order, or is ``a`` with one
    stretch of words cut out and put back elsewhere in the same inner order: a phrase that moved
    ("in 2010 he moved" -> "he moved in 2010").

    Linear time: write each word of ``b`` as its place in ``a``, add -1 before and len(a) after,
    and count the steps where the next place is not this place + 1. The same order has 0 such
    breaks, one moved stretch has exactly 3, and any other reordering has more.
    """
    if len(a) != len(b):
        return False
    place = {w: i for i, w in enumerate(a)}
    if len(place) != len(a) or any(w not in place for w in b):
        return False  # repeated words, or not the same words: not a reordering of ``a``
    places = [-1, *(place[w] for w in b), len(a)]
    breaks = sum(1 for x, y in pairwise(places) if y != x + 1)
    return breaks <= 3


def word_order_guard(earlier: str, new: str) -> str | None:
    """Refuse when the shared words swap places ("did Alice beat Bob" vs "did Bob beat Alice",
    "from Delhi to Pune" vs "from Pune to Delhi"). Moving one phrase as a whole is allowed.
    Words that only one question has are ignored here; other guards and the score judge those.

    Known limits (by design, it only looks at word positions):
    - Two adjacent shared words trading places, with nothing else shared to anchor them, look
      like one word that moved, so they are allowed: "convert USD EUR" vs "convert EUR USD".
      Role words help: "convert USD to EUR" vs "convert EUR to USD" is refused.
    - Pronouns are filler words here, so "did he call her" vs "did she call him" is allowed.
    - A repeated word counts at its first place only.
    """
    a, b = _ordered_words(earlier), _ordered_words(new)
    shared = set(a) & set(b)
    a = [w for w in a if w in shared]
    b = [w for w in b if w in shared]
    if _is_one_block_move(a, b):
        return None
    return "word order"


def negation_guard(earlier: str, new: str) -> str | None:
    """Refuse when one question has a negating word ("not", "without") the other lacks."""
    a, b = words(earlier) & NEGATION, words(new) & NEGATION
    return None if a == b else "negation"


def number_guard(earlier: str, new: str) -> str | None:
    """Refuse when the numbers differ ("2023" vs "2024", "first" vs "second")."""
    return None if _numbers(earlier) == _numbers(new) else "number"


DEFAULT_GUARDS: tuple[Guard, ...] = (negation_guard, number_guard)


def check(guards: Sequence[Guard], earlier: str, new: str) -> str | None:
    """The first guard's reason to refuse, or None when every guard allows the match."""
    for guard in guards:
        reason = guard(earlier, new)
        if reason:
            return reason
    return None
