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


def _tokens(text: str) -> list[str]:
    """Lower-case words in reading order; apostrophes dropped so "don't" == "dont"."""
    return _WORD.findall(text.casefold().replace("'", "").replace("\u2019", ""))


def words(text: str) -> set[str]:
    """The distinct lower-case words of ``text``."""
    return set(_tokens(text))


def _numbers(w: set[str]) -> set[str]:
    return {x for x in w if x.isdigit() or x in NUMBER_WORDS}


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


def _in_order(a: list[str], b: list[str]) -> set[str]:
    """Words of one longest run of shared words that appears in the same order in both."""
    n, m = len(a), len(b)
    best = [[0] * (m + 1) for _ in range(n + 1)]  # best[i][j]: longest run in a[i:], b[j:]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            best[i][j] = (best[i + 1][j + 1] + 1 if a[i] == b[j]
                          else max(best[i + 1][j], best[i][j + 1]))
    kept: set[str] = set()
    i = j = 0
    while i < n and j < m:
        if a[i] == b[j]:
            kept.add(a[i])
            i, j = i + 1, j + 1
        elif best[i + 1][j] >= best[i][j + 1]:
            i += 1
        else:
            j += 1
    return kept


def _one_block_moved(a: list[str], b: list[str]) -> bool:
    """True when ``b`` is ``a`` with one stretch of words cut out and put back elsewhere,
    in the same inner order: a phrase that moved ("in 2010 he moved" -> "he moved in 2010")."""
    moved = set(a) - _in_order(a, b)
    block_a = [w for w in a if w in moved]
    block_b = [w for w in b if w in moved]
    if block_a != block_b:
        return False  # the moved words changed order among themselves: a swap
    start_a, start_b = a.index(block_a[0]), b.index(block_b[0])
    k = len(block_a)
    return a[start_a:start_a + k] == block_a and b[start_b:start_b + k] == block_b


def word_order_guard(earlier: str, new: str) -> str | None:
    """Refuse when the shared words swap places ("did Alice beat Bob" vs "did Bob beat Alice",
    "from Delhi to Pune" vs "from Pune to Delhi"). Moving one phrase as a whole is allowed.
    Words that only one question has are ignored here; other guards and the score judge those."""
    a, b = _ordered_words(earlier), _ordered_words(new)
    shared = set(a) & set(b)
    a = [w for w in a if w in shared]
    b = [w for w in b if w in shared]
    if a == b or _one_block_moved(a, b):
        return None
    return "word order"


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
