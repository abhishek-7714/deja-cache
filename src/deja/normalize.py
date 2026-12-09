"""Turn a query into its cache form: same meaning-bearing text, without cosmetic differences."""

from __future__ import annotations

import re
import unicodedata

_SPACE = re.compile(r"\s+")
_TRAILING = re.compile(r"[\s?!.]+$")


def normalize(text: str) -> str:
    """Conservative cleanup: unicode form, case, whitespace, trailing ``?!.``.

    Deliberately does *not* remove words, stop-words or inner punctuation: "not", "without",
    numbers and code tokens change meaning, and a wrong cache hit is silent.
    """
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _SPACE.sub(" ", text).strip()
    return _TRAILING.sub("", text)
