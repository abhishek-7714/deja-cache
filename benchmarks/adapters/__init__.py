"""One adapter per semantic-cache tool, all with the same shape.

Each module defines:
    NAME      short tool name
    VARIANTS  {setting name: options passed to make()}, e.g. guards on / off
    make(threshold, workdir=None, **options) -> object with
        lookup(query, vector) -> list[str] | None     (None = miss; [] = served "nothing found")
        insert(query, value, vector) -> None
        close() -> None                               (optional)
``threshold`` is a cosine similarity; each adapter converts it to the tool's own unit.
Optional: native(cosine) -> the tool's own number (for reporting), SWEEP (other sweep values).
Optional: SETTING, the name of what SWEEP sweeps when it is not a cosine (default "cosine").
Optional: CHECK_UNITS = False (skip the cosine self-test), NEEDS_FRESH = True (lookup gets a
third argument, the fresh value, for tools that call the backend themselves, e.g. vCache).
"""
