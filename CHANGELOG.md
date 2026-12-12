# Changelog

## Unreleased

- `word_order_guard` (opt-in): refuses matches whose shared words swap places ("A beat B" vs
  "B beat A", "from X to Y" vs "from Y to X"); a phrase moved as a whole is allowed. Not in
  `DEFAULT_GUARDS`: add it with `guards=[*DEFAULT_GUARDS, word_order_guard]`.

## 0.3.0

- `Semantic(reword=..., embed=...)`: after a new answer is saved, deja stores guard-checked
  rewordings of the question (made in the background) as extra ways to find it.
- `deja.extras.claude_reworder()`: a ready-made reworder using Claude (optional
  `deja-cache[claude]` extra).
- `Cache.wait()` waits for background rewording; `close()` waits too.
- `deja stats` and `Cache.stats()` report rewordings stored, dropped by guards, and errors.
- Optional extras: `deja-cache[fast]` (NumPy), `deja-cache[claude]`.
- Ships type hints (`py.typed`).

## 0.2.0

- Opt-in meaning matches: `Semantic(mode="off" | "shadow" | "on")`, `Cache.get_similar()`,
  vectors stored with `Cache.set(..., vector=...)`.
- Shadow mode, `deja calibrate` (Wilson upper bound; `--max-wrong`, `--confidence`), `agrees=`.
- Negation and number guards; "nothing found" is never reused by meaning.
- Audit check-ups for meaning hits (`audit_rate`, `Cache.wants_audit()`).
- Opens 0.1 cache files and adds the new columns.

## 0.1.0

- Exact-match cache with versioned keys, `bump()`, TTLs, short-lived "nothing found" entries,
  embedding cache, stats, `memoize`, CLI.
