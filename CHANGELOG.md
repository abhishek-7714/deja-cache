# Changelog

## 0.4.0 (2026-12-12)

- `word_order_guard` (opt-in): refuses matches whose shared words swap places ("A beat B" vs
  "B beat A", "from X to Y" vs "from Y to X"); a phrase moved as a whole is allowed. Not in
  `DEFAULT_GUARDS`: add it with `guards=[*DEFAULT_GUARDS, word_order_guard]`.
- Fix: replacing an answer (for example with "nothing found") now drops its old vector from
  memory, so another question can no longer get that answer by meaning; no duplicate slots.
- Fix: rewordings made in shadow mode (or saved while meaning reuse was on, then reopened with
  it off) are no longer served by `get()`; they stay searchable and serve again once mode is "on".
- Fix: background rewording never overwrites a fresh answer saved for that wording meanwhile.
- Fix: `memoize()` puts the function's module and name in the key, so two memoized functions no
  longer share answers. Memoized results saved by earlier versions are recomputed once.
- Fix: the number guard compares whole numbers, so "-5" vs "5" and "1.2" vs "2.1" are refused.
- Fix: vectors with NaN or infinity are refused when storing and searching.
- Fix: a vector of the wrong size is refused before anything is saved, so it can no longer break
  later lookups.
- Fix: an expired closest match (or a rewording whose answer is gone) no longer hides a valid
  second-best match.
- Fix: bad rewording vectors are counted in `reword_errors` instead of failing the background
  job, and `close()` closes the file even when a background job failed.
- Fix: `threshold=0.0` is honoured instead of acting like 1.0.
- Fix: `bump()` is one transaction, so workers bumping at once each get their own number and no
  fresh result is deleted by mistake.
- Fix: a meaning hit for a question that already has its own saved answer (calling
  `get_similar()` without `get()` first) no longer overwrites that answer with a pointer to itself.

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
