# Contributing

Thanks for helping! deja aims to stay small, safe and dependency-free.

```bash
uv sync
uv run pytest            # must pass
uv run ruff check .      # must be clean
```

Ground rules:

- **No required dependencies.** Optional helpers go in `deja/extras.py` and import their library
  only when called; add the library as an optional extra in `pyproject.toml`.
- **Safe by default.** New ways to reuse an answer must be opt-in, measurable in shadow mode, and
  must never reuse "nothing found".
- **Synthetic test data only.** Never put real user questions or documents in tests or issues.
- Add a line to `CHANGELOG.md` for anything users will notice.

Found a wrong reuse? Please open an issue with the two questions (made up if the real ones are
private), the similarity, and your embedding model.

## Releasing (maintainers)

1. Bump `version` in `pyproject.toml` and `src/deja/__init__.py`, add a `CHANGELOG.md` entry.
2. `git tag v<version> && git push origin v<version>`: the `publish` workflow tests, builds and
   uploads to PyPI with trusted publishing (no tokens).
