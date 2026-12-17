---
name: run-checks
description: Run the project's full quality gate (ruff lint, ruff format, mypy strict, pytest) and fix failures. Use before declaring any code change done, or when asked to "check", "lint", "verify" or "make CI green".
---

# Run checks

Run from the repository root, in this order (cheap → expensive), and fix each stage before moving on:

```bash
uv run ruff check --fix .      # lint + import sorting, autofix what is safe
uv run ruff format .           # formatting (line length 120)
uv run mypy                    # strict type checking of src/, tests/, scripts/
uv run pytest                  # test suite
```

Or everything at once (same as the Definition of Done in AGENTS.md):

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
```

## Fixing typical failures

- **I001 (unsorted imports)** — run `uv run ruff check --fix .`; blocks must be stdlib / third-party /
  `ocr_utils_2`, separated by blank lines.
- **E501 (line too long)** — run `ruff format` first; if a string/comment is still too long, split it.
- **mypy `Missing type parameters` / `no-untyped-def`** — add full annotations; do not add `# type: ignore`
  without an error code and a reason (`# type: ignore[import-untyped]  # lib has no stubs`).
- **mypy `import-untyped` for a third-party lib** — first try installing stubs (`uv add --dev types-<lib>`),
  otherwise add a `[[tool.mypy.overrides]]` section for that module in `pyproject.toml`.
- **pytest failure** — rerun only the failing test with `uv run pytest tests/path.py::test_name -x -vv`;
  fix the code, not the test, unless the test is wrong.

Never "fix" a failure by disabling a rule globally, deleting a test, or adding `--cov`/`-p no:` hacks
to `addopts` without the user's consent. Coverage report on demand: `uv run pytest --cov`.
