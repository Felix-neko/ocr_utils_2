# AGENTS.md

Single source of truth for AI coding agents (Claude Code, Codex, OpenCode, Antigravity, Gemini CLI, Cursor,
GitHub Copilot, ...). Agent-specific files (`CLAUDE.md`, `.claude/`, `.codex/`, `.cursor/`, `.gemini/`,
`.opencode/`, `.github/copilot-instructions.md`) only point here — **edit this file, not them**.

## Project

`ocr_utils_2` — a Python library with utilities for OCR pipelines. Early stage: no runtime dependencies yet.

- Python **3.11** only (`requires-python = ">=3.11,<3.12"`), managed by **uv** (`uv_build` backend).
- `src` layout: package code in `src/ocr_utils_2/`, tests in `tests/`, test data in `tests/data/`.
- The package is typed (`py.typed`), mypy runs in `strict` mode.
- The developer uses **PyCharm with the interactive debugger** — keep code debugger-friendly (see below).

```
src/ocr_utils_2/        library code (public API re-exported from __init__.py)
tests/                  pytest suite; conftest.py holds shared fixtures (e.g. `data_dir`)
tests/data/             small static test fixtures (images, expected outputs)
scripts/agent_hooks/    hooks.py — shared hook logic for every AI agent (guard / format / check)
.agents/skills/         canonical Agent Skills (SKILL.md); .claude/skills is a symlink to it
```

## Commands

Always go through `uv run` — never call `pip`, `python -m venv`, or a global `python`/`pytest`.

| Task | Command |
|---|---|
| Install / sync env | `uv sync` |
| Run tests | `uv run pytest` (one test: `uv run pytest tests/test_x.py::test_name`) |
| Coverage | `uv run pytest --cov` |
| Lint (+ autofix) | `uv run ruff check --fix .` |
| Format | `uv run ruff format .` |
| Type check | `uv run mypy` |
| All pre-commit hooks | `uv run pre-commit run --all-files` |
| Add runtime dep | `uv add <pkg>` |
| Add dev dep | `uv add --dev <pkg>` |

## Code style

- Line length **120**. Formatting is owned by `ruff format` — don't hand-format.
- Imports are sorted by ruff (isort rules) into separate blocks divided by a blank line:
  1. standard library, 2. third-party (external) packages, 3. first-party `ocr_utils_2`.
  Use absolute imports (`from ocr_utils_2.x import y`), no relative imports across subpackages.
- Full type hints on all functions (mypy `--strict`). Prefer `collections.abc` types, `X | None`,
  built-in generics (`list[str]`). Avoid `Any` unless at an I/O boundary.
- Google-style docstrings for public functions/classes; comments explain *why*, not *what*.
- Prefer `pathlib.Path` over `os.path`; pure functions over hidden global state.
- Never silently swallow exceptions; raise specific exceptions with useful messages.

## Debugger-friendly code (PyCharm)

- Do **not** add `--cov` (or other tracing plugins) to pytest `addopts`: coverage hooks `sys.settrace` and
  breaks breakpoints. Coverage is run explicitly with `uv run pytest --cov`.
- Keep intermediate results in named local variables instead of giant one-liners — easier to inspect.
- Keep tests runnable individually (no order dependencies, no shared mutable state between tests).

## Tests

- Every behaviour change or new function comes with a pytest test in `tests/` (`test_<module>.py`).
- Plain `assert`, `@pytest.mark.parametrize` for tables of cases, `tmp_path` for files, fixtures in
  `conftest.py`. Static fixtures go to `tests/data/` (keep them small; reference via the `data_dir` fixture).
- Tests must not need network access or system-wide OCR engines unless marked and skipped when missing.

## Dependencies

- Add/remove with `uv add` / `uv remove` (dev: `--dev`). **Never edit `uv.lock` by hand.** Commit `uv.lock`.
- Keep runtime deps minimal; heavy optional engines belong in optional extras
  (`uv add --optional <extra> <pkg>`).

## Definition of Done

A change is finished only when all of these pass:

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
```

Agents with hook support run these automatically at the end of a turn (`scripts/agent_hooks/hooks.py check`).

## Guardrails (enforced by hooks where the agent supports them)

- No `pip install` / `uv pip install` / `python -m venv` — use `uv add` / `uv sync`.
- No manual edits of `uv.lock` or files inside `.venv/`.
- No force-push, no `rm -rf` of `/`, `~`, `..`. Do not commit or push unless the user asks.
- Do not commit IDE files (`.idea/` is git-ignored) or secrets.

## Agent tooling layout

| Agent | Instructions | Skills | Hooks |
|---|---|---|---|
| Claude Code | `CLAUDE.md` → `@AGENTS.md` | `.claude/skills` → `.agents/skills` | `.claude/settings.json` |
| Codex | `AGENTS.md` | `.agents/skills` | `.codex/hooks.json` |
| Antigravity | `AGENTS.md` | `.agents/skills` | `.agents/hooks.json` |
| OpenCode | `AGENTS.md` | `.agents/skills` | `.opencode/plugins/agent-hooks.js` |
| Cursor | `AGENTS.md` | `.agents/skills` | `.cursor/hooks.json` |
| Gemini CLI | `AGENTS.md` via `.gemini/settings.json` | — | — |
| GitHub Copilot | `AGENTS.md`, `.github/copilot-instructions.md` | `.agents/skills` | — |

When changing hook behaviour edit `scripts/agent_hooks/hooks.py` and its tests (`tests/test_agent_hooks.py`);
per-agent config files should only wire events to it.
