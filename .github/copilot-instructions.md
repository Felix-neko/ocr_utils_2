# Copilot instructions

Follow [AGENTS.md](../AGENTS.md) — the single source of truth for this repository (Python 3.11, uv, src layout,
ruff with line length 120 and sorted import blocks stdlib / third-party / `ocr_utils_2`, mypy strict, pytest).

Key commands: `uv sync`, `uv run pytest`, `uv run ruff check --fix .`, `uv run ruff format .`, `uv run mypy`.
Never use `pip install` or edit `uv.lock`; add dependencies with `uv add` / `uv add --dev`.
