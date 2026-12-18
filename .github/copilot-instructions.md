# Инструкции для Copilot

Следуйте [AGENTS.md](../AGENTS.md) — это единый источник правды для репозитория (Python 3.11, uv, src-layout,
ruff с длиной строки 120 и отсортированными блоками импортов stdlib / сторонние / `ocr_utils_2`, mypy strict, pytest).

Основные команды: `uv sync`, `uv run pytest`, `uv run ruff check --fix .`, `uv run ruff format .`, `uv run mypy`.
Никогда не используйте `pip install` и не правьте `uv.lock`; зависимости добавляйте через `uv add` / `uv add --dev`.
