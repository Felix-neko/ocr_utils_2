# ocr_utils_2

Утилиты для OCR-пайплайнов. Python 3.11, [uv](https://docs.astral.sh/uv/), src-layout, pytest, ruff, mypy (strict).

## Быстрый старт

```bash
uv sync                           # создаёт .venv (Python 3.11), ставит пакет editable + dev-зависимости
uv run pre-commit install         # git-хуки: ruff + mypy, свежесть docs/status.md и docs/backlog.md, вырезание подписей ИИ
uv run pytest                     # тесты
```

| Задача | Команда |
|---|---|
| Тесты | `uv run pytest` |
| Покрытие | `uv run pytest --cov` |
| Линтер (+автоисправление, сортировка импортов) | `uv run ruff check --fix .` |
| Форматирование (120 символов) | `uv run ruff format .` |
| Типы | `uv run mypy` |
| Всё сразу | `uv run pre-commit run --all-files` |
| Зависимость | `uv add <pkg>` / `uv add --dev <pkg>` |

Импорты сортирует ruff: блоки stdlib / внешние пакеты / `ocr_utils_2`, разделённые пустой строкой.

## Структура

```
src/ocr_utils_2/       код библиотеки
tests/                 тесты pytest (conftest.py, данные — в tests/data/)
scripts/agent_hooks/   общие хуки для ИИ-агентов
AGENTS.md              инструкции для ИИ-агентов (единый источник правды)
```

## PyCharm и интерактивная отладка

Каталог `.idea/` в git не попадает, поэтому на новой машине нужно один раз:

1. **Settings → Python Interpreter → Add Interpreter → Add Local Interpreter → uv**
   (или *Select existing* → `<проект>/.venv/bin/python`) после `uv sync`.
2. ПКМ по `src` → **Mark Directory as → Sources Root**, по `tests` → **Test Sources Root**;
   `.venv`, `.mypy_cache`, `.ruff_cache`, `.pytest_cache` → **Excluded**.
3. **Settings → Tools → Python Integrated Tools**: Default test runner — pytest, Docstring format — Google.

Тесты отлаживаются из гаттера (зелёная стрелка → *Debug*). В `addopts` pytest намеренно **нет `--cov`**:
coverage перехватывает `sys.settrace`, и брейкпоинты перестают срабатывать. Покрытие запускается отдельно:
`uv run pytest --cov`.

## ИИ-агенты

Все агенты читают [`AGENTS.md`](AGENTS.md), а агент-специфичные файлы только ссылаются на него:

| Агент | Инструкции | Навыки (skills) | Хуки |
|---|---|---|---|
| Claude Code | `CLAUDE.md` → `@AGENTS.md` | `.claude/skills` → симлинк на `.agents/skills` | `.claude/settings.json` |
| Codex | `AGENTS.md` | `.agents/skills` | `.codex/hooks.json` |
| Antigravity | `AGENTS.md` | `.agents/skills` | `.agents/hooks.json` |
| OpenCode | `AGENTS.md` | `.agents/skills` | `.opencode/plugins/agent-hooks.js` |
| Cursor | `AGENTS.md` | `.agents/skills` | `.cursor/hooks.json` |
| Gemini CLI | `.gemini/settings.json` → `AGENTS.md` | `.agents/skills` | — |
| GitHub Copilot | `AGENTS.md`, `.github/copilot-instructions.md` | `.agents/skills` | — |

Навыки (`.agents/skills/*/SKILL.md`): `run-checks`, `add-dependency`, `write-tests`, `new-module`,
`code-review-local`, `raf-orientation`, [`reshoot-review`](.agents/skills/reshoot-review/SKILL.md),
[`spread-marks`](.agents/skills/spread-marks/SKILL.md), [`ink-glare`](.agents/skills/ink-glare/SKILL.md), `start-experiment`, `finish-experiment`.
Их переносимость проверяет `tests/test_agent_skills.py`.

`reshoot-review` помогает проверять фотографии журнальных разворотов и составлять списки на доскан.
Все [команды стенда](.agents/skills/reshoot-review/references/stand.md) запускаются из этого проекта.
Для чтения номеров страниц нужен системный Tesseract с языком `rus`, для русских подписей — DejaVu Sans.
Поиск повторов использует AKAZE из `cv2.xfeatures2d` в сборке OpenCV 5 с дополнительными модулями.

```bash
uv sync --extra review
uv run --extra review python -m ocr_utils_2.spread_defects --help
uv run --extra review python -m ocr_utils_2.defocus_detection --help
uv run --extra review python -m ocr_utils_2.frame_flags --help
uv run --extra review python -m ocr_utils_2.spread_marks --help
```

`spread-marks` убирает в `.removed` обложки и форзацы подшивок и лишние кадры и пишет рядом с кадром XMP-сайдкар
(`IMG_0001.xmp`, виден в XnView) с отметкой «игнорировать левую или правую страницу» или «не резать разворот».
В сайдкаре хранится SHA-256 кадра: при замене кадра отметка устаревает. Читать отметки из кода —
`ocr_utils_2.spread_marks.pages_to_process(path)` (нужен только `pydantic`). Формат описан pydantic-моделями
(`spread_marks/marks.py`); `python -m ocr_utils_2.spread_marks schema` печатает их JSON Schema и словарь тегов.

Субагенты Claude Code (`.claude/agents/`): `code-reviewer`, `test-writer` — короткие обёртки над навыками
`code-review-local` и `write-tests`. Субагент `spread-marker` (навык `spread-marks`, по тому или выпуску) есть во всех
средах: `.claude/agents/`, `.codex/agents/`, `.gemini/agents/`, `.opencode/agents/`.

Хуки всех агентов вызывают один скрипт `scripts/agent_hooks/hooks.py` (тесты — `tests/test_agent_hooks.py`):

- **guard** (перед командой или правкой) — блокирует установку через pip, ручное создание venv, правку `uv.lock`
  и `.venv/`, force-push и `rm -rf` по `/`, `~`, `..`;
- **format** (после правки) — `ruff check --fix` и `ruff format` на изменённых `.py`;
- **check** (в конце хода агента) — ruff, mypy и pytest; при ошибке результат возвращается агенту на доработку.
  Если код с прошлого успешного прогона не менялся, проверка пропускается.

Codex и Antigravity запускают проектные хуки только после того, как проекту доверяют (в Codex — команда `/hooks`).
