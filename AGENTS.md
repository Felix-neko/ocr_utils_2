# AGENTS.md

Единый источник правды для ИИ-агентов, пишущих код (Claude Code, Codex, OpenCode, Antigravity, Gemini CLI, Cursor,
GitHub Copilot, ...). Агент-специфичные файлы (`CLAUDE.md`, `.claude/`, `.codex/`, `.cursor/`, `.gemini/`,
`.opencode/`, `.github/copilot-instructions.md`) только ссылаются сюда — **правьте этот файл, а не их**.

## Проект

`ocr_utils_2` — Python-библиотека с утилитами для OCR-пайплайнов. Ранняя стадия: единственная runtime-зависимость — `pydantic` (схема отметок `spread_marks`).

- Только Python **3.11** (`requires-python = ">=3.11,<3.12"`), управление через **uv** (бэкенд `uv_build`).
- `src`-layout: код пакета в `src/ocr_utils_2/`, тесты в `tests/`, тестовые данные в `tests/data/`.
- Пакет типизирован (`py.typed`), mypy работает в режиме `strict`.
- Разработчик пользуется **PyCharm с интерактивным отладчиком** — код должен быть удобен для отладки (см. ниже).

```
src/ocr_utils_2/        код библиотеки (публичный API реэкспортируется из __init__.py)
tests/                  набор тестов pytest; в conftest.py — общие фикстуры (например, `data_dir`)
tests/data/             небольшие статические тестовые фикстуры (изображения, ожидаемые результаты)
research/               эксперименты, по папке на направление (правила — в `research/README.md`)
docs/                   `status.md` — состояние исследований, `backlog.md` — задачи на будущее,
                        `data_layout.md` — хранилище, наборы данных и ограничения дисков
scripts/agent_hooks/    hooks.py — общая логика хуков для всех ИИ-агентов (guard / format / check)
scripts/git_hooks/      git-хуки, подключённые через pre-commit (подписи ИИ, свежесть docs/status.md и docs/backlog.md)
.agents/skills/         канонические Agent Skills (SKILL.md); .claude/skills — симлинк на эту папку
```

## Команды

Всегда через `uv run` — никогда не вызывайте `pip`, `python -m venv` или глобальные `python`/`pytest`.

| Задача | Команда |
|---|---|
| Установить / синхронизировать окружение | `uv sync` |
| Запустить тесты | `uv run pytest` (один тест: `uv run pytest tests/test_x.py::test_name`) |
| Покрытие | `uv run pytest --cov` |
| Линтер (+ автоисправление) | `uv run ruff check --fix .` |
| Форматирование | `uv run ruff format .` |
| Проверка типов | `uv run mypy` |
| Все pre-commit-хуки | `uv run pre-commit run --all-files` |
| Добавить runtime-зависимость | `uv add <pkg>` |
| Добавить dev-зависимость | `uv add --dev <pkg>` |

## Стиль кода

- Длина строки **120**. За форматирование отвечает `ruff format` — не форматируйте вручную.
- Импорты сортирует ruff (правила isort) в отдельные блоки, разделённые пустой строкой:
  1. стандартная библиотека, 2. сторонние (внешние) пакеты, 3. собственный пакет `ocr_utils_2`.
  Используйте абсолютные импорты (`from ocr_utils_2.x import y`), без относительных импортов между подпакетами.
- Полные аннотации типов у всех функций (mypy `--strict`). Предпочитайте типы из `collections.abc`, `X | None`,
  встроенные дженерики (`list[str]`). Избегайте `Any`, кроме как на границе ввода-вывода.
- Docstring'и в стиле Google для публичных функций/классов; комментарии объясняют *зачем*, а не *что*.
- Промпты для LLM/VLM храните в `prompts/` парами `<name>.md.j2` (EN) + `<name>.ru.md.j2` (RU) и обновляйте оба
  файла синхронно (см. навык `bilingual-prompts`; контролируется `tests/test_prompt_translations.py`).
- Предпочитайте `pathlib.Path` вместо `os.path`; чистые функции вместо скрытого глобального состояния.
- Никогда не глушите исключения молча; выбрасывайте конкретные исключения с полезными сообщениями.

## Код, удобный для отладки (PyCharm)

- **Не** добавляйте `--cov` (и другие трассирующие плагины) в `addopts` pytest: coverage перехватывает
  `sys.settrace` и ломает брейкпоинты. Покрытие запускается явно: `uv run pytest --cov`.
- Храните промежуточные результаты в именованных локальных переменных вместо гигантских однострочников — их проще
  смотреть в отладчике.
- Тесты должны запускаться по отдельности (без зависимости от порядка, без общего изменяемого состояния между тестами).

## Тесты

- Каждое изменение поведения или новая функция сопровождается pytest-тестом в `tests/` (`test_<module>.py`).
- Простой `assert`, `@pytest.mark.parametrize` для таблиц случаев, `tmp_path` для файлов, фикстуры в
  `conftest.py`. Статические фикстуры кладутся в `tests/data/` (держите их маленькими; обращайтесь через фикстуру
  `data_dir`).
- Тесты не должны требовать доступа к сети или системных OCR-движков, если только они не помечены и не пропускаются
  при их отсутствии.

## Исследования

- Продолжаете работу или начинаете новое направление — сначала прочитайте [docs/status.md](docs/status.md).
- Эксперименты ведите через навыки `start-experiment` и `finish-experiment`; правила — в
  [research/README.md](research/README.md).
- Критерий успеха записывайте до прогона. После прогона критерий и эталон меняйте только с согласия пользователя.
- Меняете `research/<направление>/` — обновите его строки в `docs/status.md` в том же коммите, иначе git-хук
  `status-fresh` остановит коммит. `SKIP=status-fresh git commit ...` — только если состояние направления не изменилось.

## Задачи на будущее

- Недоделанное и отложенное записывайте в [docs/backlog.md](docs/backlog.md) по тематикам, навык `backlog`.
- Сделанное и проверенное отметьте там `[x]`: строку удалит хук. Хук конца хода не чаще раза в час просит сверить список.
- Git-хук `backlog-fresh` остановит коммит, если задачи с метками изменённых направлений не сверены.
  `SKIP=backlog-fresh git commit ...` — только если список уже верен.

## Зависимости

- Добавляйте/удаляйте через `uv add` / `uv remove` (dev: `--dev`). **Никогда не правьте `uv.lock` вручную.**
  Коммитьте `uv.lock`.
- Держите runtime-зависимости минимальными; тяжёлые опциональные движки — в optional extras
  (`uv add --optional <extra> <pkg>`).

## Критерии готовности (Definition of Done)

Изменение считается законченным, только когда всё это проходит:

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
```

Агенты с поддержкой хуков запускают это автоматически в конце хода (`scripts/agent_hooks/hooks.py check`).

## Ограничения (обеспечиваются хуками там, где агент их поддерживает)

- Никаких `pip install` / `uv pip install` / `python -m venv` — используйте `uv add` / `uv sync`.
- Никаких ручных правок `uv.lock` и файлов внутри `.venv/`.
- Никакого force-push, никакого `rm -rf` по `/`, `~`, `..`. Не коммитьте и не пушьте, пока пользователь не попросит.
- Никаких прямых записей/правок в `/mnt/dump3/yandex_disk_linux_baby_zergling` (живой корень синхронизации
  Яндекс.Диска; см. `docs/data_layout.md`). Изменения (например, проставление тегов ориентации RAF) должны идти через
  сгенерированный скрипт вне Яндекс.Диска, который проверяет `yandex-disk status` после остановки демона
  (см. навык `raf-orientation`). Исключение того же рода — `python -m ocr_utils_2.spread_marks apply/undo`
  (навык `spread-marks`): команда сама проверяет, что демон остановлен.
- Никаких `pgrep -f` / `pkill -f` без разрыва символьным классом (`[e]xiftool`) и никаких `while pgrep ...` — ждите
  фоновые процессы по сохранённому `$PID` (`setsid ... & PID=$!`, `kill -0 "$PID"`).
- Никакого рекурсивного поиска от `/` (`find /`, `grep -r ... /`, `rg ... /` упираются в 11 ТБ `/mnt/dump3`),
  никакого `/mnt/SYSTEM` в неверном регистре (используйте строчное `/mnt/system`) и никакого `rm` для `*.sqlite`
  или `~/Projects/mts_markup`.
- Не коммитьте файлы IDE (`.idea/` в git-ignore) и секреты.
- Сообщения коммитов пишите на русском: короткий заголовок, пустая строка, затем список изменений. Имена файлов,
  команд и инструментов оставляйте как есть.
- Не добавляйте в сообщения коммитов и описания PR подписи ИИ-агентов (`Co-Authored-By: Claude ...`,
  «Generated with ...») и идентификаторы или ссылки на сессии (`Claude-Session: ...`). Из коммитов их вырезает
  git-хук `commit-msg` (`scripts/git_hooks/strip_ai_attribution.py`), описания PR никто не проверяет.

## Раскладка инструментов агентов

| Агент | Инструкции | Навыки (skills) | Хуки |
|---|---|---|---|
| Claude Code | `CLAUDE.md` → `@AGENTS.md` | `.claude/skills` → `.agents/skills` | `.claude/settings.json` |
| Codex | `AGENTS.md` | `.agents/skills` | `.codex/hooks.json` |
| Antigravity | `AGENTS.md` | `.agents/skills` | `.agents/hooks.json` |
| OpenCode | `AGENTS.md` | `.agents/skills` | `.opencode/plugins/agent-hooks.js` |
| Cursor | `AGENTS.md` | `.agents/skills` | `.cursor/hooks.json` |
| Gemini CLI | `AGENTS.md` через `.gemini/settings.json` | `.agents/skills` | — |
| GitHub Copilot | `AGENTS.md`, `.github/copilot-instructions.md` | `.agents/skills` | — |

При изменении поведения хуков правьте `scripts/agent_hooks/hooks.py` и его тесты (`tests/test_agent_hooks.py`);
конфиги отдельных агентов должны только привязывать к нему события.
