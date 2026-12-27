#!/usr/bin/env python3
"""Список задач docs/backlog.md: удаление выполненного, проверка формата и свежести.

Подкоманды:
    prune   удалить задачи, отмеченные `[x]` (вызывают хук конца хода и pre-commit)
    commit  git-хук pre-commit: prune, формат и напоминание сверить задачи тех частей проекта, которые меняет коммит

Сделана ли задача, решает агент или человек: скрипт этого не угадывает. Удалённое остаётся в истории git. Только stdlib.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path
import re
import subprocess
import sys

from check_status_fresh import changed_directions, is_mentioned

BACKLOG_PATH = "docs/backlog.md"
HOOK_ID = "backlog-fresh"
MAX_LINES = 150
MAX_LINE_CHARS = 300

DONE_RE = re.compile(r"^- \[[xX]\] ")
TASK_RE = re.compile(r"^- \[ \] `([\w-]+)` — \S")
PACKAGE_PREFIX = "src/ocr_utils_2/"


def prune(text: str) -> tuple[str, list[str]]:
    """Вернуть текст без выполненных задач (вместе с их строками-продолжениями) и список удалённых задач."""
    kept: list[str] = []
    removed: list[str] = []
    in_done = False
    for line in text.splitlines(keepends=True):
        if DONE_RE.match(line):
            in_done = True
            removed.append(line.strip())
        elif not (in_done and line.startswith("  ")):
            in_done = False
            kept.append(line)
    return "".join(kept), removed


def format_problems(text: str) -> list[str]:
    """Проверить, что каждая задача лежит в тематике и записана как «- [ ] `метка` — что сделать»."""
    lines = text.splitlines()
    problems = [f"строк {len(lines)}, лимит {MAX_LINES}"] if len(lines) > MAX_LINES else []
    in_section = False
    for number, line in enumerate(lines, start=1):
        in_section = in_section or line.startswith("## ")
        if len(line) > MAX_LINE_CHARS:
            problems.append(f"строка {number}: символов {len(line)}, лимит {MAX_LINE_CHARS}")
        if not in_section or not line.startswith(("- ", "* ")) or DONE_RE.match(line):
            continue
        if not TASK_RE.match(line):
            problems.append(f"строка {number}: нужен вид «- [ ] `метка` — что сделать»")
    return problems


def open_tags(text: str) -> set[str]:
    """Вернуть метки незакрытых задач."""
    return {match.group(1) for line in text.splitlines() if (match := TASK_RE.match(line))}


def changed_areas(paths: Iterable[str]) -> set[str]:
    """Вернуть направления research/ и модули пакета, которых касаются пути."""
    paths = list(paths)
    modules = {
        path.removeprefix(PACKAGE_PREFIX).split("/")[0].removesuffix(".py")
        for path in paths
        if path.startswith(PACKAGE_PREFIX)
    }
    return modules | set(changed_directions(paths))


def prune_file(file: Path) -> list[str]:
    """Удалить выполненные задачи из файла и вернуть их; файл без таких задач не перезаписывается."""
    text, removed = prune(file.read_text(encoding="utf-8"))
    if removed:
        file.write_text(text, encoding="utf-8")
    return removed


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, encoding="utf-8", check=True, timeout=30).stdout


def commit_check(file: Path) -> int:
    removed = prune_file(file)
    if removed:
        print(f"Из {BACKLOG_PATH} удалены выполненные задачи:", *removed, sep="\n")
        print(f"Выполните `git add {BACKLOG_PATH}` и повторите коммит.")
        return 1
    text = file.read_text(encoding="utf-8")
    problems = format_problems(text)
    if problems:
        print(f"{BACKLOG_PATH}:", *problems, sep="\n")
        return 1
    diff_args = ("diff", "--cached", "--no-color", "--no-ext-diff", "--no-renames")
    areas = changed_areas(_git(*diff_args, "--name-only", "-z").split("\0"))
    backlog_diff = _git(*diff_args, "--unified=0", "--", BACKLOG_PATH)
    stale = sorted(area for area in areas & open_tags(text) if not is_mentioned(area, backlog_diff))
    if not stale:
        return 0
    print(
        f"Коммит меняет {', '.join(stale)}, но задачи по этим меткам в {BACKLOG_PATH} не сверены.\n"
        "Сделанное отметьте `[x]` (скрипт удалит), недоделанное допишите (навык backlog), затем\n"
        f"`git add {BACKLOG_PATH}` и повторите коммит. Если список уже верен: SKIP={HOOK_ID} git commit ..."
    )
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("prune", "commit"))
    args = parser.parse_args(argv)
    file = Path(BACKLOG_PATH)
    if not file.is_file():
        return 0
    if args.command == "commit":
        return commit_check(file)
    for task in prune_file(file):
        print(task)
    return 0


if __name__ == "__main__":
    sys.exit(main())
