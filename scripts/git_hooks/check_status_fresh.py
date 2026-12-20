#!/usr/bin/env python3
"""Git-хук pre-commit: не пропускает изменения в research/<направление>/ без обновления docs/status.md.

Сам текст статуса скрипт не пишет: для этого нужно понимать результаты. Он останавливает коммит и объясняет, что
обновить, а делает это агент или человек. Только stdlib: хук запускается любым ``python3`` без venv проекта.
"""

from __future__ import annotations

from collections.abc import Iterable
import re
import subprocess
import sys

STATUS_PATH = "docs/status.md"
HOOK_ID = "status-fresh"


def _staged_diff(*args: str) -> str:
    command = ["git", "diff", "--cached", "--no-color", "--no-ext-diff", "--no-renames", *args]
    return subprocess.run(command, capture_output=True, encoding="utf-8", check=True, timeout=30).stdout


def changed_directions(paths: Iterable[str]) -> list[str]:
    """Вернуть направления, файлы которых есть среди путей; `_template` и файлы в корне research/ не считаются."""
    names = set()
    for path in paths:
        parts = path.split("/")
        if len(parts) > 2 and parts[0] == "research" and parts[1][0] not in "._":
            names.add(parts[1])
    return sorted(names)


def is_mentioned(direction: str, status_diff: str) -> bool:
    """Проверить, что среди изменённых строк status.md есть строка об этом направлении."""
    name_re = re.compile(rf"(?<![\w-]){re.escape(direction)}(?![\w-])")
    changed_lines = [line for line in status_diff.splitlines() if re.match(r"[+-](?!\+\+ |-- )", line)]
    return any(name_re.search(line) for line in changed_lines)


def main() -> int:
    staged_paths = _staged_diff("--name-only", "-z").split("\0")
    status_diff = _staged_diff("--unified=0", "--", STATUS_PATH)
    stale = [name for name in changed_directions(staged_paths) if not is_mentioned(name, status_diff)]
    if not stale:
        return 0
    print(
        f"Коммит меняет направления: {', '.join(stale)}, но их строки в {STATUS_PATH} не обновлены.\n"
        "Обновите статус, итог одной фразой, «Сейчас в работе» и «Открытые вопросы» (навык finish-experiment),\n"
        f"затем выполните `git add {STATUS_PATH}` и повторите коммит.\n"
        f"Если состояние направления не изменилось (например, правка оформления): SKIP={HOOK_ID} git commit ..."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
