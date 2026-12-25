"""Какие кадры выпуска показывать: пометы стоят в начале и в конце номера, середину смотрим разведкой."""

from __future__ import annotations

from collections.abc import Collection, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ocr_utils_2.baseline_exclusions.frames import FrameRecord, describe, issue_key, issue_slug, list_frames


def pick_numbers(total: int, head: int, tail: int, at: Collection[int] = ()) -> list[int]:
    """Номера кадров (с 1): первые ``head``, последние ``tail`` и ``at``; короткий выпуск берётся целиком."""
    return [n for n in range(1, total + 1) if n <= head or n > total - tail or n in at]


def pick_inventory(
    roots: Iterable[Path], head: int, tail: int, at: Collection[int] = (), per_sheet: int = 4, jobs: int = 4
) -> list[FrameRecord]:
    """Опись только отобранных кадров каждого выпуска.

    Кадры отбираются до чтения с диска: хеши всего журнала считались бы больше десяти минут.

    Args:
        roots: Папки с кадрами.
        head: Кадров с начала выпуска.
        tail: Кадров с конца выпуска.
        at: Номера кадров внутри выпуска (с 1), где разведка нашла пометы.
        per_sheet: Кадров на лист.
        jobs: Потоков на хеширование.

    Returns:
        Записи по выпускам; ``n`` — номер кадра в полном выпуске.
    """
    by_issue: dict[str, list[Path]] = {}
    for path in list_frames(roots):
        by_issue.setdefault(issue_key(path.parent), []).append(path)
    tasks: list[tuple[Path, str, int, str]] = []
    for issue, paths in by_issue.items():
        for i, n in enumerate(pick_numbers(len(paths), head, tail, at)):
            tasks.append((paths[n - 1], issue, n, f"{issue_slug(issue)}__{i // per_sheet + 1:02d}.jpg"))
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        return list(pool.map(lambda task: describe(*task), tasks))
