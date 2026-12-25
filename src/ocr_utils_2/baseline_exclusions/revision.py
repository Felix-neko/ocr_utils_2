"""Выборочная правка разметки с полной проверкой оверлеев после каждой сборки."""

from collections.abc import Callable, Sequence
from typing import TypedDict

from ocr_utils_2.baseline_exclusions.frames import FrameRecord
from ocr_utils_2.baseline_exclusions.model import (
    NONE_KIND,
    RegionRow,
    RegionsError,
    format_points,
    parse_points,
)
from ocr_utils_2.baseline_exclusions.ring import ring_halves


class ZoneDraft(TypedDict):
    """Зона до преобразования колец в две половины."""

    kind: str
    points: str
    comment: str


class FrameDraft(TypedDict):
    """Полная разметка одного кадра, включая спорные места."""

    n: int
    zones: list[ZoneDraft]
    question: str


class FrameReview(TypedDict):
    """Замечания по оверлею кадра."""

    n: int
    changes: str
    question: str


def _frame_rows(frame: FrameRecord, draft: FrameDraft, decider: str) -> list[RegionRow]:
    zones = draft["zones"]
    if not zones or (len(zones) > 1 and any(z["kind"] == NONE_KIND for z in zones)):
        raise RegionsError("Пустая разметка или лишние зоны при kind=none")

    rows: list[RegionRow] = []
    errors = []
    for number, zone in enumerate(zones, 1):
        try:
            kind = zone["kind"]
            comment = zone["comment"]
            if not comment.strip():
                raise RegionsError("Нужен комментарий")
            points = parse_points(zone["points"])
            if kind == "ring":
                halves = ring_halves(points, (frame.width, frame.height))
                shapes = [("curved_line", half, f"{comment} (часть {i})") for i, half in enumerate(halves, 1)]
            else:
                shapes = [(kind, points, comment)]
            for label, polygon, description in shapes:
                # Проверяем именно ту геометрию, которая попадёт в CSV после округления.
                rows.append(
                    RegionRow.model_validate(
                        dict(
                            path=frame.path,
                            sha256=frame.sha256,
                            kind=label,
                            points=format_points(polygon, digits=3),
                            comment=description,
                            decider=decider,
                        )
                    )
                )
        except ValueError as exc:
            errors.append(f"№ {number} — {str(exc)[:400]}")
    if errors:
        raise RegionsError("\n".join(errors))
    return rows


def revise_group(
    frames: Sequence[FrameRecord],
    decider: str,
    mark: Callable[[int, dict[int, str], list[FrameDraft]], list[FrameDraft]],
    review: Callable[[int, list[RegionRow]], list[FrameReview]],
) -> tuple[dict[int, FrameDraft], dict[int, FrameReview]]:
    """Собирает группу за один проход и максимум два круга правки.

    Args:
        frames: Кадры одного выпуска в порядке показа.
        decider: Автор разметки для столбца decider.
        mark: Получает номер прохода с нуля, номера нужных кадров с замечаниями и только их черновики.
        review: Получает номер прохода и строки всей группы. Проверяет оверлеи всех кадров, включая none.

    Returns:
        Собранные черновики и последняя полная проверка. Остаточные замечания передаются в отчёт.

    Raises:
        RegionsError: Некорректный состав группы, ответ на чужие кадры или неисправленная геометрия.
    """
    records = {frame.n: frame for frame in frames}
    if not frames or len(records) != len(frames) or len({frame.issue for frame in frames}) != 1:
        raise RegionsError("Нужна группа разных кадров одного выпуска")
    pending = dict.fromkeys(records, "")
    drafts: dict[int, FrameDraft] = {}
    for attempt in range(3):
        edits = mark(attempt, pending, [drafts[n] for n in pending if n in drafts])
        if sorted(item["n"] for item in edits) != sorted(pending):
            raise RegionsError(f"Ответ разметчика должен содержать ровно кадры {list(pending)}")
        drafts.update((item["n"], item) for item in edits)

        rows: list[RegionRow] = []
        errors: dict[int, str] = {}
        for n, frame in records.items():
            try:
                rows.extend(_frame_rows(frame, drafts[n], decider))
            except RegionsError as exc:
                errors[n] = "\n".join(filter(None, (pending.get(n), str(exc))))
        if errors:
            if attempt == 2:
                raise RegionsError(f"Ошибки разметки по кадрам {errors}")
            pending = errors
            continue

        # Ранее принятый кадр может получить новое замечание при следующем просмотре.
        verdicts = review(attempt, rows)
        if sorted(item["n"] for item in verdicts) != sorted(records):
            raise RegionsError(f"Проверка должна содержать ровно кадры {list(records)}")
        checks = {item["n"]: item for item in verdicts}
        if attempt == 2 or not any(item["changes"].strip() for item in verdicts):
            return drafts, checks
        pending = {}
        for n, check in checks.items():
            notes = (check["changes"].strip(), check["question"].strip(), drafts[n]["question"].strip())
            if any(notes):
                pending[n] = "\n".join(dict.fromkeys(filter(None, notes)))
    raise AssertionError("Превышено число проходов")
