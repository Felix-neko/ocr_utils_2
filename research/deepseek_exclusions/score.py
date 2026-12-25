"""Сводная оценка разметки против эталона поверх ``compare_overlay``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from ocr_utils_2.baseline_exclusions.compare import Agreement, compare_overlay
from ocr_utils_2.baseline_exclusions.model import Region


@dataclass(frozen=True)
class Score:
    """Качество на наборе кадров.

    Attributes:
        frames: Кадров.
        zones: Зон в эталоне.
        recall: Доля зон эталона, накрытых не меньше чем наполовину.
        extra: Доля лишних зон среди поставленных.
        iou: Средний по кадрам IoU; кадры, где зон нет ни там, ни там, не считаются.
        missed: ``кадр: комментарий`` пропущенных зон.
        extras: То же для лишних.
    """

    frames: int
    zones: int
    recall: float
    extra: float
    iou: float
    missed: tuple[str, ...]
    extras: tuple[str, ...]


def frame_name(path: Path) -> str:
    """Имя кадра вместе с выпуском: ``IMG_0350.jpg`` бывает в разных выпусках, одного имени файла мало."""
    issue = "_".join(path.parent.parts[-2:]).replace(" ", "_")
    return f"{issue}__{path.stem}"


def summarize(results: Mapping[str, Agreement]) -> Score:
    """Складывает совпадения кадров в одну оценку."""
    zones = sum(a.first for a in results.values())
    placed = sum(a.second for a in results.values())
    ious = [a.iou for a in results.values() if a.first or a.second]
    return Score(
        frames=len(results),
        zones=zones,
        recall=sum(a.first_found for a in results.values()) / zones if zones else 1.0,
        extra=1 - sum(a.second_found for a in results.values()) / placed if placed else 0.0,
        iou=sum(ious) / len(ious) if ious else 1.0,
        missed=tuple(f"{name}: {c}" for name, a in results.items() for c in a.missed),
        extras=tuple(f"{name}: {c}" for name, a in results.items() for c in a.extra),
    )


def score_frames(
    reference: Mapping[Path, Sequence[Region]],
    candidate: Mapping[Path, Sequence[Region]],
    names: tuple[str, str],
    out: Path,
) -> tuple[Score, dict[str, dict[str, object]]]:
    """Сличает разметки по кадрам эталона и рисует картинку на каждый.

    Args:
        reference: Эталон; его кадры задают набор (у чистых кадров список пуст).
        candidate: Проверяемая разметка; нет кадра — зон нет.
        names: Подписи разметок.
        out: Папка картинок.

    Returns:
        Общая оценка и совпадение каждого кадра.
    """
    results = {
        frame_name(path): compare_overlay(
            path, regions, candidate.get(path, []), names, out / f"{frame_name(path)}.jpg"
        )
        for path, regions in reference.items()
    }
    return summarize(results), {name: asdict(a) for name, a in results.items()}
