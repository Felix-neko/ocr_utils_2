"""Поиск разрывов букв после zones5. Просматривайте и основные листы, и резерв из резерв.csv."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import astuple, dataclass, replace
from functools import partial
import multiprocessing as mp
from pathlib import Path
import sys

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chopped_glyphs.common import LIVE
from chopped_glyphs.find import Box

from ink_glare import bleed
from ink_glare.bleed_guard import TABLE
from ink_glare.color_ink import METHODS
from ink_glare.detect import Array, ink_depth, without_library_marks
from ink_glare.residual_context import Context, inspect, primary
from ink_glare.residual_features import Region, both_regions, measure, split_regions
from ink_glare.residual_letters import Evidence, adjust, eligible, inspect_word
from ink_glare.residual_page import fold_line, read_protected
from ocr_utils_2._review import init_worker
from ocr_utils_2.spread_marks import pages_to_process

LEVELS = ("clean", "low", "medium", "high")
# Порог чувствительного отбора. Решение проверяется на вырезке.
REVIEW = 0.65
# Минимальный максимум C на повреждённых страницах настройки. Резерв не меняет класс E.
RESERVE_C = 0.235
LIMIT = 10
EXTRA_LETTERS = 3


@dataclass(frozen=True)
class Ranked:
    """Слово и оценки трёх методов."""

    region: Region
    c: float
    d: float
    score: float
    details: Evidence | None = None


@dataclass(frozen=True)
class Page:
    """Итог по странице, score — мера для сортировки, не вероятность."""

    path: str
    side: str
    level: str
    confidence: str
    score: float
    worst: float
    suspects: int
    sheet: str


@dataclass(frozen=True)
class ContextPage(Page):
    """Приоритет просмотра отдельно от исходного класса и балла."""

    checks: list[Context]
    main: list[bool]
    reserve: str


def rank(items: list[Region], size: float) -> list[Ranked]:
    """Ранжировать по силе разрывов с поправкой на длину слова и бледность до правки."""
    result = []
    for item in items:
        _, _, w, h = item.box
        h = item.height or h
        length = max(w / size, 2) ** 0.54
        # Вариант C использует только признаки старого поиска подозрительных слов.
        c = (item.fragments + 2 * item.pale) if item.changed else 0
        d = (0.4 * item.facing + 0.12 * item.ends) / length
        # Разреженные пятна полутоновых рисунков и заливки часто дают десятки «обрывков».
        text = 1.0 if 0.115 <= item.density <= 0.55 and 0.74 <= h / size <= 2.45 else 0.25
        evidence = min(1, item.faint * 5)
        if not item.changed:
            evidence *= 0.45
        score = text * evidence * (d + 0.4 * min(item.crumbs, 12) / length)
        result.append(Ranked(item, c, d, score))
    return sorted(result, key=lambda r: -r.score)


def refine(
    ranked: list[Ranked], depth: Array, size: float, *, multi: bool = True, letters: bool = True
) -> list[Ranked]:
    """Проверить пороги и буквы у каждого слова, в том числе у пропущенных первым поиском."""
    result = []
    for item in ranked:
        details = inspect_word(depth, item.region, size)
        score = adjust(item.score, item.region, details, multi=multi, letters=letters)
        result.append(replace(item, score=score, details=details))
    return sorted(result, key=lambda r: -r.score)


def classify(ranked: list[Ranked], size: float) -> tuple[str, str, float, int]:
    """Учитывать максимум, повторяемость и соседство подозрительных слов."""
    best = ranked[0].score if ranked else 0.0
    count = sum(item.score >= REVIEW for item in ranked)
    strong = [r for r in ranked if r.score >= 1.15]
    near = 0
    if strong:
        x, y, w, _ = strong[0].region.box
        near = sum(
            abs(ry - y) <= 10 * size and abs(rx + rw / 2 - x - w / 2) <= 18 * size
            for rx, ry, rw, _ in (r.region.box for r in strong)
        )
    total = best + 0.12 * sum(item.score for item in ranked[1:5]) + 0.07 * min(near, 5)
    level = 0
    if best >= REVIEW:
        level = 1
    if best >= 1.15 or total >= 1.4:
        level = 2
    if best >= 1.95 or len(strong) >= 5 or near >= 3:
        level = 3
    # Это согласие признаков, а не оценка доли верных ответов.
    confidence = "uncertain"
    if strong and any(r.c >= 0.35 and r.d >= 0.6 for r in strong):
        confidence = "supported"
    return LEVELS[level], confidence, round(total, 4), count


def crop(image: Array, region: Region, context: int) -> Array:
    """Вырезать слово с контекстом, в том числе у края кадра."""
    x, y, w, h = region.box
    return image[max(0, y - 9) : y + h + 9, max(0, x - context) : x + w + context]


def contact(before: Array, after: Array, ranked: list[Ranked], numbers: list[int] | None = None) -> Array:
    """Исходник, после zones5, крупно после zones5. Номер строки совпадает с рангом в CSV."""
    board = np.full((45 + len(ranked) * 126, 1590, 3), 244, np.uint8)
    for col, name in enumerate(("Source + context", "zones5 + context", "zones5 detail")):
        cv2.putText(board, name, (60 + 510 * col, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (65, 52, 29), 2, cv2.LINE_AA)
    for i, r in enumerate(ranked):
        y = 45 + i * 126
        number = i + 1 if numbers is None else numbers[i]
        cv2.putText(board, str(number), (6, y + 66), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (45, 45, 45), 2, cv2.LINE_AA)
        for col, (image, margin) in enumerate(((before, 95), (after, 95), (after, 6))):
            target = r.region
            if col == 2 and r.details and r.details.focus and r.details.letters22:
                target = replace(target, box=r.details.focus)
                margin = 30
            patch = crop(image, target, margin)
            h, w = patch.shape[:2]
            scale = min(500 / w, 120 / h, 2.5 if col == 2 else 1.25)
            interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
            patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=interp)
            h, w = patch.shape[:2]
            left, top = 46 + col * 510 + (500 - w) // 2, y + (120 - h) // 2
            board[top : top + h, left : left + w] = patch
    return board


@dataclass(frozen=True)
class Selection:
    """Разделить порядок оценки, строки листа и хвост таблицы."""

    scored: list[Ranked]
    prefix: list[Ranked]
    added: list[Ranked]

    @property
    def rows(self) -> list[Ranked]:
        """После видимых строк сохранить прочих кандидатов без повторов."""
        visible = self.prefix + self.added
        if not self.added:
            return visible + [r for r in self.scored[LIMIT:] if r.score >= REVIEW]
        boxes = {tuple(r.region.box) for r in visible}
        return visible + [r for r in self.scored if r.score >= REVIEW and tuple(r.region.box) not in boxes]


def covering_word(visible: list[Ranked], focus: Box) -> int | None:
    """Найти уже показанное слово по центру подозрительной буквы."""
    x, y, w, h = focus
    for i, word in enumerate(visible):
        left, top, width, height = word.region.box
        if left <= x + w / 2 < left + width and top <= y + h / 2 < top + height:
            return i
    return None


def select(ranked: list[Ranked], letters: list[Ranked] | None = None, limit: int = EXTRA_LETTERS) -> Selection:
    """Сохранить прежние вырезки и дополнить их устойчивыми разрывами в других словах."""
    if limit < 1:
        raise ValueError("Нужен положительный лимит букв")
    primary = bool(ranked and ranked[0].score >= REVIEW)
    prefix = ranked[:LIMIT] if primary else []
    if not primary and ranked:
        candidate = max(ranked, key=lambda item: item.c)
        if candidate.c >= RESERVE_C:
            prefix = ranked[:LIMIT]
            if candidate not in prefix:
                prefix[-1] = candidate
    if not letters:
        return Selection(ranked, prefix, [])
    added = []
    promoted = {}
    for item in letters:
        d = item.details
        if not (d and d.letters22 and d.focus and eligible(item.region) and item.score >= REVIEW):
            continue
        covered = covering_word(prefix + added, d.focus)
        if covered is not None:
            # Уже видимое слово резерва разрешает показать лист в основном списке без повторной строки.
            if not primary and covered < len(prefix) and covered not in promoted:
                promoted[covered] = replace(prefix[covered], score=item.score)
            continue
        if len(added) < limit:
            added.append(item)
    if not added and not promoted:
        return Selection(ranked, prefix, [])
    for index, promoted_item in promoted.items():
        prefix[index] = promoted_item
    by_box = {tuple(item.region.box): item for item in ranked}
    for item in [*promoted.values(), *added]:
        key = tuple(item.region.box)
        old = by_box.get(key)
        if old is not None and old.score > item.score:
            item = replace(item, score=old.score)
        by_box[key] = item
    scored = sorted(by_box.values(), key=lambda item: -item.score)
    return Selection(scored, prefix, [by_box[tuple(item.region.box)] for item in added])


def assessment(ranked: list[Ranked], size: float, chosen: Selection) -> tuple[str, str, float, int]:
    """Дополнение листа не может снизить прежнюю оценку страницы."""
    level, confidence, total, count = classify(chosen.scored, size)
    if chosen.scored is not ranked:
        # При смене самого сильного слова меняется центр подсчёта соседей.
        old_level, old_confidence, old_total, _ = classify(ranked, size)
        level = max(level, old_level, key=LEVELS.index)
        total = max(total, old_total)
        if old_confidence == "supported":
            confidence = old_confidence
    return level, confidence, total, count


def describe(
    out: Path,
    key: str,
    path: Path,
    side: str,
    before: Array,
    after: Array,
    ranked: list[Ranked],
    size: float,
    *,
    selection: Selection | None = None,
    context_line: Array | None = None,
) -> tuple[Page, list[Ranked]]:
    """Сформировать отчёт по одной стороне, записать вырезки только для отобранных страниц."""
    chosen = selection or select(ranked)
    level, confidence, total, count = assessment(ranked, size, chosen)
    shown = chosen.prefix + chosen.added

    def save(folder: str, numbers: list[int]) -> str:
        if not numbers:
            return ""
        sheet = f"{folder}/{key}_{side}.png"
        target = out / sheet
        target.parent.mkdir(exist_ok=True)
        if not cv2.imwrite(str(target), contact(before, after, [shown[k - 1] for k in numbers], numbers)):
            raise OSError(f"Ошибка записи листа {target}")
        return sheet

    worst = round(chosen.scored[0].score, 4) if chosen.scored else 0.0
    if context_line is not None:
        checks = [inspect(after, size, item.region.box, context_line) for item in shown]
        main = primary(checks, [item.score >= REVIEW for item in shown])
        sheet = save("контактные_листы", [k for k, flag in enumerate(main, 1) if flag])
        reserve = save("резерв", [k for k, flag in enumerate(main, 1) if not flag])
        page = ContextPage(str(path), side, level, confidence, total, worst, count, sheet, checks, main, reserve)
        return page, chosen.rows
    sheet = save("контактные_листы" if count else "резерв", list(range(1, len(shown) + 1)))
    return Page(str(path), side, level, confidence, total, worst, count, sheet), chosen.rows


def process(
    job: tuple[int, Path, Path],
    *,
    v2: bool = False,
    hybrid: bool | None = None,
    extra_letters: int = EXTRA_LETTERS,
    context: bool = False,
    color_ink: str | None = None,
    bleed_rows: list[bleed.Row] | None = None,
    raster_table: Path | None = None,
) -> list[tuple[Page, list[Ranked]]]:
    """Выполнять zones5 один раз на разворот, до разделения сторон."""
    if hybrid is None:
        hybrid = not v2
    number, path, out = job
    sides = pages_to_process(path)
    if not sides:
        return []
    before, after, _, guard = read_protected(path, color_ink=color_ink, raster_table=raster_table)
    line = fold_line(before) if sides != ["whole"] else np.zeros(2)
    before, after = without_library_marks(path, guard.hide(before), guard.hide(after))
    if hybrid:
        size, plain, tilted, depth = both_regions(before, after)
        regions = split_regions(plain, line, sides)
        alternatives = split_regions(tilted, line, sides)
    else:
        regions, size = measure(before, after, line, sides, tilted=v2)
        depth = ink_depth(after)[0] if v2 else None
    result = []
    for side in sides:
        if guard.mask is not None:
            regions[side] = [r for r in regions[side] if not guard.intersects(r.box)]
            if hybrid:
                alternatives[side] = [r for r in alternatives[side] if not guard.intersects(r.box)]
        if bleed_rows is not None:
            # Дубль бывает и в словах без разрывов. Оцениваем рамки до ограничения длины листа.
            boxes = [r.box for r in regions[side]]
            if hybrid:
                boxes.extend(r.box for r in alternatives[side])
            bleed_rows.extend(bleed.report(out, f"{number:06d}", path, side, before, after, boxes, color_ink))
        ranked = rank(regions[side], size)
        selection = None
        if hybrid:
            letters = refine(rank(alternatives[side], size), depth, size)
            selection = select(ranked, letters, extra_letters)
        elif depth is not None:
            ranked = refine(ranked, depth, size)
        result.append(
            describe(
                out,
                f"{number:06d}",
                path,
                side,
                before,
                after,
                ranked,
                size,
                selection=selection,
                context_line=line if context else None,
            )
        )
    return result


def _job(
    job: tuple[int, Path, Path], args: argparse.Namespace
) -> tuple[list[tuple[Page, list[Ranked]]], list[bleed.Row]]:
    checks: list[bleed.Row] = []
    pages = process(
        job,
        v2=args.mode == "v2",
        hybrid=args.mode == "hybrid",
        extra_letters=args.extra_letters,
        context=args.context,
        color_ink=args.color_ink,
        raster_table=args.raster,
        bleed_rows=checks if args.bleed else None,
    )
    return pages, checks


def tables(out: Path, rows: list[tuple[Page, list[Ranked]]], *, hybrid: bool = True) -> None:
    """Страницы по тяжести, вырезки по номеру строки на листе."""
    rows.sort(key=lambda pair: (-LEVELS.index(pair[0].level), -pair[0].score))
    context = any(isinstance(page, ContextPage) for page, _ in rows)
    if context and not all(isinstance(page, ContextPage) for page, _ in rows):
        raise ValueError("Разные режимы проверки соседей")
    with (
        (out / "страницы.csv").open("w", newline="") as pages,
        (out / "области.csv").open("w", newline="") as boxes,
        (out / "резерв.csv").open("w", newline="") as reserve,
    ):
        p, b = csv.writer(pages), csv.writer(boxes)
        extra = csv.writer(reserve)
        extra.writerow(["path", "side", "c_max", "rank", "sheet"])
        p.writerow([*Page.__annotations__, *(["reserve"] if context else [])])
        b.writerow(
            [
                "path",
                "side",
                "rank",
                "x",
                "y",
                "w",
                "h",
                "score",
                "suspect",
                "fragments",
                "pale",
                "changed",
                "ends",
                "facing",
                "crumbs",
                "faint",
                "density",
                "slope",
                "offset",
                "height",
                "crumbs48",
                "crumbs30",
                "crumbs22",
                "letters48",
                "letters30",
                "letters22",
                "focus_x",
                "focus_y",
                "focus_w",
                "focus_h",
                *(["on_sheet", "added"] if hybrid else []),
                *(["line_letters", "crease", "queue", "sheet"] if context else []),
            ]
        )
        for page, shown in rows:
            p.writerow(
                [
                    *(getattr(page, field) for field in Page.__annotations__),
                    *([page.reserve] if isinstance(page, ContextPage) else []),
                ]
            )
            if isinstance(page, ContextPage):
                deferred = [(i, shown[i - 1]) for i, flag in enumerate(page.main, 1) if not flag]
                reserve_sheet = page.reserve
            else:
                deferred = [] if page.suspects else list(enumerate(shown, 1))
                reserve_sheet = page.sheet
            if deferred:
                pos, best = max(deferred, key=lambda pair: pair[1].c)
                extra.writerow([page.path, page.side, round(best.c, 5), pos, reserve_sheet])
            for i, item in enumerate(shown, 1):
                r = item.region
                details = item.details
                measures = astuple(details)[:-1] if details else ("",) * 6
                focus = details.focus if details else None
                context_fields: list[object] = [""] * 4 if context else []
                if isinstance(page, ContextPage) and i <= len(page.main):
                    check = page.checks[i - 1]
                    active = page.main[i - 1]
                    context_fields = [
                        check.letters,
                        check.crease,
                        "main" if active else "reserve",
                        page.sheet if active else page.reserve,
                    ]
                b.writerow(
                    [
                        page.path,
                        page.side,
                        i,
                        *r.box,
                        round(item.score, 5),
                        item.score >= REVIEW,
                        *astuple(r)[1:],
                        *measures,
                        *(focus or ("",) * 4),
                        *([i <= LIMIT or details is not None, details is not None] if hybrid else []),
                        *context_fields,
                    ]
                )


def inputs(sources: list[Path], out: Path) -> list[Path]:
    """Исключить удалённые снимки и повторы путей, проверить каталог вывода."""
    if out.resolve().is_relative_to(LIVE):
        raise ValueError("Нельзя писать на Яндекс.Диск")
    found = set()
    for source in sources:
        if not source.exists():
            raise FileNotFoundError(source)
        base = source if source.is_dir() else source.parent
        if out.resolve().is_relative_to(base.resolve()):
            raise ValueError("Выход должен быть вне исходников")
        for path in source.rglob("*") if source.is_dir() else [source]:
            if path.suffix.lower() not in {".jpg", ".jpeg"} or not path.is_file():
                continue
            if ".removed" not in path.parts and ".removed" not in path.resolve().parts:
                found.add(path.resolve())
    return sorted(found)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Проверить режим поиска и собрать список кадров до создания выходного каталога."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument(
        "--color-ink", nargs="?", const="edges", choices=METHODS, help="Цветная печать CPU, эксперимент"
    )
    parser.add_argument("--raster", type=Path, help="Таблица контуров растра")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--bleed", action="store_true", help="Отдельный отсмотр усиления посторонней печати")
    parser.add_argument(
        "--context", action="store_true", help="Вынести вырезки без соседних букв или возле черты сгиба в резерв"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--hybrid",
        dest="mode",
        action="store_const",
        const="hybrid",
        help="Сохранить первые десять слов и добавить подозрительные буквы (по умолчанию)",
    )
    mode.add_argument(
        "--original", dest="mode", action="store_const", const="original", help="Исходная десятка без добавок"
    )
    mode.add_argument(
        "--v2",
        dest="mode",
        action="store_const",
        const="v2",
        help="При ранжировании учитывать наклон и три порога",
    )
    parser.set_defaults(mode="hybrid")
    parser.add_argument(
        "--extra-letters",
        type=int,
        help=f"Лимит дополнительных вырезок на сторону в гибриде (по умолчанию {EXTRA_LETTERS})",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers должен быть положительным")
    if args.extra_letters is None:
        args.extra_letters = EXTRA_LETTERS
    elif args.mode != "hybrid":
        parser.error("--extra-letters доступен только в гибридном режиме")
    elif args.extra_letters < 1:
        parser.error("--extra-letters должен быть положительным")
    args.paths = inputs(args.sources, args.out)
    if not args.paths:
        parser.error("Нет кадров")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("Для нового прогона нужен пустой каталог")
    return args


def main() -> None:
    """Отдельный исследовательский режим, исходники только читаются."""
    args = parse_args()
    hybrid = args.mode == "hybrid"
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(i, path, args.out) for i, path in enumerate(args.paths, 1)]
    # Не пересылать полный список путей на каждый кадр при пакетном поиске.
    options = argparse.Namespace(**{key: value for key, value in vars(args).items() if key not in {"paths", "sources"}})
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("forkserver"), initializer=init_worker) as pool:
        rows = []
        checks = []
        for pages, reviewed in pool.map(partial(_job, args=options), jobs):
            rows.extend(pages)
            checks.extend(reviewed)
    tables(args.out, rows, hybrid=hybrid)
    if args.bleed:
        bleed.write_table(args.out / TABLE, checks)


if __name__ == "__main__":
    main()
