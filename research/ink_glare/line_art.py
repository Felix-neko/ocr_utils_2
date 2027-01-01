"""Штриховая графика. Усилить краску и предложить продолжения прямых и дуг в разрывах."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from math import hypot
from pathlib import Path
import sys

import cv2
import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ink_glare import bridges, raster
from ink_glare import contours as contour_repair
from ink_glare.restore_fast import restore_fast
from ink_glare.restore_folder import LIVE

Image = NDArray[np.uint8]
FloatMap = NDArray[np.float32]
Box = tuple[int, int, int, int]
Solid = tuple[int, int, int, int, int]
MARGIN = 48  # Запас на поиск бумаги в окне 23 × 23 и последующее сглаживание.


def _ramp(value: FloatMap, low: float, high: float) -> FloatMap:
    return np.clip((value - low) / (high - low), 0, 1)


def _enhance(source: Image) -> Image:
    # В синем блике краска может быть видна только в одном канале. Замыкание нужно
    # исключительно для оценки фона. Ни пикселя пустого просвета брать из него нельзя.
    fine = cv2.GaussianBlur(source.astype(np.float32), (0, 0), 0.6)
    closed = cv2.morphologyEx(fine, cv2.MORPH_CLOSE, np.ones((23, 23), np.uint8))
    paper = np.maximum(cv2.GaussianBlur(closed, (0, 0), 4), 1)
    contrast = np.max(1 - fine / paper, axis=2)
    raw = np.max(1 - source / paper, axis=2)
    support = cv2.blur(np.clip(contrast - 0.07, 0, 0.3), (3, 3))
    # Отсекаем шум бумаги, слабые ореолы JPEG и тёмные заливки. На уже тёмных
    # штрихах бережём наружный край, иначе тонкие дуги заметно утолщаются.
    gain = _ramp(paper.min(axis=2), 205, 240) * _ramp(support, 0, 0.025) * _ramp(raw, 0.02, 0.055)
    peak = cv2.dilate(contrast, np.ones((5, 5), np.uint8))
    signal = _ramp((contrast - 0.035) / (0.157 + 0.43 * peak), 0, 1)
    depth = 0.91 * (1 - (1 - signal) ** 2) * gain
    target = np.minimum(source, paper * (1 - depth[..., None]))
    faint = (raw < 0.8) & (depth > raw)
    return np.rint(np.where(faint[..., None], target, source)).astype(np.uint8)


def _check_axis(source: Image, solid: Solid) -> None:
    x1, y1, x2, y2, width = solid
    length = hypot(x2 - x1, y2 - y1)
    if not 1 <= width <= 12 or length < 4 * width:
        raise ValueError(f"Нужна толщина от 1 до 12 и длина хотя бы в четыре толщины: {solid}")
    # Подтверждение на исходнике. Предыдущая правка не может стать опорой следующей.
    n = round(length) + 1
    x = np.linspace(x1, x2, n, dtype=np.float32)
    y = np.linspace(y1, y2, n, dtype=np.float32)
    offsets = np.array([-1.5, 0, 1.5], np.float32)[:, None] * width / length
    across_x, across_y = x - offsets * (y2 - y1), y + offsets * (x2 - x1)
    strip = cv2.remap(source, across_x, across_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(np.float32)
    paper = np.maximum(gray[0], gray[2])
    seen = (paper >= 190) & (gray[1] < paper - 14)
    edges = np.diff(np.r_[False, ~seen, False].astype(np.int8))
    gaps = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    anchored = seen[:width].all() and seen[-width:].all()
    sparse = seen.mean() < 0.8 or (gaps > min(16, 3 * width)).any()
    repeated = np.count_nonzero(gaps >= 2) >= 3 or np.count_nonzero(gaps >= max(3, width)) >= 2
    clear_sides = np.mean(np.minimum(gray[0], gray[2]) >= 190) >= 0.6
    if not anchored or sparse or repeated or not clear_sides:
        raise ValueError(f"Нет надёжных опор, длинный разрыв или возможный пунктир: {solid}")


def _repair_axis(result: Image, mask: Image, solid: Solid) -> None:
    x1, y1, x2, y2, width = solid
    dx, dy = x2 - x1, y2 - y1
    # Проходим по длинной стороне отрезка. Даже у диагонали во весь кадр
    # достаточно обработать только узкую полоску, без карты размером в кадр.
    steps = max(abs(dx), abs(dy)) + 1
    x = np.rint(np.linspace(x1, x2, steps)).astype(int)
    y = np.rint(np.linspace(y1, y2, steps)).astype(int)
    weak = cv2.cvtColor(result[y, x][None], cv2.COLOR_BGR2GRAY)[0] > 110
    if not weak.any():
        return
    offset = np.arange(-width, width + 1)[:, None]
    x, y = np.broadcast_arrays(x[weak] + offset * (abs(dx) < abs(dy)), y[weak] + offset * (abs(dx) >= abs(dy)))
    distance = np.abs((x - x1) * dy - (y - y1) * dx) / hypot(dx, dy)
    along = (x - x1) * dx + (y - y1) * dy
    coverage = np.clip((width + 1) / 2 - distance, 0, 1)
    active = (along >= 0) & (along <= dx * dx + dy * dy)
    ceiling = np.rint(255 - 225 * coverage).astype(np.uint8)
    crop = result[y, x]
    changed = active & (crop.max(axis=2) > ceiling)
    result[y[changed], x[changed]] = np.minimum(crop[changed], ceiling[changed, None])
    mask[y[changed], x[changed]] = 255


def repair(
    source: Image,
    boxes: Sequence[Box],
    solids: Sequence[Solid] = (),
    *,
    zones5: bool = False,
    guard: raster.Protection | None = None,
    joins: Sequence[bridges.Join] = (),
    contours: Sequence[Sequence[int]] = (),
) -> tuple[Image, Image]:
    """Вернуть копию BGR и маску правок в пикселях исходного кадра до поворота EXIF.

    Args:
        source: Исходный BGR-кадр uint8.
        boxes: Области (x, y, ширина, высота) с чёрными штрихами на светлой бумаге.
        solids: Явно подтверждённые сплошные отрезки (x1, y1, x2, y2, толщина).
        guard: Защита репродукций в исходных координатах.
        zones5: Применить обычный zones5 за пределами выбранных областей.
        joins: Пары концов из предложений bridges.suggest в координатах кадра.
        contours: Толщина и опорные точки вдоль сплошной кривой (w, x1, y1, x2, y2, ...).

    Returns:
        Маска различает 0 без изменений, 63 zones5, 127 усиление, 191 соединение, 223 контур и 255 прямую.
    """
    h, w = source.shape[:2]
    if not boxes or any(x < 0 or y < 0 or a <= 0 or b <= 0 or x + a > w or y + b > h for x, y, a, b in boxes):
        raise ValueError(f"Нужны непустые области внутри кадра {w} x {h}")
    guard = guard or raster.detect_protection(source)
    if any(guard.intersects(box) for box in boxes):
        raise ValueError(f"Область пересекает {raster.SKIP}")
    for solid in solids:
        x1, y1, x2, y2, width = solid
        if not any(
            x + width <= min(x1, x2)
            and max(x1, x2) < x + a - width
            and y + width <= min(y1, y2)
            and max(y1, y2) < y + b - width
            for x, y, a, b in boxes
        ):
            raise ValueError(f"Отрезок включая поля должен помещаться внутри одной области: {solid}")
        _check_axis(source, solid)
    result = restore_fast(source, guard=guard)[0] if zones5 else source.copy()
    mask = np.zeros((h, w), np.uint8)
    if zones5:
        mask[np.any(source != result, axis=2)] = 63
    for x, y, a, b in boxes:
        x0, y0 = max(0, x - MARGIN), max(0, y - MARGIN)
        patch = source[y0 : y + b + MARGIN, x0 : x + a + MARGIN]
        region = np.s_[y : y + b, x : x + a]
        result[region] = _enhance(patch)[y - y0 : y - y0 + b, x - x0 : x - x0 + a]
        mask[region] = np.where(np.any(source[region] != result[region], axis=2), 127, 0)
    strokes = contour_repair.prepare(result, boxes, contours) if contours else []
    if joins:
        bridges.apply_joins(result, mask, bridges.suggest(result, boxes), joins)
    for solid in solids:
        _repair_axis(result, mask, solid)
    contour_repair.apply(result, mask, strokes)
    guard.preserve(source, result, mask)
    return result, mask


def _write(path: Path, image: Image) -> None:
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(f"Ошибка записи {path}")


def main(argv: Sequence[str] | None = None) -> None:
    """Обработать один кадр и сохранить PNG, маску и пары для приёмки."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--box", type=int, nargs=4, action="append", required=True, metavar=("X", "Y", "W", "H"))
    parser.add_argument(
        "--solid", type=int, nargs=5, action="append", default=[], metavar=("X1", "Y1", "X2", "Y2", "W")
    )
    parser.add_argument("--suggest", action="store_true", help="Предложить продолжения линий без их закраски")
    parser.add_argument(
        "--contour",
        type=int,
        nargs="+",
        action="append",
        default=[],
        metavar="N",
        help="Толщина и опоры сплошной кривой W X1 Y1 X2 Y2 X3 Y3 ... Можно повторять",
    )
    parser.add_argument(
        "--join",
        type=int,
        nargs=4,
        action="append",
        default=[],
        metavar=("X1", "Y1", "X2", "Y2"),
        help="Соединить пару из линии.csv, можно повторять",
    )
    parser.add_argument("--zones5", action="store_true", help="Вне областей применить zones5 на CPU")
    parser.add_argument("--raster", type=Path, help="Таблица контуров растра")
    args = parser.parse_args(argv)
    if args.suggest and (args.solid or args.join or args.contour):
        parser.error("Для --suggest укажите области без --solid, --join и --contour. Правки выполните вторым запуском.")
    path = args.source.resolve()
    folder = args.out.resolve() / path.stem
    if folder.is_relative_to(LIVE) or folder.is_relative_to(path.parent):
        raise ValueError("Выход должен быть вне исходной папки и Яндекс.Диска")
    if folder.exists():
        raise FileExistsError(f"Для нового прогона нужна отдельная папка: {folder}")
    source = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if source is None:
        raise ValueError(f"Ошибка чтения {path}")
    joins = [(x1, y1, x2, y2) for x1, y1, x2, y2 in args.join]
    guard = raster.from_source(source, path, args.raster)
    result, mask = repair(
        source, args.box, args.solid, zones5=args.zones5, guard=guard, joins=joins, contours=args.contour
    )
    folder.mkdir(parents=True, exist_ok=False)
    if args.suggest:
        proposals = bridges.suggest(result, args.box)
        bridges.review(folder, source, result, proposals)
        if proposals:
            print(f"Предложено продолжений {len(proposals)}. Для проверки откройте линии_*.png и линии.csv.")
        else:
            print("Подходящих пар концов нет. Выполнено только усиление краски.")
    _write(folder / "результат.png", result)
    _write(folder / "маска.png", mask)
    for i, (x, y, a, b) in enumerate(args.box, 1):
        region = np.s_[y : y + b, x : x + a]
        gap = np.full((b, 8, 3), 100, np.uint8)
        _write(folder / f"было-стало_{i:02d}.png", np.hstack([source[region], gap, result[region]]))
    print(
        f"{folder} • по следу {np.count_nonzero(mask == 127)} пикселей, "
        f"в соединениях {np.count_nonzero(mask == 191)}, на контурах {np.count_nonzero(mask == 223)}, "
        f"по оси {np.count_nonzero(mask == 255)}"
    )


if __name__ == "__main__":
    main()
