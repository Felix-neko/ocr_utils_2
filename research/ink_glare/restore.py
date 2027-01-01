"""Варианты восстановления краски в зоне блика.

Модель: блик добавляет свет только на краску, поэтому глубина краски падает в ``k`` раз, а бумага не меняется.
Все варианты только темнят и только внутри зоны блика.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from ink_glare import illustrations, raster
from ink_glare.detect import (
    CELL,
    GLARE_SCORE,
    NORMAL_SCORE,
    TILE,
    find_glare,
    glare_tiles,
    ink_depth,
    picture_labels,
    picture_mask,
    sheet_mask,
    stroke_axis,
)

Array = NDArray[Any]

# Глубина краски чистого штриха этих журналов.
TARGET = 0.95
# Доля бледных осей в окне: ниже первого — не трогаем, выше второго — правим в полную силу.
ZONE = (0.08, 0.2)
# Глубина, с которой след считается краской, а не бумагой или просветом буквы.
TRACE = (0.18, 0.42)


def _darkest(values: Array) -> Array:
    """Наибольшее из трёх каналов; ``max(2)`` в NumPy по короткой оси в разы медленнее."""
    blue, green, red = cv2.split(values)
    return np.asarray(cv2.max(cv2.max(blue, green), red))


def zone_weight(pale: Array, shape: tuple[int, int], spots: Array | None = None) -> Array:
    """Плавный вес 0..1 зоны блика по карте плиток; одиночные плитки отбрасываются. ``spots`` — из ``spot_tiles``."""
    weight = zone_tiles(pale) if spots is None else np.maximum(zone_tiles(pale), spots)
    gy, gx = weight.shape
    big = cv2.resize(weight, (gx * TILE, gy * TILE), interpolation=cv2.INTER_LINEAR)
    return np.asarray(
        cv2.copyMakeBorder(big, 0, shape[0] - gy * TILE, 0, shape[1] - gx * TILE, cv2.BORDER_CONSTANT, value=0)
    )


def spot_tiles(bgr: Array, guard: raster.Protection | None = None) -> Array:
    """Вес зоны по ``find_glare``: узкий блик среди здоровых букв доля светлых середин не замечает."""
    score = np.nan_to_num(find_glare(bgr, guard).score)
    _, labels = cv2.connectedComponents((score >= NORMAL_SCORE).astype(np.uint8), connectivity=8)
    seeds = np.unique(labels[score >= GLARE_SCORE])
    found = np.isin(labels, seeds[seeds > 0]).astype(np.uint8)
    # Плитка входит в зону, если блик задел её хоть одной клеткой.
    cells = cv2.resize(found, None, fx=CELL, fy=CELL, interpolation=cv2.INTER_NEAREST)
    rows, cols = bgr.shape[0] // TILE, bgr.shape[1] // TILE
    tiles = cells[: rows * TILE, : cols * TILE].reshape(rows, TILE, cols, TILE).max((1, 3))
    return np.asarray(cv2.dilate(tiles.astype(np.float32), np.ones((3, 3), np.uint8)))


def zone_tiles(pale: Array) -> Array:
    """Вес зоны по плиткам, до растягивания."""
    value = np.nan_to_num(pale)
    seeds = (value > ZONE[1]).astype(np.uint8)
    wide = (value > ZONE[0]).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(wide, connectivity=8)
    keep = np.zeros(count, bool)
    for k in range(1, count):
        keep[k] = stats[k, cv2.CC_STAT_AREA] >= 4 and bool(seeds[labels == k].any())
    # Внутри пятна вес полный: на здоровой краске правка и так почти ничего не меняет, а половинный вес
    # оставляет худшие штрихи серыми. Спад — одна плитка наружу.
    return np.asarray(cv2.dilate(keep[labels].astype(np.float32), np.ones((3, 3), np.uint8)))


def _step(value: Array, low: float, high: float) -> Array:
    t = np.clip((value - low) / (high - low), 0, 1)
    return np.asarray(t * t * (3 - 2 * t))


def local_gain(depth: Array, axis: Array) -> Array:
    """Во сколько раз ослаблена краска рядом: средняя глубина осей в окне ~3 штрихов."""
    weight = axis.astype(np.float32)
    total = cv2.GaussianBlur(weight, (0, 0), 14)
    mean = cv2.GaussianBlur(depth * weight, (0, 0), 14) / np.maximum(total, 1e-6)
    level = np.where(total > 1e-4, mean, TARGET)
    return np.asarray(np.clip(TARGET / np.maximum(level, 0.25), 1, 3.5), np.float32)


def new_depth(depth: Array, axis: Array, variant: str, strength: Array | None = None) -> Array:
    """Восстановленная глубина краски без учёта зоны; ``strength`` — сила блика 0..1 для ``deep``."""
    gain = np.minimum(depth * local_gain(depth, axis), np.maximum(TARGET, depth))
    gated = depth + (gain - depth) * _step(depth, 0.08, 0.3)
    if variant == "gain":
        return np.asarray(gated)
    # Полость между близкими кромками: замыкание малым кругом; след краски внутри обязателен.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed = cv2.morphologyEx(cv2.GaussianBlur(gated, (0, 0), 0.6), cv2.MORPH_CLOSE, kernel)
    smooth = cv2.GaussianBlur(depth, (0, 0), 0.7)
    if variant == "fill" or strength is None:
        return np.asarray(gated + np.maximum(closed - gated, 0) * _step(smooth, *TRACE))
    # Чем сильнее блик, тем слабее след краски, которому верим; просвет буквы остаётся у уровня бумаги.
    low = TRACE[0] - strength * 0.09
    high = TRACE[1] - strength * 0.2
    filled = gated + np.maximum(closed - gated, 0) * _step(smooth, low, high)
    # Широкий след (штрих целиком серый, кромки тоже ослаблены) дотемняем до нормы по самому следу.
    return np.asarray(np.maximum(filled, TARGET * _step(smooth, low + 0.04, high + 0.12) * strength))


def core_depth(depth: Array, strength: Array) -> Array:
    """Чернит только внутри контура штриха: контур — половина глубины ближайшей кромки, наружу он не растёт."""
    smooth = cv2.GaussianBlur(depth, (0, 0), 0.6)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    rim = cv2.dilate(smooth, disk)
    # Шум бумаги (до 0.05) и бледный просвет оборота краской не считаем.
    solid = ((smooth > 0.55 * rim) & (rim > 0.3 - 0.12 * strength)).astype(np.uint8)
    # Полость: зажата между кромками (замыкание) и сохранила след краски.
    trace = smooth > 0.3 - 0.16 * strength
    hollow = (cv2.morphologyEx(solid, cv2.MORPH_CLOSE, disk) > 0) & trace
    inside = (solid > 0) | hollow
    distance = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 3)
    target = np.maximum(TARGET * np.clip(distance / 2.2, 0, 1), depth)
    return np.asarray(target, np.float32)


# Сетка и окно замера местных уровней, px: окно — 3–4 строки текста.
LEVEL_STEP, LEVEL_WINDOW = 64, 224


def curve_depth(depth: Array, sheet: Array, weight: Array) -> Array:
    """Местная тоновая кривая: чёрное — по бледным серединам штрихов зоны, белое — по бумаге рядом.

    Уровень, к которому тянем чёрное, снимается в окрестности без блика.
    """
    smooth = cv2.GaussianBlur(depth, (0, 0), 0.6)
    # Порог краски ниже обычного: иначе самые засвеченные штрихи не попадут в замер.
    ink = ((smooth > 0.14) & sheet).astype(np.uint8)
    distance = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    axis = (distance >= cv2.dilate(distance, np.ones((3, 3), np.uint8)) - 0.01) & (distance >= 2) & (distance < 6)
    paper = (cv2.dilate(ink, np.ones((5, 5), np.uint8)) == 0) & sheet
    healthy = axis & (weight == 0)
    normal = float(np.percentile(smooth[healthy], 60)) if healthy.sum() > 500 else TARGET
    gy, gx = depth.shape[0] // LEVEL_STEP + 1, depth.shape[1] // LEVEL_STEP + 1
    black, white = np.full((gy, gx), normal, np.float32), np.full((gy, gx), 0.08, np.float32)
    half = LEVEL_WINDOW // 2
    for r in range(gy):
        for c in range(gx):
            cy, cx = min(r * LEVEL_STEP, depth.shape[0] - 1), min(c * LEVEL_STEP, depth.shape[1] - 1)
            if weight[cy, cx] == 0:
                continue
            box = np.s_[max(cy - half, 0) : cy + half, max(cx - half, 0) : cx + half]
            cores, blank = smooth[box][axis[box]], smooth[box][paper[box]]
            if len(cores) > 80:
                black[r, c] = np.clip(np.percentile(cores, 25), 0.25, normal)
            if len(blank) > 500:
                white[r, c] = np.percentile(blank, 97)
    size = (gx * LEVEL_STEP, gy * LEVEL_STEP)
    shift = LEVEL_STEP // 2
    levels = []
    for grid in (black, white):
        big = cv2.resize(cv2.GaussianBlur(grid, (0, 0), 0.8), size, interpolation=cv2.INTER_LINEAR)
        # Узлы сетки стоят в углах клеток, а resize считает их центрами.
        big = big[shift:, shift:]
        big = cv2.copyMakeBorder(big, 0, shift, 0, shift, cv2.BORDER_REPLICATE)
        levels.append(big[: depth.shape[0], : depth.shape[1]])
    high, low = levels
    # Белая точка не ниже трети чёрной: так половинный уровень, то есть край штриха, остаётся на месте.
    low = np.maximum(low, high * 0.33)
    return np.asarray(normal * _step(depth, low * 0.6, high), np.float32)


# Бумага темнее окрестной больше чем на столько — тень у сгиба, там не темним.
FOLD_DIP = 0.08


def fold_shadow(paper: Array) -> Array:
    """Узкая тень у сгиба: уровень бумаги проваливается относительно широкой окрестности."""
    dip = fold_small(cv2.resize(paper, None, fx=1 / 16, fy=1 / 16, interpolation=cv2.INTER_AREA))
    return np.asarray(cv2.resize(dip, (paper.shape[1], paper.shape[0]), interpolation=cv2.INTER_NEAREST)) > 0


def fold_small(small: Array) -> Array:
    """``fold_shadow`` на уровне бумаги, уменьшенном в 16 раз."""
    around = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((1, 41), np.uint8))
    dip = (small < (1 - FOLD_DIP) * around).astype(np.uint8)
    dip = cv2.morphologyEx(dip, cv2.MORPH_OPEN, np.ones((15, 1), np.uint8))
    return np.asarray(cv2.dilate(dip, np.ones((5, 3), np.uint8)))


# Мельче этого пятно без тёмного ядра — «перец»: зерно бумаги, пылинка, просвет оборота.
PEPPER_AREA = 45
PEPPER_CORE = 0.3


def paper_colour(bgr: Array, depth: Array, skip: Array | None = None) -> tuple[Array, Array]:
    """Местный цвет бумаги по каналам и где он известен; ``skip`` — где бумаги нет: пальцы, заливки."""
    paper, total = paper_share(bgr, depth, skip)
    return paper, total > 0.02


def paper_share(bgr: Array, depth: Array, skip: Array | None = None) -> tuple[Array, Array]:
    """Местный цвет бумаги и доля чистой бумаги рядом, по которой он снят."""
    height, width = depth.shape
    step = 4
    small = cv2.resize(bgr, (width // step, height // step), interpolation=cv2.INTER_AREA).astype(np.float32)
    ink = cv2.resize(depth, (width // step, height // step), interpolation=cv2.INTER_AREA)
    blank = (cv2.dilate((ink > 0.06).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0).astype(np.float32)
    if skip is not None:
        blank *= (
            cv2.resize(skip.astype(np.uint8), (width // step, height // step), interpolation=cv2.INTER_NEAREST) == 0
        )
    # Цвет бумаги — средний по чистым местам рядом, отдельно по каналам.
    total = cv2.GaussianBlur(blank, (0, 0), 14)
    colour = cv2.GaussianBlur(small * blank[..., None], (0, 0), 14) / np.maximum(total, 1e-4)[..., None]
    paper = cv2.resize(colour, (width, height), interpolation=cv2.INTER_LINEAR)
    return paper, cv2.resize(total, (width, height), interpolation=cv2.INTER_LINEAR)


def darker_than_paper(bgr: Array, depth: Array) -> tuple[Array, Array]:
    """Насколько пиксель темнее местного цвета бумаги (0..1) и где этот цвет известен."""
    paper, known = paper_colour(bgr, depth)
    # Блик голубит краску, поэтому меряем по каналу, где краска темнее всего относительно бумаги.
    fine = cv2.GaussianBlur(bgr.astype(np.float32), (0, 0), 0.6)
    darker = np.where(known, _darkest(1 - fine / np.maximum(paper, 1)), 0)
    return darker, known


def paper_depth(bgr: Array, depth: Array, weight: Array, keep_edge: bool = False) -> Array:
    """Отстройка от бумаги: темнить всё, что темнее её местного цвета сверх шума, кроме «перца».

    ``keep_edge`` — не темнить размытый край штриха и просвета, чтобы штрих не толстел.
    """
    darker, known = darker_than_paper(bgr, depth)
    quiet = darker[(weight > 0) & (depth < 0.03) & known]
    noise = float(np.percentile(quiet, 97)) if len(quiet) > 1000 else 0.04
    low = max(noise * 1.3, 0.06)
    seen = ((darker > low + 0.05) & (weight > 0)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seen, connectivity=8)
    deepest = np.zeros(count, np.float32)
    np.maximum.at(deepest, labels.ravel(), darker.ravel().astype(np.float32))
    keep = (stats[:, cv2.CC_STAT_AREA] >= PEPPER_AREA) & (deepest >= PEPPER_CORE)
    keep[0] = False
    kept = keep[labels].astype(np.uint8)
    near = cv2.dilate(kept, np.ones((3, 3), np.uint8)) > 0
    dark = TARGET * _step(darker, low, 0.42)
    if keep_edge:
        # Контур следа лежит на 1–1.5 px снаружи половинного уровня: на этой ширине правка сходит на нет.
        dark = dark * np.clip((cv2.distanceTransform(kept, cv2.DIST_L2, 3) - 0.8) / 1.4, 0, 1)
    return np.asarray(np.where(near, dark, 0), np.float32)


# Бледный след считается перемычкой, если уверенная краска не дальше этого, px.
BRIDGE_REACH = 2


def local_paper_depth(
    bgr: Array, depth: Array, weight: Array, guard: bool = False, shade: Array | None = None
) -> Array:
    """Отстройка от бумаги с кривой, своей в каждой точке штриха.

    Чёрная точка — глубина следа в самом этом месте (окно в пару толщин штриха), поэтому бледная перемычка чернеет
    так же, как уцелевшие части буквы. Белая — по местному шуму бумаги.
    ``guard`` — не утолщать наружный край штриха; ``shade`` — фон (``paper_shade``), темнее которого только краска.
    """
    darker, known = darker_than_paper(bgr, depth)
    if shade is not None:
        fine = cv2.GaussianBlur(bgr.astype(np.float32), (0, 0), 0.6)
        darker = np.minimum(darker, _darkest(1 - fine / shade))
    active = weight > 0
    blank = ((cv2.dilate((darker > 0.09).astype(np.uint8), np.ones((7, 7), np.uint8)) == 0) & known).astype(np.float32)
    share = cv2.GaussianBlur(blank, (0, 0), 25)
    noise = np.sqrt(cv2.GaussianBlur(darker**2 * blank, (0, 0), 25) / np.maximum(share, 1e-3))
    low = np.where(share > 0.02, np.clip(3 * noise, 0.035, 0.09), 0.06).astype(np.float32)
    trace = (darker > low + 0.03) & active
    strong = ((darker > PEPPER_CORE) & active).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(strong, connectivity=8)
    solid = stats[:, cv2.CC_STAT_AREA] >= 12
    solid[0] = False
    side = 2 * BRIDGE_REACH + 1
    reach = cv2.dilate(solid[labels].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(trace.astype(np.uint8), connectivity=8)
    touched = np.bincount(labels.ravel(), weights=reach.ravel(), minlength=count) > 0
    keep = touched & (stats[:, cv2.CC_STAT_AREA] >= 6)
    keep[0] = False
    kept = keep[labels].astype(np.float32)
    # Среднее по следу с весом самой глубины: у края тёмного штриха уровень задаёт штрих, а не его размытый край.
    mass = cv2.GaussianBlur(kept * darker, (0, 0), 3)
    level = cv2.GaussianBlur(kept * darker**2, (0, 0), 3) / np.maximum(mass, 1e-4)
    ceiling: Array | float = 0.5
    if guard:
        # Потолок 0.5 нужен полости и перемычке, но сдвигает наружу край тёмного штриха. Полость от края отличает
        # замыкание: оно поднимает только то, что зажато между кромками.
        fine = darker.astype(np.float32)
        closed = cv2.morphologyEx(fine, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        ceiling = 0.9 - 0.4 * _step((closed - fine) / np.maximum(closed, 0.05), 0.08, 0.3)
    high = np.clip(0.9 * level, low + 0.07, ceiling)
    near = cv2.dilate(kept, np.ones((3, 3))) > 0
    return np.asarray(TARGET * _step(darker, low + (high - low) * 0.25, high) * near, np.float32)


# Клетка 1 см при съёмке ~434 dpi; уровни снимаются по клетке и восьми соседним.
ZONE_PX = 171
# Кривая пользователя, снятая с его пары «было — стало»: белое — на 5 % темнее бумаги, чёрное — на 42 %, степень 3.6.
USER_WHITE, USER_BLACK, USER_POWER = 0.05, 0.42, 3.6


def zone_levels(bgr: Array, sheet: Array, weight: Array) -> tuple[Array, Array, Array]:
    """Уровни по клеткам: цвет бумаги, белая точка и глубина бледной краски (обе — доли от бумаги)."""
    height, width = weight.shape
    rows, cols = -(-height // ZONE_PX), -(-width // ZONE_PX)
    paper = np.full((rows, cols, 3), 250, np.float32)
    white = np.full((rows, cols), USER_WHITE, np.float32)
    pale = np.full((rows, cols), TARGET, np.float32)
    fine = cv2.GaussianBlur(bgr, (0, 0), 0.6)
    for r in range(rows):
        for c in range(cols):
            box = np.s_[max(r - 1, 0) * ZONE_PX : (r + 2) * ZONE_PX, max(c - 1, 0) * ZONE_PX : (c + 2) * ZONE_PX]
            inside = sheet[box]
            if not weight[box].any() or inside.sum() < ZONE_PX**2:
                continue
            patch = fine[box]
            for k in range(3):
                values = patch[..., k][inside]
                counts = np.bincount(values, minlength=256).astype(np.float32)
                counts[: int(np.percentile(values, 40))] = 0  # Бумаги всегда больше, чем краски.
                smooth = cv2.GaussianBlur(counts.reshape(1, -1), (0, 0), 2).ravel()
                paper[r, c, k] = float(smooth.argmax())
            darker = _darkest(1 - patch.astype(np.float32) / paper[r, c])
            ink = (darker > 0.12).astype(np.uint8)
            blank = (cv2.dilate(ink, np.ones((9, 9), np.uint8)) == 0) & inside
            if blank.sum() > 2000:
                white[r, c] = np.clip(np.percentile(darker[blank], 98), 0.03, 0.09)
            distance = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
            axis = (distance >= cv2.dilate(distance, np.ones((3, 3), np.uint8)) - 0.01) & (distance >= 2) & inside
            if axis.sum() > 150:
                pale[r, c] = np.percentile(darker[axis], 15)
    return paper, white, pale


def _spread(grid: Array, shape: tuple[int, int]) -> Array:
    """Плавно растягивает значения клеток на кадр: значение клетки стоит в её центре."""
    rows, cols = grid.shape[:2]
    big = cv2.resize(grid, (cols * ZONE_PX, rows * ZONE_PX), interpolation=cv2.INTER_LINEAR)
    return np.asarray(big[: shape[0], : shape[1]])


def zone_curve(bgr: Array, depth: Array, sheet: Array, weight: Array, adaptive: bool, power: float) -> Array:
    """Метод пользователя: в каждой клетке кривая, где бумага белеет, а всё темнее бумаги чернеет.

    ``adaptive`` — чёрная точка по бледной краске клетки; иначе везде кривая пользователя. ``power`` — крутизна.
    """
    shape = weight.shape
    paper, white, pale = zone_levels(bgr, sheet, weight)
    fine = cv2.GaussianBlur(bgr, (0, 0), 0.6).astype(np.float32)
    darker = _darkest(1 - fine / _spread(paper, shape))
    # У сгиба бумага темнеет быстрее, чем меняются клетки: там верим более местному цвету бумаги.
    local, known = darker_than_paper(bgr, depth)
    darker = np.where(known, np.minimum(darker, local), darker)
    if adaptive:
        low = _spread(white, shape)
        high = np.maximum(_spread(np.clip(pale * 1.1, 0.3, 0.75), shape), low + 0.1)
    else:
        low, high = np.float32(USER_WHITE), np.float32(USER_BLACK)
    tone = (1 - np.clip((darker - low) / (high - low), 0, 1)) ** power
    # «Перец»: мелкое пятно без тёмного ядра уходит в бумагу.
    count, labels, stats, _ = cv2.connectedComponentsWithStats((tone < 0.8).astype(np.uint8), connectivity=8)
    darkest = np.zeros(count, np.float32)
    np.maximum.at(darkest, labels.ravel(), darker.ravel().astype(np.float32))
    pepper = (stats[:, cv2.CC_STAT_AREA] < PEPPER_AREA) & (darkest < PEPPER_CORE)
    pepper[0] = False
    tone = np.where(pepper[labels], 1, tone)
    # Отбеливание бумаги сходит на нет плавно, иначе у сгиба видна граница.
    inner = cv2.erode(weight.astype(np.float32), np.ones((61, 61), np.uint8))
    weight = cv2.GaussianBlur(inner, (0, 0), 14)
    share = weight[..., None]
    mixed = bgr * (1 - share) + 255 * tone[..., None] * share
    return np.asarray(np.where(share > 0, np.round(mixed), bgr).clip(0, 255), np.uint8)


# Клетка растёт, пока бумаги в окне не наберётся столько; радиус в клетках, дальше — соседняя страница.
PAPER_SHARE, MAX_RADIUS = 0.3, 4
# Тёмное сплошь шире этого, px (~2.5 мм), — заливка, а не штрих: её кривая не касается.
FILL_WIDTH = 45
# Средняя засветка осей штрихов рядом: ниже первого — работает мягкий paper4, выше второго — кривая в полную силу.
GLARE_RANGE = (0.12, 0.4)
# То же для суда по худшим штрихам: их засветка и средняя засветка окна.
WORST_RANGE, WORST_SHARE = (0.4, 0.65), (0.04, 0.12)


def solid_fill(bgr: Array) -> tuple[Array, float]:
    """Сплошные заливки и яркость бумаги всей страницы (местный уровень внутри заливки обманывает)."""
    size = (bgr.shape[1] // 4, bgr.shape[0] // 4)
    fill, page = solid_small(cv2.resize(bgr, size, interpolation=cv2.INTER_AREA))
    return np.asarray(cv2.resize(fill, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)) > 0, page


def solid_small(small_bgr: Array) -> tuple[Array, float]:
    """``solid_fill`` на кадре вчетверо мельче."""
    small = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
    page = float(np.percentile(small, 80))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (FILL_WIDTH // 4, FILL_WIDTH // 4))
    fill = cv2.morphologyEx((small < 0.72 * page).astype(np.uint8), cv2.MORPH_OPEN, disk)
    # Тёмное между белыми буквами заливки уже порога, но это та же заливка.
    fill |= cv2.morphologyEx(fill, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8)) & (small < 0.72 * page)
    return np.asarray(cv2.dilate(fill, np.ones((3, 3), np.uint8))), page


def glare_strength(depth: Array, sheet: Array, worst: bool = False) -> Array:
    """Насколько засвечена краска вокруг точки, 0..1: средняя засветка середин штрихов в окне ~1 см.

    ``worst`` — судить по худшим штрихам окна: здоровые рамки рядом не должны прятать засвеченную подпись.
    """
    smooth = cv2.GaussianBlur(depth, (0, 0), 0.7)
    ink = ((smooth > 0.14) & sheet).astype(np.uint8)
    distance = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    axis = (distance >= cv2.dilate(distance, np.ones((3, 3), np.uint8)) - 0.01) & (distance >= 2) & (distance < 9)
    faded = np.clip((0.85 - smooth) / 0.45, 0, 1) * axis
    # Окно в пол-сантиметра σ, считаем вчетверо мельче.
    size = (depth.shape[1] // 4, depth.shape[0] // 4)
    top, square, total = (
        cv2.GaussianBlur(cv2.resize(m.astype(np.float32), size, interpolation=cv2.INTER_AREA), (0, 0), ZONE_PX / 12)
        for m in (faded, faded**2, axis)
    )
    mean = np.where(total > 1e-4, top / np.maximum(total, 1e-4), 0).astype(np.float32)
    if worst:
        # Засветка, взвешенная самой засветкой; доля таких штрихов должна быть заметной, иначе это случайные пиксели.
        weighted = np.where(top > 1e-5, square / np.maximum(top, 1e-5), 0)
        mean = (_step(weighted, *WORST_RANGE) * _step(mean, *WORST_SHARE)).astype(np.float32)
    big = cv2.resize(mean, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_LINEAR)
    return big if worst else _step(big, *GLARE_RANGE)


def grown_levels(bgr: Array, sheet: Array, fill: Array, active: Array, page: float) -> tuple[Array, Array, Array]:
    """Уровни по клеткам: бумага, белая точка, бледная краска. Окно растёт до достатка бумаги и обходит заливки.

    Клетка с центром в заливке своих уровней не снимает: она берёт их у ближайшей снятой клетки.
    """
    # Кайма заливки размыта и тоже искажает уровни.
    usable = sheet & (cv2.dilate(fill.astype(np.uint8), np.ones((17, 17), np.uint8)) == 0)
    rows, cols = -(-active.shape[0] // ZONE_PX), -(-active.shape[1] // ZONE_PX)
    paper = np.full((rows, cols, 3), page, np.float32)
    white = np.full((rows, cols), USER_WHITE, np.float32)
    pale = np.full((rows, cols), TARGET, np.float32)
    radius = np.zeros((rows, cols), np.uint8)
    fine = cv2.GaussianBlur(bgr, (0, 0), 0.6)
    light = (_darkest(255 - fine) < 255 - 0.72 * page) & usable
    summed = cv2.integral(light.astype(np.uint8))
    for r in range(rows):
        for c in range(cols):
            near = np.s_[max(r - 1, 0) * ZONE_PX : (r + 2) * ZONE_PX, max(c - 1, 0) * ZONE_PX : (c + 2) * ZONE_PX]
            middle = (
                min(r * ZONE_PX + ZONE_PX // 2, fill.shape[0] - 1),
                min(c * ZONE_PX + ZONE_PX // 2, fill.shape[1] - 1),
            )
            if not active[near].any() or fill[middle]:
                continue
            for size in range(1, MAX_RADIUS + 1):
                y0, x0 = max(r - size, 0) * ZONE_PX, max(c - size, 0) * ZONE_PX
                y1 = min((r + size + 1) * ZONE_PX, light.shape[0])
                x1 = min((c + size + 1) * ZONE_PX, light.shape[1])
                box = np.s_[y0:y1, x0:x1]
                lit_count = summed[y1, x1] - summed[y0, x1] - summed[y1, x0] + summed[y0, x0]
                # Достаток бумаги — в пикселях обычного окна 3 × 3, а не в долях растущего.
                if lit_count >= PAPER_SHARE * (3 * ZONE_PX) ** 2:
                    radius[r, c] = size
                    break
            if radius[r, c] == 0:
                continue
            patch, lit = fine[box], light[box]
            for k in range(3):
                counts = np.bincount(patch[..., k][lit], minlength=256).astype(np.float32)
                paper[r, c, k] = float(cv2.GaussianBlur(counts.reshape(1, -1), (0, 0), 2).argmax())
            darker = _darkest(1 - patch.astype(np.float32) / paper[r, c])
            ink = ((darker > 0.12) & usable[box]).astype(np.uint8)
            blank = (cv2.dilate(ink, np.ones((9, 9), np.uint8)) == 0) & usable[box]
            if blank.sum() > 2000:
                white[r, c] = np.clip(np.percentile(darker[blank], 98), 0.03, 0.09)
            distance = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
            axis = (distance >= cv2.dilate(distance, np.ones((3, 3), np.uint8)) - 0.01) & (distance >= 2)
            if axis.sum() > 150:
                pale[r, c] = np.percentile(darker[axis], 15)
    if radius.any():
        empty = (radius == 0).astype(np.uint8)
        _, nearest = cv2.distanceTransformWithLabels(empty, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        order = np.zeros(int(nearest.max()) + 1, np.int64)
        order[nearest[radius > 0]] = np.flatnonzero(radius > 0)
        source = order[nearest]
        paper, white, pale = paper.reshape(-1, 3)[source], white.ravel()[source], pale.ravel()[source]
    return paper, white, pale


# Кожа: красный выше и зелёного, и синего на столько; пятно не меньше ~5 мм, вокруг — тень пальца.
SKIN_RED, SKIN_WIDTH, SKIN_MARGIN = 14, 88, 60


def finger_mask(bgr: Array) -> Array:
    """Пальцы на листе с полоской тени вокруг: тень кривая приняла бы за бледную краску."""
    size = (bgr.shape[1] // 8, bgr.shape[0] // 8)
    core = finger_small(cv2.resize(bgr, size, interpolation=cv2.INTER_AREA))
    return np.asarray(cv2.resize(core, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)) > 0


def finger_small(small_bgr: Array) -> Array:
    """``finger_mask`` на кадре ввосьмеро мельче."""
    blue, green, red = cv2.split(small_bgr.astype(np.int16))
    skin = ((red - cv2.max(blue, green) > SKIN_RED) & (red > 90)).astype(np.uint8)
    core = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    side = SKIN_WIDTH // 8
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side)))
    side = 2 * (SKIN_MARGIN // 8) + 1
    return np.asarray(cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))))


def text_sheet(bgr: Array, depth: Array, paper: Array) -> Array:
    """Лист, где можно искать блик на тексте: без фото и самих заливок, но с текстом вплотную к ровной заливке."""
    size = (depth.shape[1] // 4, depth.shape[0] // 4)
    small, ink = (cv2.resize(m, size, interpolation=cv2.INTER_AREA) for m in (bgr, depth))
    fill, page = solid_small(small)
    kept = text_pictures(small, fill, picture_labels(small, ink), page, depth.shape)
    wide = (depth.shape[1], depth.shape[0])
    kept, fill = (cv2.resize(m, wide, interpolation=cv2.INTER_NEAREST) for m in (kept, fill))
    return np.asarray(sheet_mask(bgr, paper) & (kept == 0) & (fill == 0))


def _nearest(small: Array, shape: tuple[int, ...]) -> Array:
    """Маска после растягивания до кадра и обратно: при размере, не кратном четырём, узлы сдвигаются на один."""
    rows, cols = (
        np.floor(np.floor(np.arange(count) * (full / count)) * (count / full)).astype(np.intp)
        for full, count in zip(shape, small.shape, strict=True)
    )
    return np.asarray(small[rows][:, cols])


def text_pictures(small_bgr: Array, fill: Array, pictures: Array, page: float, shape: tuple[int, ...]) -> Array:
    """Какие из пятен ``pictures`` — действительно фото, а не заливка с текстом рядом; карты вчетверо мельче кадра."""
    grey = cv2.GaussianBlur(cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY), (0, 0), 2)
    inner = cv2.erode(_nearest(fill, shape), np.ones((7, 7), np.uint8))
    outer = cv2.dilate(inner, np.ones((15, 15), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(_nearest(pictures, shape))
    for k in range(1, count):
        part = labels == k
        solid = part & (inner > 0)
        # У фото рядом с тёмным всегда много средних тонов, а само тёмное неровное.
        middle = part & (outer == 0) & (grey > 0.4 * page) & (grey < 0.8 * page)
        area = stats[k, cv2.CC_STAT_AREA]
        flat = solid.sum() > 0.25 * area and float(grey[solid].std()) < 12
        if flat and middle.sum() < 0.2 * area:
            labels[part] = 0
    return np.asarray((labels > 0).astype(np.uint8))


# Сращивание, px: наибольший разрыв, наименьшая прямая часть штриха по обе стороны и толщина мостика.
BRIDGE_GAP, BRIDGE_RUN, BRIDGE_WIDTH = 7, 15, 3


def _line(length: int, angle: float) -> Array:
    """Отрезок заданной длины как структурный элемент."""
    side = length | 1
    middle = side // 2
    dx, dy = np.cos(angle) * middle, np.sin(angle) * middle
    kernel = np.zeros((side, side), np.uint8)
    start, end = (round(middle - dx), round(middle - dy)), (round(middle + dx), round(middle + dy))
    cv2.line(kernel, start, end, 1)
    return kernel


def stroke_bridges(tone: Array, darker: Array, low: Array) -> Array:
    """Короткие разрывы вдоль штриха: по обе стороны штрих идёт в том же направлении, а в разрыве есть след краски.

    Просвет буквы так не закрыть: его стенки тоньше ``BRIDGE_RUN`` поперёк. Пунктир бережёт длина разрыва и след: он
    должен быть темнее ``low`` — шума бумаги в этом месте.
    """
    ink = (tone < 0.5).astype(np.uint8)
    found = np.zeros(ink.shape, np.uint8)
    for k in range(12):
        angle = np.pi * k / 12
        runs = cv2.morphologyEx(ink, cv2.MORPH_OPEN, _line(BRIDGE_RUN, angle))
        found |= cv2.morphologyEx(runs, cv2.MORPH_CLOSE, _line(BRIDGE_GAP + 1, angle))
    gap = cv2.morphologyEx(found & (1 - ink), cv2.MORPH_OPEN, np.ones((BRIDGE_WIDTH, BRIDGE_WIDTH), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(gap, connectivity=8)
    trace = np.bincount(labels.ravel(), weights=darker.ravel(), minlength=count) / np.maximum(
        stats[:, cv2.CC_STAT_AREA], 1
    )
    keep = (stats[:, cv2.CC_STAT_AREA] >= 4) & (trace > 0)
    keep[0] = False
    return np.asarray(keep[labels])


# Расхождение местного уровня бумаги с уровнем клетки: до первого числа верим местному, после второго — клетке.
# Жёсткий порог посередине бросал точку между двумя уровнями от погрешности округления.
PAPER_DOUBT = (0.15, 0.25)
# Доля чистой бумаги рядом, с которой её цвету верим: средний взвешен, поэтому хватает и малой.
PAPER_ANY = 0.0005
# То же для цвета рабочей части листа: ниже первого числа берём любую бумагу рядом, выше второго — только её.
PAPER_SHEET = (0.005, 0.05)


# Всё уже этого, px вчетверо мельче кадра, — краска; шире — тень, край листа, палец.
SHADE_SIDE = 11
# Серая полоса вдоль листа (край страницы, стопка): шире буквенного штриха и выше любой буквы, те же px.
STRIP_WIDTH, STRIP_HEIGHT, STRIP_DEPTH = 3, 75, 0.1


def shade_small(small_bgr: Array) -> Array:
    """Фон без штрихов на карте вчетверо мельче кадра: плавная тень и широкие серые полосы в нём остаются."""
    side = np.ones((SHADE_SIDE, SHADE_SIDE), np.uint8)
    small = small_bgr.astype(np.float32)
    shade = np.asarray(cv2.morphologyEx(small, cv2.MORPH_CLOSE, side))
    dark = (_darkest(1 - small / np.maximum(shade, 1)) > STRIP_DEPTH).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((STRIP_WIDTH, STRIP_WIDTH), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    height = stats[:, cv2.CC_STAT_HEIGHT]
    # Средняя ширина, а не рамка: полоса у края часто сходится углом с нижним краем листа.
    strip = (height > STRIP_HEIGHT) & (height > 3 * stats[:, cv2.CC_STAT_AREA] / height)
    strip[0] = False
    near = cv2.dilate(strip[labels].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return np.where(near[..., None], small, shade).astype(np.float32)


# Фото: фон рваный, а под текстом и в тени он плавный. Перепад, его густота и окно, px вчетверо мельче кадра.
PHOTO_JUMP, PHOTO_DENSITY, PHOTO_SIDE = 0.04, 0.2, 41
PHOTO_WIDTH, PHOTO_INSET = 51, 13
# Крышка подшивки и форзац: фон цветной, а бумага — нет; темнее второго порога — чёрная подложка.
COVER_TINT, COVER_DARK = 0.25, 0.35


def foreign_small(shade: Array) -> Array:
    """Где править нельзя: фото и цветная крышка вокруг листа. ``shade`` — из ``shade_small``."""
    light = shade.max(2)
    page = float(np.percentile(light, 80))
    dark = (light < COVER_DARK * page).astype(np.uint8)
    tinted = (light - shade.min(2) > COVER_TINT * np.maximum(light, 1)).astype(np.uint8)
    _, labels = cv2.connectedComponents(dark | tinted)
    rim = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    around = np.isin(labels, rim[rim > 0])
    three = np.ones((3, 3), np.uint8)
    jump = (cv2.dilate(light, three) - cv2.erode(light, three) > PHOTO_JUMP * page) & (
        cv2.dilate(around.astype(np.uint8), np.ones((13, 13), np.uint8)) == 0
    )
    dense = (cv2.blur(jump.astype(np.float32), (PHOTO_SIDE, PHOTO_SIDE)) > PHOTO_DENSITY).astype(np.uint8)
    dense = cv2.morphologyEx(dense, cv2.MORPH_CLOSE, np.ones((PHOTO_SIDE, PHOTO_SIDE), np.uint8))
    # Край листа и сгиб — тоже перепады, но узкой полосой.
    dense = cv2.morphologyEx(dense, cv2.MORPH_OPEN, np.ones((PHOTO_WIDTH, PHOTO_WIDTH), np.uint8))
    photo = np.zeros_like(dense)
    outlines, _ = cv2.findContours(dense, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(photo, outlines, -1, 1, cv2.FILLED)
    # Окно густоты выходит за край фото: отступаем, чтобы не задеть соседнюю строку.
    photo = cv2.erode(photo, np.ones((PHOTO_INSET, PHOTO_INSET), np.uint8))
    cover = cv2.dilate((around & (tinted > 0)).astype(np.uint8), three)
    return np.asarray(photo | cover)


def paper_shade(bgr: Array) -> tuple[Array, Array]:
    """``shade_small`` и ``foreign_small`` в размере кадра."""
    height, width = bgr.shape[:2]
    shade = shade_small(cv2.resize(bgr, (width // 4, height // 4), interpolation=cv2.INTER_AREA))
    foreign = cv2.resize(foreign_small(shade), (width, height), interpolation=cv2.INTER_NEAREST) > 0
    return np.maximum(cv2.resize(shade, (width, height), interpolation=cv2.INTER_LINEAR), 1), foreign


def zones_by_glare(
    bgr: Array,
    depth: Array,
    sheet: Array,
    weight: Array,
    gentle: Array,
    strength: Array | None = None,
    bridge: bool = False,
    whiten: bool = True,
) -> Array:
    """Кривая по клеткам там, где краска сильно засвечена; при слабом блике — ``gentle``, вне блика — исходник.

    ``strength`` — сила блика 0..1, если посчитана иначе; ``bridge`` — сращивать короткие разрывы вдоль штриха;
    ``whiten`` — отбеливать бумагу до 255, иначе она остаётся цвета бумаги рядом, и граница зоны не видна.
    """
    fill, page = solid_fill(bgr)
    usable = sheet & ~fill
    power = weight * (glare_strength(depth, usable) if strength is None else strength)
    paper, white, pale = grown_levels(bgr, sheet, fill, power > 0, page)
    shape = weight.shape
    level = _spread(paper, shape)
    fine = cv2.GaussianBlur(bgr, (0, 0), 0.6).astype(np.float32)
    darker = _darkest(1 - fine / level)
    # Местному цвету бумаги верим, только если он похож на бумагу клетки: внутри заливки «бумага» — сама краска.
    ground: Array | float = 255
    if whiten:
        local, known = darker_than_paper(bgr, depth)
        darker = np.where(known & (darker - local < 0.2), np.minimum(darker, local), darker)
    else:
        # Похожесть — по самому светлому каналу: кремовая бумага рядом с голубой от блика темнее только в синем.
        close, some = paper_share(bgr, depth, skip=finger_mask(bgr))
        close, known = np.maximum(close, 1), some > PAPER_ANY
        nearest = np.minimum(darker, _darkest(1 - fine / close))
        doubt = np.where(known, _step(1 - (close / level).max(2), *PAPER_DOUBT), 1)
        darker = (nearest + (darker - nearest) * doubt).astype(np.float32)
        # Темнее клетки, но не темнее фона вокруг — это тень или край листа, а не краска.
        shade, _ = paper_shade(bgr)
        darker = np.minimum(darker, _darkest(1 - fine / shade)).astype(np.float32)
        # Лист вне рабочей области — это пальцы, их тень, край страницы и фото.
        ground, plain = paper_share(bgr, depth, skip=~sheet | fill)
        part = np.clip((plain - PAPER_SHEET[0]) / (PAPER_SHEET[1] - PAPER_SHEET[0]), 0, 1)
        ground = close + (ground - close) * part[..., None]
        doubt = np.where(known | (part >= 1), _step(1 - (ground / level).max(2), *PAPER_DOUBT), 1)
        ground = np.minimum(ground + (level - ground) * doubt[..., None], shade)
    low = _spread(white, shape)
    high = np.maximum(_spread(np.clip(pale * 1.1, 0.3, 0.75), shape), low + 0.1)
    tone = (1 - np.clip((darker - low) / (high - low), 0, 1)) ** USER_POWER
    # В zones5 «перец» остаётся: под него попадают бледные обрывки штрихов, а они нужны для дорисовки букв.
    if whiten:
        count, labels, stats, _ = cv2.connectedComponentsWithStats((tone < 0.8).astype(np.uint8), connectivity=8)
        darkest = np.zeros(count, np.float32)
        np.maximum.at(darkest, labels.ravel(), darker.ravel().astype(np.float32))
        pepper = (stats[:, cv2.CC_STAT_AREA] < PEPPER_AREA) & (darkest < PEPPER_CORE)
        pepper[0] = False
        tone = np.where(pepper[labels], 1, tone)
    tone = tone.astype(np.float32)
    if bridge:
        patch = cv2.GaussianBlur(stroke_bridges(tone, darker, low).astype(np.float32), (0, 0), 0.6)
        tone = np.minimum(tone, 1 - np.clip(patch * 1.3, 0, 1))
    # Отбеливание сходит на нет к краю зоны плавно; у заливки — резко, рядом с ней тоже бывает текст.
    inner = cv2.erode((weight > 0).astype(np.uint8), np.ones((31, 31), np.uint8)).astype(np.float32)
    share = (cv2.GaussianBlur(inner, (0, 0), 10) * power * ~fill)[..., None]
    base = np.where(fill[..., None], bgr, gentle)
    mixed = base * (1 - share) + ground * tone[..., None] * share
    return np.asarray(np.where(share > 0, np.round(mixed), base).clip(0, 255), np.uint8)


def _apply(bgr: Array, depth: Array, weight: Array, restored: Array) -> Array:
    """Темнит кадр до восстановленной глубины краски, только внутри зоны."""
    delta = np.maximum(restored - depth, 0) * weight
    # Общий множитель каналов сохранил бы голубизну блика, поэтому заодно уводим цвет краски к серому.
    ratio = (1 - depth - delta) / np.maximum(1 - depth, 1e-3)
    out = bgr.astype(np.float32) * np.clip(ratio, 0, 1)[..., None]
    grey = out.mean(2, keepdims=True)
    out += (grey - out) * np.clip(delta * 1.5, 0, 1)[..., None]
    result = np.where((delta > 0.004)[..., None], np.round(out), bgr)
    return np.asarray(np.clip(result, 0, 255), np.uint8)


def restore(bgr: Array, variant: str, predicted: Array | None = None) -> tuple[Array, Array]:
    """Исправленный кадр и вес зоны блика; вне зоны пиксели исходные.

    ``predicted`` — глубина краски от сети (``net.py apply``, 0..1); нужна только варианту ``net``.
    """
    depth, paper = ink_depth(bgr)
    if variant in ("zones4", "zones4b", "zones5"):
        sheet = text_sheet(bgr, depth, paper)
        guard = raster.detect_protection(bgr) if variant == "zones5" else raster.Protection()
        guard.clear(sheet)
        spots = spot_tiles(bgr, guard) if variant == "zones5" else None
        weight = zone_weight(glare_tiles(np.where(sheet, depth, 0), sheet).pale, depth.shape, spots)
        weight = np.where(fold_shadow(paper), 0, weight).astype(np.float32)
        if variant == "zones5":
            finger = finger_mask(bgr)
            guard.clear(weight)
            sheet &= ~finger
            weight = np.where(finger, 0, weight).astype(np.float32)
        strength = glare_strength(depth, sheet, worst=True)
        shade = None
        if variant == "zones5":
            shade, foreign = paper_shade(bgr)
            weight = np.where(foreign, 0, weight).astype(np.float32)
        gentle = _apply(bgr, depth, weight, local_paper_depth(bgr, depth, weight, True, shade))
        fixed = zones_by_glare(
            bgr, depth, sheet, weight, gentle, strength, bridge=variant == "zones4b", whiten=variant != "zones5"
        )
        if variant == "zones5":
            illustrations.finish(bgr, fixed, weight)
            guard.preserve(bgr, fixed, weight)
        return fixed, weight
    sheet = sheet_mask(bgr, paper) & ~picture_mask(bgr, depth)
    pale = glare_tiles(depth, sheet).pale
    weight = zone_weight(pale, depth.shape)
    if not weight.any():
        return bgr.copy(), weight
    weight = np.where(fold_shadow(paper), 0, weight).astype(np.float32)
    if variant in ("zones", "zones2", "user"):
        power = 2.0 if variant == "zones2" else USER_POWER
        return zone_curve(bgr, depth, sheet, weight, adaptive=variant != "user", power=power), weight
    if variant == "zones3":
        return zones_by_glare(bgr, depth, sheet, weight, restore(bgr, "paper4")[0]), weight
    axis, _ = stroke_axis(depth, sheet)
    level = cv2.resize(np.nan_to_num(pale), (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_LINEAR)
    strength = np.clip(level / 0.5, 0, 1).astype(np.float32)
    if variant in ("net", "mimo"):
        if predicted is None:
            raise ValueError(f"варианту {variant} нужна глубина краски от сети")
        restored = predicted
    elif variant in ("paper3", "paper4"):
        restored = local_paper_depth(bgr, depth, weight, guard=variant == "paper4")
    elif variant in ("paper", "paper2"):
        restored = paper_depth(bgr, depth, weight, keep_edge=variant == "paper2")
    elif variant == "curve":
        restored = curve_depth(depth, sheet, weight)
    elif variant == "core":
        restored = core_depth(depth, strength)
    else:
        restored = new_depth(depth, axis, variant, strength)
    return _apply(bgr, depth, weight, restored), weight
