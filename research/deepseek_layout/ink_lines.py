"""Строки текста по краске: маска краски → компоненты-буквы → цепочки под любым углом → ось, угол, изгиб, контур.

Зачем. Модель хорошо отвечает, ЧТО на странице и примерно ГДЕ, но плохо меряет углы: на ``mts_01`` она ставит
15–23° там, где краска идёт под 30–34°, и повторяет один и тот же четырёхугольник для разных фраз. Поэтому геометрию
строки берём из самой краски, а у модели спрашиваем только класс.

Идея цепочек — Docstrum (O'Gorman, 1993), как в ``ocr_utils/page_layout/rotated_text/docstrum.py``: расстояние между
буквами строки меньше расстояния до соседней строки. Отличие: направление заранее не задано (там — только 0° и 90°),
рёбра набираются жадно от самых коротких, у буквы не больше двух соседей, а поворот на стыке ограничен. Так одинаково
собираются прямая строка, наклонная фраза и дуга.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from research.deepseek_layout.text_rows import blocked, row_chains
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

# Плотность рабочей копии: строчная буква газеты ~1.3 мм — это ~12 px, буквы ещё не слипаются.
WORK_DPI = 240.0
# Краска светлее бумаги хотя бы на эту долю в самом тёмном из каналов (голубая краска видна только в красном).
MIN_CONTRAST = 0.13
# Размер буквы (корень из площади рамки), мм: мельче — точки и пыль, крупнее — рисунок.
GLYPH_MIN_MM = 0.7
GLYPH_MAX_MM = 22.0
# Заполнение рамки краской: у диагонального штриха меньше, у сплошной плашки больше.
GLYPH_FILL = (0.10, 0.92)
# Буквы одной строки: центры не дальше стольких размеров буквы, размеры отличаются не больше чем в столько раз.
LINK_REACH = 1.9
LINK_SIZE_RATIO = 2.0
LINK_NEIGHBOURS = 7
# Поворот цепочки на одной букве, градусы.
LINK_TURN_DEG = 38.0
# Склейка слов в строку: просвет, боковой сдвиг (в высотах строки) и разница направлений.
JOIN_GAP = 2.4
JOIN_OFFSET = 0.45
JOIN_TURN_DEG = 14.0
# Фигура с такой диагональю, мм, разделяет строки: через корешок и линейку слова не склеиваем.
BARRIER_MM = 35.0
# Строка — хотя бы столько букв и такая длина, мм.
LINE_MIN_GLYPHS = 3
LINE_MIN_MM = 4.0
# Ряд — строка вдоль общего направления текста: наклон оси не больше этого. Круче ряд собирает свободный поиск.
ROW_MAX_DEG = 14.0
# Строка не выше стольких высот своих крупных (90-й процентиль) и средних букв: у «бур» 1.3 и 1.9, у склейки двух строк
# больше.
LINE_TALL = 1.6
LINE_TALL_MEDIAN = 2.1
# Слово могло слипнуться в один кусок: ряду хватает такой длины в высотах, даже если кусков меньше трёх.
ROW_MIN_ASPECT = 2.5
# Кусок слова для рядов вытянут сильнее буквы. От линейки его отличает чередование краски и просветов: столько штрихов
# на отрезке длиной в высоту (у букв около двух, у линейки — один штрих на всю длину).
WORD_MAX_ASPECT = 25.0
WORD_MIN_HEIGHT_MM = 0.9
WORD_MIN_STROKES = 0.8
# Короткий ряд не режет повёрнутую на 90° строку хотя бы из стольких букв такой чистоты.
UPRIGHT_MIN_GLYPHS = 6
UPRIGHT_PURITY = 0.9
SHORT_ROW = 8
# Ряд уступает свободной цепочке, если та почти целиком его содержит, заметно длиннее и чиста: это дуга или надпись.
ROW_YIELD_SHARE = 0.8
ROW_YIELD_EXTRA = 3
ROW_YIELD_PURITY = 0.85
# Чистота: доля краски внутри контура, принадлежащая самой строке. У настоящей строки ~0.9, у случайной диагонали,
# собранной из букв соседних строк, ~0.3.
LINE_MIN_PURITY = 0.62
# Ложная диагональ в плотном тексте: контур пересекают хотя бы столько прямых строк, а чистота ниже предела. У всех
# эталонных надписей пересечений не больше одного (замер на 11 кадрах, эксперимент 7).
CROSSED_ROWS = 2
CROSSED_PURITY = 0.9
CROSSED_SLANT_DEG = 15.0
# Добор краски вдоль оси: просвет до следующей компоненты и боковой сдвиг, в высотах строки.
ABSORB_GAP = 1.3
ABSORB_OFFSET = 0.42
# Буквы ряда, который ниже строки во столько раз, добором не берём: это мелкий текст рядом с заголовком.
ABSORB_MIN_ROW = 0.6
# Изгиб (стрелка дуги в высотах строки), с которого ось считается кривой при достаточной длине.
CURVED_SAGITTA = 0.45


@dataclass(frozen=True)
class InkLine:
    """Одна строка краски.

    Координаты — пиксели рабочей копии. ``angle_deg`` положителен, если строка поднимается вправо, и лежит в
    (-90, 90]. ``sagitta`` — стрелка дуги в высотах строки: плюс — концы выше середины, минус —
    середина выше концов.
    """

    index: int
    glyphs: tuple[int, ...]
    polygon: FloatArray
    axis: FloatArray
    angle_deg: float
    sagitta: float
    height: float
    length: float
    purity: float = 1.0

    @property
    def box(self) -> tuple[float, float, float, float]:
        """Охватывающая рамка контура ``(x0, y0, x1, y1)``."""
        low = self.polygon.min(axis=0)
        high = self.polygon.max(axis=0)
        return float(low[0]), float(low[1]), float(high[0]), float(high[1])

    @property
    def centre(self) -> tuple[float, float]:
        """Середина оси."""
        mid = self.axis[len(self.axis) // 2]
        return float(mid[0]), float(mid[1])


@dataclass(frozen=True)
class InkPage:
    """Рабочая копия страницы: маска краски, буквы и строки. ``scale`` — рабочие пиксели на пиксель исходника."""

    ink: BoolArray
    labels: NDArray[np.int32]
    boxes: FloatArray
    lines: list[InkLine]
    scale: float
    dpi: float

    @property
    def size(self) -> tuple[int, int]:
        """(ширина, высота) рабочей копии."""
        return self.ink.shape[1], self.ink.shape[0]

    def px(self, mm: float) -> float:
        """Перевести миллиметры бумаги в пиксели рабочей копии."""
        return mm * self.dpi / 25.4


def ink_mask(rgb: NDArray[np.uint8], dpi: float, min_contrast: float = MIN_CONTRAST) -> BoolArray:
    """Маска краски любого цвета: падение яркости против бумаги в самом тёмном из каналов.

    Бумага оценивается по уменьшенной копии закрытием и размытием, поэтому тень у корешка и желтизна не мешают.
    """
    height, width = rgb.shape[:2]
    factor = max(1.0, dpi / 40.0)
    small = cv2.resize(
        rgb, (max(8, round(width / factor)), max(8, round(height / factor))), interpolation=cv2.INTER_AREA
    )
    kernel = np.ones((9, 9), np.uint8)
    paper_small = np.dstack([cv2.morphologyEx(small[..., c], cv2.MORPH_CLOSE, kernel) for c in range(3)])
    paper_small = cv2.GaussianBlur(paper_small, (0, 0), 3.0)
    paper = cv2.resize(paper_small, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    drop = np.clip((paper - rgb.astype(np.float32)) / np.maximum(paper, 24.0), 0.0, 1.0).max(axis=2)
    drop8 = np.round(drop * 255.0).astype(np.uint8)
    otsu, _ = cv2.threshold(drop8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Порог мягче Оцу: иначе теряется непропечатанный конец слова («разрабатывает» на mts_01).
    threshold = min(max(0.6 * float(otsu) / 255.0, min_contrast), 0.35)
    return np.asarray(drop > threshold, dtype=np.bool_)


def _strokes(ids: list[int], labels: NDArray[np.int32], boxes: FloatArray) -> float:
    """Сколько раз краска чередуется с просветом вдоль компонент на отрезке длиной в их высоту."""
    count = reach = 0.0
    for component in ids:
        x0, y0, x1, y1 = (int(v) for v in boxes[component])
        quarter = (y1 - y0) // 4
        own = labels[y0 + quarter : y1 - quarter, x0:x1] == component
        starts = own & ~np.pad(own, ((0, 0), (1, 0)))[:, :-1]
        count += float(starts.sum(axis=1).mean())
        reach += (x1 - x0) / (y1 - y0)
    return count / max(reach, 1e-9)


def _glyphs(ink: BoolArray, dpi: float) -> tuple[NDArray[np.int32], FloatArray, NDArray[np.int64], NDArray[np.int64]]:
    """Компоненты краски, номера похожих на буквы и номера похожих на буквы или слипшиеся слова."""
    count, found, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    labels = np.asarray(found, dtype=np.int32)
    boxes = np.zeros((count, 4), np.float64)
    boxes[:, 0] = stats[:, cv2.CC_STAT_LEFT]
    boxes[:, 1] = stats[:, cv2.CC_STAT_TOP]
    boxes[:, 2] = boxes[:, 0] + stats[:, cv2.CC_STAT_WIDTH]
    boxes[:, 3] = boxes[:, 1] + stats[:, cv2.CC_STAT_HEIGHT]
    width = stats[:, cv2.CC_STAT_WIDTH].astype(np.float64)
    height = stats[:, cv2.CC_STAT_HEIGHT].astype(np.float64)
    size_mm = np.sqrt(width * height) * 25.4 / dpi
    fill = stats[:, cv2.CC_STAT_AREA] / np.maximum(width * height, 1.0)
    aspect = np.maximum(width, height) / np.maximum(np.minimum(width, height), 1.0)
    keep = (size_mm >= GLYPH_MIN_MM) & (size_mm <= GLYPH_MAX_MM)
    keep &= (fill >= GLYPH_FILL[0]) & (fill <= GLYPH_FILL[1])
    word = keep & (aspect > 6.0) & (aspect <= WORD_MAX_ASPECT) & (width > height)
    word &= height * 25.4 / dpi >= WORD_MIN_HEIGHT_MM
    keep &= aspect <= 6.0
    keep[0] = word[0] = False
    for component in np.flatnonzero(word):
        word[component] = _strokes([int(component)], labels, boxes) >= WORD_MIN_STROKES
    word |= keep
    return labels, boxes, np.flatnonzero(keep), np.flatnonzero(word)


def _fold(angle: float) -> float:
    """Свести направление прямой к (-90, 90]."""
    while angle <= -90.0:
        angle += 180.0
    while angle > 90.0:
        angle -= 180.0
    return angle


def _turn(first: FloatArray, second: FloatArray) -> float:
    """Угол между двумя векторами направления, градусы."""
    denom = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denom <= 1e-9:
        return 180.0
    return math.degrees(math.acos(float(np.clip(np.dot(first, second) / denom, -1.0, 1.0))))


def _letter_chains(centres: FloatArray, sizes: FloatArray) -> list[list[int]]:
    """Жадно связать буквы в цепочки: короткие рёбра раньше, не больше двух соседей, без резких поворотов."""
    count = len(centres)
    if count < 2:
        return [[i] for i in range(count)]
    tree = cKDTree(centres)
    distances, neighbours = tree.query(centres, k=min(LINK_NEIGHBOURS + 1, count))
    edges: list[tuple[float, int, int]] = []
    for i in range(count):
        for distance, j in zip(distances[i][1:], neighbours[i][1:], strict=True):
            j = int(j)
            if j <= i and i in neighbours[j]:
                continue
            small, large = sorted((float(sizes[i]), float(sizes[j])))
            if large > LINK_SIZE_RATIO * small:
                continue
            relative = float(distance) / (0.5 * (small + large))
            if relative <= LINK_REACH:
                edges.append((relative, i, j))
    edges.sort()

    links: list[list[int]] = [[] for _ in range(count)]
    parent = list(range(count))

    def root(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for _, i, j in edges:
        if len(links[i]) >= 2 or len(links[j]) >= 2 or root(i) == root(j):
            continue
        step = centres[j] - centres[i]
        if links[i] and _turn(centres[i] - centres[links[i][0]], step) > LINK_TURN_DEG:
            continue
        if links[j] and _turn(step, centres[links[j][0]] - centres[j]) > LINK_TURN_DEG:
            continue
        links[i].append(j)
        links[j].append(i)
        parent[root(i)] = root(j)

    chains: list[list[int]] = []
    seen = [False] * count
    for start in range(count):
        if seen[start] or len(links[start]) == 2:
            continue
        chain = [start]
        seen[start] = True
        while True:
            following = [n for n in links[chain[-1]] if not seen[n]]
            if not following:
                break
            chain.append(following[0])
            seen[following[0]] = True
        chains.append(chain)
    return chains


def _direction(chain: list[int], centres: FloatArray) -> FloatArray | None:
    """Направление цепочки (единичный вектор от начала к концу); у одиночной буквы его нет."""
    if len(chain) < 2:
        return None
    points = centres[chain]
    if len(chain) == 2:
        vector = points[1] - points[0]
    else:
        centred = points - points.mean(axis=0)
        _, _, axes = np.linalg.svd(centred, full_matrices=False)
        vector = axes[0]
        if np.dot(vector, points[-1] - points[0]) < 0:
            vector = -vector
    norm = float(np.linalg.norm(vector))
    return np.asarray(vector / norm, dtype=np.float64) if norm > 1e-9 else None


def _join_words(chains: list[list[int]], centres: FloatArray, sizes: FloatArray, barrier: BoolArray) -> list[list[int]]:
    """Склеить слова в строки: концы напротив друг друга, направление общее, просвет с пробел, без фигур между."""
    current = [list(chain) for chain in chains]
    # Несколько проходов: после склейки направление длинной цепочки точнее, и к ней пристают одиночные буквы.
    for _ in range(4):
        ends: list[tuple[int, int]] = []
        points: list[FloatArray] = []
        for number, chain in enumerate(current):
            for side in (0, -1):
                ends.append((number, side))
                points.append(centres[chain[side]])
        if len(points) < 2:
            break
        directions = [_direction(chain[:8], centres) for chain in current]
        tails = [_direction(chain[-8:], centres) for chain in current]
        heights = [float(np.median(sizes[chain])) for chain in current]
        tree = cKDTree(np.array(points))
        candidates: list[tuple[float, int, int, int, int]] = []
        for a, (first, first_side) in enumerate(ends):
            reach = (JOIN_GAP + 1.0) * heights[first]
            for b in tree.query_ball_point(points[a], reach):
                second, second_side = ends[b]
                if second == first:
                    continue
                low, high = sorted((heights[first], heights[second]))
                if high > 1.8 * low:
                    continue
                # Направление наружу от конца первой цепочки.
                outward = tails[first] if first_side == -1 else directions[first]
                if outward is None:
                    continue
                if first_side == 0:
                    outward = -outward
                step = points[b] - points[a]
                along = float(np.dot(step, outward))
                across = abs(float(step[0] * outward[1] - step[1] * outward[0]))
                unit = 0.5 * (low + high)
                if not 0.2 * unit < along <= (JOIN_GAP + 1.0) * unit or across > JOIN_OFFSET * unit + 0.06 * along:
                    continue
                other = directions[second] if second_side == 0 else tails[second]
                if other is not None:
                    inward = other if second_side == 0 else -other
                    limit = (
                        JOIN_TURN_DEG if min(len(current[first]), len(current[second])) >= 4 else 2.0 * JOIN_TURN_DEG
                    )
                    if _turn(outward, inward) > limit:
                        continue
                if blocked(barrier, points[a], points[b]):
                    continue
                candidates.append((along / unit + 2.0 * across / unit, first, first_side, second, second_side))
        candidates.sort()
        used: set[tuple[int, int]] = set()
        gone: set[int] = set()
        joined: list[list[int]] = []
        for _, first, first_side, second, second_side in candidates:
            if first in gone or second in gone or (first, first_side) in used or (second, second_side) in used:
                continue
            left = current[first] if first_side == -1 else current[first][::-1]
            right = current[second] if second_side == 0 else current[second][::-1]
            joined.append(left + right)
            gone.update((first, second))
            used.update(((first, first_side), (second, second_side)))
        if not joined:
            break
        current = [chain for number, chain in enumerate(current) if number not in gone] + joined
    return current


def _profile_angle(points: FloatArray, start: float, spread: float) -> float:
    """Уточнить угол прямой строки по самой резкой проекции краски в пределах ``start ± spread`` градусов."""
    best_angle, best_score = start, -1.0
    for angle in np.arange(start - spread, start + spread + 0.01, 0.5):
        radians = math.radians(float(angle))
        offsets = points[:, 0] * math.sin(radians) + points[:, 1] * math.cos(radians)
        bins = np.bincount((offsets - offsets.min()).astype(np.int64)).astype(np.float64)
        score = float((bins**2).sum())
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle


def _component_points(component: int, labels: NDArray[np.int32], boxes: FloatArray) -> FloatArray:
    """Пиксели краски одной компоненты."""
    x0, y0, x1, y1 = (int(v) for v in boxes[component])
    ys, xs = np.nonzero(labels[y0:y1, x0:x1] == component)
    return np.column_stack([xs + x0, ys + y0]).astype(np.float64)


def _build_line(
    index: int, ids: list[int], centres: FloatArray, sizes: FloatArray, labels: NDArray[np.int32], boxes: FloatArray
) -> InkLine | None:
    """Построить ось и контур строки по краске её компонент (``ids`` — номера компонент вдоль строки)."""
    # Слово, слипшееся в один кусок, бывает только в ряду: начинаем с горизонтали, угол уточнит проекция.
    direction = np.array([1.0, 0.0]) if len(ids) == 1 else _direction(ids, centres)
    if direction is None:
        return None
    ink_points = np.concatenate([_component_points(component, labels, boxes) for component in ids])
    size = float(np.median(sizes[ids]))

    angle = _fold(-math.degrees(math.atan2(float(direction[1]), float(direction[0]))))
    span = float(np.linalg.norm(centres[ids[-1]] - centres[ids[0]])) + size
    # На коротком слове центры букв пляшут из-за «р», «б», «й» — там проекция точнее; длинной строке она не нужна.
    if span < 14.0 * size:
        angle = _fold(_profile_angle(ink_points, angle, 9.0 if len(ids) < 8 else 5.0))
    radians = math.radians(angle)
    along = np.array([math.cos(radians), -math.sin(radians)])
    normal = np.array([math.sin(radians), math.cos(radians)])
    origin = ink_points.mean(axis=0)
    t = (ink_points - origin) @ along
    n = (ink_points - origin) @ normal

    glyph_t = (centres[ids] - origin) @ along
    glyph_n = (centres[ids] - origin) @ normal
    length = float(t.max() - t.min())
    curve = np.zeros(3)
    if len(ids) >= 6 and length > 5.0 * size:
        fitted = np.polyfit(glyph_t, glyph_n, 2)
        residual = np.abs(glyph_n - np.polyval(fitted, glyph_t))
        keep = residual <= 3.0 * max(float(np.median(residual)), 0.5)
        if keep.sum() >= 5:
            fitted = np.polyfit(glyph_t[keep], glyph_n[keep], 2)
        curve = np.asarray(fitted, dtype=np.float64)
    offsets = n - np.polyval(curve, t)
    top, bottom = float(np.percentile(offsets, 0.5)), float(np.percentile(offsets, 99.5))
    line_height = max(bottom - top, 1.0)
    sagitta = -float(curve[0]) * (length / 2.0) ** 2 / line_height

    steps = np.linspace(float(t.min()), float(t.max()), 2 if abs(sagitta) < 0.1 else 13)
    middle = np.polyval(curve, steps)
    axis = origin + np.outer(steps, along) + np.outer(middle + 0.5 * (top + bottom), normal)
    upper = origin + np.outer(steps, along) + np.outer(middle + top, normal)
    lower = origin + np.outer(steps, along) + np.outer(middle + bottom, normal)
    return InkLine(index, tuple(ids), np.vstack([upper, lower[::-1]]), axis, angle, sagitta, line_height, length)


def _purity(line: InkLine, labels: NDArray[np.int32]) -> float:
    """Доля краски внутри контура, которая принадлежит компонентам самой строки."""
    x0, y0, x1, y1 = line.box
    left, top = max(0, int(x0)), max(0, int(y0))
    window = labels[top : int(y1) + 2, left : int(x1) + 2]
    mask = np.zeros(window.shape, np.uint8)
    cv2.fillPoly(mask, [np.round(line.polygon - (left, top)).astype(np.int32)], 1)
    inside = window[(mask > 0) & (window > 0)]
    return float(np.isin(inside, line.glyphs).mean()) if inside.size else 0.0


def _absorb(
    line: InkLine,
    centres: FloatArray,
    labels: NDArray[np.int32],
    boxes: FloatArray,
    free: BoolArray,
    barrier: BoolArray,
) -> list[int]:
    """Компоненты строки вместе с соседями вдоль оси: слипшиеся слоги, кавычки, бледный конец слова.

    Добираемая компонента целиком лежит в полосе строки (с небольшим запасом): корешок, рамка или рисунок,
    задевающие строку краем, не подходят. Через крупную фигуру (``barrier``) добор не перешагивает: за корешком
    начинается соседняя страница.
    """
    radians = math.radians(line.angle_deg)
    along = np.array([math.cos(radians), -math.sin(radians)])
    normal = np.array([math.sin(radians), math.cos(radians)])
    origin = np.array(line.centre)
    axis_t = (line.axis - origin) @ along
    axis_n = (line.axis - origin) @ normal
    t = (centres - origin) @ along
    n = (centres - origin) @ normal
    low, high = float(axis_t.min()), float(axis_t.max())
    reach = ABSORB_GAP * line.height
    offset = np.abs(n - np.interp(t, axis_t, axis_n))
    candidates = free & (offset <= ABSORB_OFFSET * line.height)
    candidates[list(line.glyphs)] = False
    diagonal = np.hypot(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    candidates &= diagonal <= 12.0 * line.height

    chosen = list(line.glyphs)
    while True:
        near = np.flatnonzero(candidates & (t + 0.5 * diagonal >= low - reach) & (t - 0.5 * diagonal <= high + reach))
        added = False
        for component in near:
            points = _component_points(int(component), labels, boxes) - origin
            point_t, point_n = points @ along, points @ normal
            # Проверенная компонента второй раз не нужна, если она не подошла поперёк; дальний просвет — подождём.
            if np.abs(point_n - np.interp(point_t, axis_t, axis_n)).max() > 0.72 * line.height:
                candidates[component] = False
                continue
            if point_t.min() > high + reach or point_t.max() < low - reach:
                continue
            candidates[component] = False
            nearest = min(chosen, key=lambda item: abs(float(t[item] - t[component])))
            if blocked(barrier, centres[nearest], centres[component]):
                continue
            chosen.append(int(component))
            low, high = min(low, float(point_t.min())), max(high, float(point_t.max()))
            added = True
        if not added:
            return sorted(chosen, key=lambda item: float(t[item]))


def _crosses_rows(lines: list[InkLine], line: InkLine) -> bool:
    """Случайная диагональ: собрана из букв нескольких прямых строк, которые она пересекает."""
    if abs(line.angle_deg) < CROSSED_SLANT_DEG or line.purity >= CROSSED_PURITY:
        return False
    x0, y0, x1, y1 = line.box
    rows = 0
    for other in lines:
        if other is line or abs(other.angle_deg) >= 8.0 or len(other.glyphs) < 6:
            continue
        ox0, oy0, ox1, oy1 = other.box
        tall = min(oy1, y1) - max(oy0, y0) > 0.5 * other.height
        rows += tall and min(ox1, x1) - max(ox0, x0) > -other.height
    return rows >= CROSSED_ROWS


def _height_limit(line: InkLine, boxes: FloatArray) -> float:
    """Предел высоты строки по размеру её букв: выше него — склейка нескольких строк."""
    ids = list(line.glyphs)
    # У повёрнутых букв поперёк строки лежит не высота рамки; диагональ рамки не меньше любого её размера.
    if abs(line.angle_deg) <= ROW_MAX_DEG:
        sizes = boxes[ids, 3] - boxes[ids, 1]
    else:
        sizes = np.hypot(boxes[ids, 2] - boxes[ids, 0], boxes[ids, 3] - boxes[ids, 1])
    return min(LINE_TALL * float(np.percentile(sizes, 90)), LINE_TALL_MEDIAN * float(np.median(sizes)))


def _is_row(line: InkLine, labels: NDArray[np.int32], boxes: FloatArray) -> bool:
    """Похожа ли цепочка на ряд: пологая и достаточно длинная; короткая — ещё и с чередованием штрихов."""
    if abs(line.angle_deg) > ROW_MAX_DEG:
        return False
    if len(line.glyphs) >= LINE_MIN_GLYPHS:
        return True
    enough = line.length >= ROW_MIN_ASPECT * line.height
    return enough and _strokes(list(line.glyphs), labels, boxes) >= WORD_MIN_STROKES


def _yields(row: InkLine, free_lines: list[InkLine]) -> bool:
    """Ряд собран из букв другой надписи: верх дуги, ступенька наклонной фразы, поперёк повёрнутого текста.

    Либо его почти целиком содержит одна чистая цепочка заметно длиннее, либо почти все его буквы разобраны чистыми
    крутыми и изогнутыми цепочками.
    """
    own = set(row.glyphs)
    enough = ROW_YIELD_SHARE * len(own)
    taken: set[int] = set()
    total = 0
    for line in free_lines:
        common = own.intersection(line.glyphs)
        if line.purity < ROW_YIELD_PURITY or not common:
            continue
        if len(line.glyphs) >= len(own) + ROW_YIELD_EXTRA and len(common) >= enough:
            return True
        upright = abs(line.angle_deg) > 70.0 and line.purity >= UPRIGHT_PURITY
        if upright and len(line.glyphs) >= UPRIGHT_MIN_GLYPHS and len(own) < SHORT_ROW:
            return True
        if abs(line.angle_deg) > ROW_MAX_DEG or is_curved(line):
            taken |= common
            total += len(line.glyphs)
    return len(taken) >= enough and total >= len(own) + ROW_YIELD_EXTRA


def find_lines(ink: BoolArray, dpi: float) -> tuple[NDArray[np.int32], FloatArray, list[InkLine]]:
    """Собрать строки под любым углом по маске краски.

    Returns:
        Карта компонент, рамки компонент и строки.
    """
    labels, boxes, glyph_ids, word_ids = _glyphs(ink, dpi)
    if not len(word_ids):
        return labels, boxes, []
    centres = np.column_stack([0.5 * (boxes[:, 0] + boxes[:, 2]), 0.5 * (boxes[:, 1] + boxes[:, 3])])
    sizes = np.sqrt((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    diagonal_mm = np.hypot(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]) * 25.4 / dpi
    large = np.asarray(diagonal_mm > BARRIER_MM, dtype=np.bool_)
    large[0] = False
    letters, letter_sizes = centres[glyph_ids], sizes[glyph_ids]
    barrier = np.asarray(large[labels], dtype=np.bool_)
    min_length = LINE_MIN_MM * dpi / 25.4

    def built(chains: list[list[int]]) -> list[InkLine]:
        found: list[InkLine] = []
        for chain in chains:
            line = _build_line(0, chain, centres, sizes, labels, boxes)
            if line is None or line.length < min_length or line.height > _height_limit(line, boxes):
                continue
            purity = _purity(line, labels)
            if purity >= LINE_MIN_PURITY:
                found.append(replace(line, purity=purity))
        return found

    def rows_of(chains: list[list[int]]) -> list[InkLine]:
        found = built([[int(word_ids[g]) for g in chain] for chain in chains])
        kept = [line for line in found if _is_row(line, labels, boxes) and not _yields(line, slanted)]
        # Длинные строки первыми забирают краску вдоль себя.
        return sorted(kept, key=lambda item: -item.length)

    free_chains = _join_words(_letter_chains(letters, letter_sizes), letters, letter_sizes, barrier)
    slanted = built([[int(glyph_ids[g]) for g in chain] for chain in free_chains if len(chain) >= LINE_MIN_GLYPHS])
    words, joined = row_chains(boxes[word_ids], barrier)
    rows, pieces = rows_of(joined), rows_of(words)

    # Ряды идут раньше свободных цепочек: иначе диагональ отбирает буквы у строк, которые пересекает.
    slanted.sort(key=lambda item: -len(item.glyphs))
    dust = 0.35 * GLYPH_MIN_MM * dpi / 25.4
    free = np.asarray(sizes >= dust, dtype=np.bool_)
    free[0] = False
    row_height = np.full(len(boxes), np.inf)
    for line in rows:
        row_height[list(line.glyphs)] = line.height
    lines: list[InkLine] = []
    # Слова идут после рядов: они нужны там, где ряд склеился из двух строк и не прошёл проверку.
    for line in rows + pieces + slanted:
        own = [g for g in line.glyphs if free[g]]
        if len(own) < max(min(LINE_MIN_GLYPHS, len(line.glyphs)), 0.6 * len(line.glyphs)):
            continue
        reachable = np.asarray(free & (row_height >= ABSORB_MIN_ROW * line.height), dtype=np.bool_)
        ids = _absorb(line, centres, labels, boxes, reachable, barrier)
        ids = [g for g in ids if free[g]]
        grown = _build_line(len(lines), ids, centres, sizes, labels, boxes) if len(ids) > len(own) else None
        # Предел берём по буквам до добора: точки и кавычки занизили бы его.
        tallest = min(1.35 * line.height, _height_limit(line, boxes))
        if grown is None or _purity(grown, labels) < LINE_MIN_PURITY or grown.height > tallest:
            ids = own
            grown = _build_line(len(lines), own, centres, sizes, labels, boxes)
        if grown is None:
            continue
        free[ids] = False
        lines.append(replace(grown, purity=_purity(grown, labels)))
    real = [line for line in lines if not _crosses_rows(lines, line)]
    return labels, boxes, [replace(line, index=number) for number, line in enumerate(real)]


def analyse_page(image: Image.Image, src_dpi: float, work_dpi: float = WORK_DPI) -> InkPage:
    """Разобрать страницу: уменьшить до рабочей плотности, найти краску и строки."""
    if src_dpi <= 0:
        raise ValueError(f"src_dpi должен быть > 0, получено {src_dpi}")
    scale = min(1.0, work_dpi / src_dpi)
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if scale < 0.999:
        target = (max(1, round(rgb.shape[1] * scale)), max(1, round(rgb.shape[0] * scale)))
        rgb = np.asarray(cv2.resize(rgb, target, interpolation=cv2.INTER_AREA), dtype=np.uint8)
    dpi = src_dpi * scale
    ink = ink_mask(rgb, dpi)
    labels, boxes, lines = find_lines(ink, dpi)
    return InkPage(ink=ink, labels=labels, boxes=boxes, lines=lines, scale=scale, dpi=dpi)


def local_tilt(lines: list[InkLine], line: InkLine, reach_heights: float = 9.0) -> float:
    """Наклон обычного текста вокруг строки: медиана углов длинных почти прямых соседей (0°, если их нет)."""
    cx, cy = line.centre
    angles: list[float] = []
    for other in lines:
        if other.index == line.index or abs(other.angle_deg) > 12.0 or len(other.glyphs) < 8:
            continue
        x0, y0, x1, y1 = other.box
        dx = max(x0 - cx, 0.0, cx - x1)
        dy = max(y0 - cy, 0.0, cy - y1)
        if max(dx, dy) <= reach_heights * max(line.height, other.height):
            angles.append(other.angle_deg)
    return float(np.median(angles)) if len(angles) >= 3 else 0.0


def slant_deg(lines: list[InkLine], line: InkLine) -> float:
    """Отклонение строки от наклона обычного текста рядом, градусы со знаком."""
    return _fold(line.angle_deg - local_tilt(lines, line))


def is_curved(line: InkLine) -> bool:
    """Заметно изогнутая ось (дуга, волна), а не дрожание центров букв."""
    return abs(line.sagitta) >= CURVED_SAGITTA and line.length >= 6.0 * line.height
