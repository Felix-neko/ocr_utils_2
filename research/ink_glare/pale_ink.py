"""Дополнительная защита бледной красной печати в цветной zones5. Координаты после EXIF."""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from ink_glare.detect import Array

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Line:
    """Оттенок относительно бумаги, размер и наклон штрихов строки."""

    box: Box
    size: float
    tilt: float
    hue: tuple[float, float]
    tone: Array
    depth: float
    letters: int
    consistent: float
    slope: float
    center: float

    @property
    def warm(self) -> bool:
        """Слабая красная печать. Холодная кайма блика сюда попадать не должна."""
        return self.hue[0] >= 5 and self.hue[1] >= 2.5 and self.consistent >= 0.6

    @property
    def dense(self) -> bool:
        """Кандидат в образцы. Плотная краска должна сохранять свой оттенок."""
        return self.depth >= 160 and min(self.hue) >= 8 and self.hue[0] >= 13 and self.consistent >= 0.65


@dataclass(frozen=True)
class Decision:
    """Строка, источник цвета или отказ от усиления, число изменённых точек."""

    line: Line
    donor: Line | None
    changed: int


def _paper(src: Array, depth: Array, width: int = 31) -> Array:
    """Сгладить бумагу рядом со штрихом, не усредняя её вместе с краской."""
    bright = np.uint8(depth < 8)
    count = cv2.boxFilter(bright, cv2.CV_32F, (width, width), normalize=False)
    total = cv2.boxFilter(src * bright[:, :, None], cv2.CV_32F, (width, width), normalize=False)
    return total / count.clip(1)[:, :, None]


def _line(
    src: Array, depth: Array, ink: Array, box: Box, size: float, count: int, slope: float, center: float
) -> Line | None:
    paper = _paper(src, depth)
    usable = ink & (paper.min(axis=2) > 160)
    # На красной заливке несколько светлых просветов дают ложный цвет всей строки.
    # Требуем, чтобы локальная бумага была видна хотя бы под половиной следов букв.
    if usable.sum() < max(280, 0.5 * ink.sum()):
        return None
    middle, level = np.percentile(depth[usable], [50, 85])
    core = usable & (depth >= middle)
    ratios = src[core] / paper[core]
    blue, green, red = ratios.T
    changes = np.stack((red - green, red - blue), axis=1) * 255
    rg, rb = np.median(changes, axis=0)
    if rg < 3 or rb < 0:
        return None
    if np.median(np.ptp(paper[core], axis=1)) > 52:
        return None
    consistency = np.mean((changes[:, 0] > 2.5) & (changes[:, 1] > 0))
    # Оцениваем пигмент на середине распределения. В тенях глубокий чёрный срезает оттенок.
    tone = np.median(ratios[depth[core] <= level], axis=0)
    field = depth.astype(np.float32) * ink
    dx = cv2.Sobel(field, -1, 1, 0)
    dy = cv2.Sobel(field, -1, 0, 1)
    vertical = (abs(dx) > 60) & (abs(dy) < abs(dx) * 0.8)
    if not vertical.any():
        return None
    tilt = float(np.median(-dy[vertical] / dx[vertical]))
    return Line(box, size, tilt, (float(rg), float(rb)), tone, float(level), count, float(consistency), slope, center)


def _scan(src: Array, depth: Array, limit: int, offset: int) -> list[Line]:
    # На высоком пороге бледные буквы исчезают, на низком ореолы у плотной краски склеивают строки.
    _, ids, stats, _ = cv2.connectedComponentsWithStats(np.uint8(depth >= limit))
    x, y, w, h, area = stats.T
    possible = (w >= 3) & (h >= 16) & (h <= 112) & (w <= h * 4) & (area >= 50) & (w < 130) & (area < 0.84 * w * h)
    possible[0] = False
    keys = np.flatnonzero(possible)
    cx = (x + w // 2) // 4
    cy = (y + h // 2) // 4
    # Группировка по середине буквы не даёт верхним и нижним выносным частям объединить соседние строки.
    centers = np.zeros((depth.shape[0] // 4 + 1, depth.shape[1] // 4 + 1), np.uint8)
    centers[cy[keys], cx[keys]] = 1
    _, groups = cv2.connectedComponents(cv2.dilate(centers, np.ones((5, 33), np.uint8)))
    tags = groups[cy[keys], cx[keys]]
    lines = []
    for tag in np.unique(tags):
        indices = keys[tags == tag]
        if len(indices) < 6:
            continue
        left, top = int(x[indices].min()), int(y[indices].min())
        right, bottom = int((x[indices] + w[indices]).max()), int((y[indices] + h[indices]).max())
        if bottom - top > 130 or right - left < 160:
            continue
        size = float(np.median(h[indices]))
        x_mid = cx[indices] * 4
        y_mid = cy[indices] * 4
        if np.ptp(x_mid) < 2 * size:
            continue
        slope, origin = np.polyfit(x_mid, y_mid, 1)
        if abs(slope) > 0.2 or np.std(y_mid - origin - slope * x_mid) > 0.31 * size:
            continue
        rect = np.s_[top:bottom, left:right]
        ink = np.isin(ids[rect], indices)
        box = left + offset, top, right - left, bottom - top
        line = _line(src[rect], depth[rect], ink, box, size, len(indices), slope, origin + slope * left + 2)
        if line is not None:
            lines.append(line)
    return lines


def _neighbors(a: Line, b: Line) -> bool:
    x, y, w, h = a.box
    u, v, width, height = b.box
    return (
        min(x + w, u + width) - max(x, u) >= a.size
        and 0.9 * a.size < abs(y + h / 2 - v - height / 2) < 2.95 * a.size
        and abs(b.size - a.size) <= a.size * 0.28
        and abs(a.tilt - b.tilt) < 0.08
    )


def exemplar(line: Line, references: list[Line]) -> Line | None:
    """Сравнить направление цвета, высоту и наклон. Случайные точки и рамки образцами не служат."""
    candidates = []
    for sample in references:
        if not sample.dense or sample.letters < 10:
            continue
        similarity = np.dot(line.hue, sample.hue) / (np.linalg.norm(line.hue) * np.linalg.norm(sample.hue))
        scale = abs(sample.size / line.size - 1)
        slant = abs(sample.tilt - line.tilt)
        if similarity < 0.94 or scale > 0.2 or slant > 0.08 or np.ptp(sample.tone) < 0.055:
            continue
        candidates.append((float(1 - similarity + slant + scale), sample))
    return min(candidates, key=lambda a: a[0])[1] if candidates else None


def _extend(source: Array, depth: Array, line: Line, span: tuple[int, int]) -> Line:
    """Дойти до края слова, если слипшиеся буквы не прошли отбор компонент по размеру."""
    x, y, w, h = line.box
    step = round(1.5 * line.size)

    def follow(start: int, direction: int) -> int:
        edge = start
        # Далеко от опор экстраполяция наклона может попасть уже в другую строку.
        for _ in range(8):
            end = min(span[1], max(span[0], edge + direction * step))
            a, b = sorted((edge, end))
            if b - a < line.size / 2:
                break
            axis = line.center + (np.arange(a, b) - x) * line.slope
            top = max(0, int(axis.min() - line.size))
            rect = np.s_[top : int(axis.max() + line.size), a:b]
            d = depth[rect]
            band = abs(np.arange(top, top + len(d))[:, None] - axis) < 0.68 * line.size
            ink = band & (d >= 27)
            if ink.sum() < 0.05 * line.size**2 or np.percentile(d[ink], 85) > 1.5 * line.depth:
                break
            paper = _paper(source[rect], d)[ink]
            if np.median(paper.min(1)) < 160:
                break
            blue, green, red = (source[rect][ink] / paper.clip(1)).T
            if np.median(red - green) < 4 / 255 or np.median(red - blue) < 2 / 255:
                break
            edge = end
        return edge

    left, right = follow(x, -1), follow(x + w, 1)
    dy1 = (left - x) * line.slope
    dy2 = (right - x - w) * line.slope
    top = max(0, y + int(np.floor(min(dy1, dy2))))
    bottom = min(len(source), y + h + int(np.ceil(max(dy1, dy2))))
    return replace(line, box=(left, top, right - left, bottom - top), center=line.center + dy1)


def _restore(
    source: Array,
    depth: Array,
    old: Array,
    output: Array,
    support: Array,
    line: Line,
    donor: Line | None,
    span: tuple[int, int],
) -> int:
    x, y, w, h = line.box
    mx = round(1.9 * line.size)
    my = round(0.65 * line.size)
    left, top = max(span[0], x - mx), max(0, y - my)
    rect = np.s_[top : y + h + my, left : min(span[1], x + w + mx)]
    patch = source[rect]
    d = depth[rect]
    rows = np.arange(top, top + len(d))[:, None]
    axis = line.center + (np.arange(left, left + d.shape[1]) - x) * line.slope
    zone = abs(rows - axis) <= line.size * 1.04
    # Единичные тёмные точки внутри бледной краски всё ещё часть штриха. Плотную соседнюю печать исключаем.
    _, ids, stats, _ = cv2.connectedComponentsWithStats(np.uint8(d > 150))
    large = stats[:, 4] >= 52
    large[0] = False
    foreign = cv2.dilate(np.uint8(large[ids]), np.ones((13, 13), np.uint8))
    active = (cv2.dilate(d, np.ones((7, 7), np.uint8)) >= 15) & zone & (foreign == 0) & ~old[rect]
    if line.dense:
        # При уверенной плотности оставляем исходник только на штрихах согласованного оттенка.
        # Без проверки отдельной буквы в эту защиту попадёт чёрный текст в конце строки.
        paper = _paper(patch, d, max(31, round(line.size * 0.73) | 1))
        ratio = patch / np.maximum(paper, 160)
        warm = (ratio[:, :, 2] - ratio[:, :, 1] > 0.024) & (ratio[:, :, 2] - ratio[:, :, 0] > 0.01) & (d > 50)
        nearby = cv2.dilate(np.uint8(warm), np.ones((15, 15), np.uint8)) > 0
        active = zone & nearby & ~old[rect]
    trial = output[rect].copy()
    trial[active] = patch[active]
    if donor is not None:
        paper = _paper(patch, d, max(31, round(line.size * 0.73) | 1))
        # Убираем разность от неравномерной бумаги и JPEG перед усилением.
        width = max(13, round(line.size * 0.38) | 1)
        floor = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((width, width), np.uint8))
        trace = cv2.subtract(d, floor).astype(np.float32)
        # Белый ореол у штриха даёт ложную глубину на всей площади окна максимума.
        # Ограничиваем усиление по перепаду с мягким фоном без одиночных светлых пиков.
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        soft = cv2.GaussianBlur(gray, (0, 0), max(1.5, line.size * 0.075))
        local = cv2.dilate(soft, np.ones((width, width), np.uint8))
        trace = np.minimum(trace, cv2.subtract(local, gray).astype(np.float32) * 1.6)
        alpha = np.clip((cv2.GaussianBlur(trace, (5, 5), 1.15) - 7) / (line.depth * 0.60 - 7), 0, 1)
        alpha = alpha * alpha * (3 - 2 * alpha)
        target = paper * (1 - alpha[:, :, None] * (1 - donor.tone))
        fill = active & (trace > 8) & (paper.min(2) >= 160) & (target.mean(2) < patch.mean(2))
        trial[fill] = np.uint8(np.clip(np.rint(target[fill]), 0, 255))
    changed = int((trial != output[rect]).any(2).sum())
    output[rect] = trial
    support[rect] |= active
    return changed


def supplement(
    source: Array, baseline: Array, protected: Array, *, spans: list[tuple[int, int]], borrow: bool = True
) -> tuple[Array, Array, list[Decision]]:
    """Добавить защиту очень бледных красных строк на разрешённых полосах разворота.

    Args:
        source: BGR исходника с исключёнными библиотечными пометами.
        baseline: Результат цветной zones5 до записи JPEG.
        protected: Маска ранее обработанной цветной краски и исключений.
        spans: Интервалы по x, каждая сторона отдельно, верхняя граница не включена.
        borrow: При наличии надёжного образца усилить печать в пределах исходных штрихов.
    """
    if source.shape != baseline.shape or source.shape[:2] != protected.shape:
        raise ValueError("Разные размеры источника, результата или защиты")
    gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    paper = cv2.dilate(gray, np.ones((25, 25), np.uint8))
    depth = cv2.subtract(paper, gray)
    depth[paper <= 168] = 0
    targets = []
    for left, right in spans:
        if not 0 <= left < right <= source.shape[1]:
            raise ValueError("Полоса за границами разворота")
        patch = source[:, left:right]
        d = depth[:, left:right]
        lines = [line for line in _scan(patch, d, 27, left) if line.depth < 102]
        for line in lines:
            neighbor = any(_neighbors(line, b) and b.warm for b in lines)
            warm = line.warm and (neighbor or (line.letters >= 12 and min(line.hue) > 6))
            if warm or (neighbor and line.hue[0] >= 4 and line.consistent > 0.5):
                targets.append((line, (left, right)))
    # На большинстве страниц брать образец не для чего. Пропускаем второй проход и копии всего кадра.
    if not targets:
        return baseline, protected, []
    samples = []
    for left, right in spans:
        candidates = _scan(source[:, left:right], depth[:, left:right], 70, left) if borrow else []
        samples.append([line for line in candidates if line.dense])
    references = [line for group in samples for line in group]
    output = baseline.copy()
    support = protected.copy()
    decisions = []
    for line, span in targets:
        donor = exemplar(line, references)
        line = _extend(source, depth, line, span)
        changed = _restore(source, depth, protected, output, support, line, donor, span)
        decisions.append(Decision(line, donor, changed))
    # У сохраняемого образца тоже не должно быть почерневших фрагментов после исходной обработки.
    used = [d.donor for d in decisions if d.donor is not None]
    for span, lines in zip(spans, samples, strict=True):
        for line in lines:
            if not any(d is line or _neighbors(line, d) for d in used):
                continue
            if line.consistent < 0.78 or not any(_neighbors(line, b) for b in lines):
                continue
            changed = _restore(source, depth, protected, output, support, line, None, span)
            decisions.append(Decision(line, None, changed))
    return output, support, decisions
