"""Экспериментальная цветная печать. Все образцы берутся до коррекции внутри одного блока."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ink_glare import pale_ink, raster
from ink_glare.color_bridges import hairlines
from ink_glare.detect import Array, fold_line
from ocr_utils_2.library_marks import erase_pieces
from ocr_utils_2.library_marks.refine import pieces_mask
from ocr_utils_2.spread_defects.gutter import find_fold
from ocr_utils_2.spread_marks import pages_to_process

METHODS = ("edges", "mean")


def version(method: str | None) -> str:
    """Не переиспользовать кадры и решения по просвечиванию от прежнего цветного режима."""
    return f"{method}-pale-v1" if method else "zones5"


@dataclass(frozen=True)
class InkRegion:
    """Маска краски и положение её левого верхнего угла на снимке."""

    x: int
    y: int
    letters: Array

    @property
    def rect(self) -> tuple[slice, slice]:
        h, w = self.letters.shape
        return slice(self.y, self.y + h), slice(self.x, self.x + w)


@dataclass(frozen=True)
class Paragraph(InkRegion):
    """Маска букв, высота строчных и отдельно защищаемые знаки препинания."""

    size: float
    punctuation: tuple[InkRegion, ...] = ()
    protection: tuple[InkRegion, ...] = ()

    def protected_inside(self) -> Array:
        """Пересечение широкой защиты со старой рамкой блока с точностью до пикселя."""
        protected = np.zeros(self.letters.shape, bool)
        for region in self.protection:
            y0, x0 = max(self.y, region.y), max(self.x, region.x)
            y1 = min(self.rect[0].stop, region.rect[0].stop)
            x1 = min(self.rect[1].stop, region.rect[1].stop)
            if y1 > y0 and x1 > x0:
                protected[y0 - self.y : y1 - self.y, x0 - self.x : x1 - self.x] |= region.letters[
                    y0 - region.y : y1 - region.y, x0 - region.x : x1 - region.x
                ]
        return protected


def _protect_line(
    src: Array, labels: Array, stats: Array, centers: Array, line: Array, candidates: Array, chosen: Array
) -> InkRegion | None:
    """Вернуть в защиту оторванные части бледной строки, не включая их в образцы краски."""
    x, y, w, h, area = stats.T
    cx, cy = centers.T
    size = float(np.median(h[line]))
    tall = line[h[line] > 0.72 * size]
    # На обычном наборе возврат мелких частей из оригинала может отменить
    # уже исправленный блик. Ищем строку, распавшуюся на узкие высокие штрихи.
    if len(tall) < 5 or np.mean(w[tall] < 0.60 * size) < 0.60 or np.ptp(cx[tall]) < size:
        return None
    slope, intercept = np.polyfit(cx[tall], cy[tall], 1)
    if abs(slope) > 0.21:
        return None
    xmin = x[line].min() - size
    xmax = (x[line] + w[line]).max() + size
    near = candidates & (cx > xmin) & (cx < xmax) & (abs(cy - slope * cx - intercept) < 0.85 * size)
    near &= (area >= 6) & (h < 1.15 * size) & (w < 0.65 * size)
    ids = np.r_[line, np.flatnonzero(near)]
    radius = round(size * 0.30)
    left = max(0, int(x[ids].min()) - radius)
    top = max(0, int(y[ids].min()) - radius)
    rect = np.s_[top : (y[ids] + h[ids]).max() + radius, left : (x[ids] + w[ids]).max() + radius]
    local = labels[rect]
    patch = src[rect]
    sample = patch[np.isin(local, tall)]
    if np.median(sample) < 135:
        return None
    # При JPEG цвет маленькой детали размыт по блоку. Сравниваем и
    # каналы с самым большим различием, и направление цвета целиком.
    color = np.mean(sample, axis=0)
    light, dark = color.argmax(), color.argmin()
    hue = color - color.mean()
    hue /= max(np.linalg.norm(hue), 1)
    accepted = list(line)
    for tag in np.flatnonzero(near):
        a, b = x[tag] - left, y[tag] - top
        cut = np.s_[b : b + h[tag], a : a + w[tag]]
        pixels = patch[cut][local[cut] == tag]
        tone = pixels.mean(0)
        if tone.mean() < 100:
            continue
        # У крохотной засечки на одной вертикали с опорным штрихом
        # оттенок бывает почти потерян. Оставляем её без усиления.
        serif = (
            max(w[tag], h[tag]) < 0.25 * size
            and abs(cy[tag] - slope * cx[tag] - intercept) > 0.35 * size
            and np.min(abs(cx[tall] - cx[tag])) < 0.35 * size
            and np.ptp(tone) < 10
        )
        aligned = (tone - tone.mean()) @ hue >= 0.50 * np.linalg.norm(tone - tone.mean())
        if not serif and (tone[light] - tone[dark] < 2 or not aligned):
            continue
        accepted.append(tag)
    # Не оставляем на бумаге серые ореолы от монохромной кривой.
    # Вокруг чужой краски не отменяем обработку даже на границе сглаживания.
    parts = np.isin(local, accepted)
    nearby = cv2.dilate(
        parts.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    )
    foreign_ink = (local > 0) & ~parts & ~chosen[local]
    foreign = cv2.dilate(foreign_ink.astype(np.uint8), np.ones((2 * radius + 1, 7), np.uint8))
    return InkRegion(left, top, parts | ((nearby > 0) & (foreign == 0)))


def colored_core(pixels: Array) -> bool:
    """Проверить, остаётся ли цвет в плотной краске, а не только в засвеченных частях."""
    intensity = pixels.mean(1)
    dark = pixels[intensity <= np.percentile(intensity, 20)]
    pigment = np.median(dark, axis=0)
    if pigment.argmax() == 0:
        # У чёрных букв с холодным ореолом тёмные кончики почти нейтральны.
        # На тестовых синих абзацах ЭКО даже у этих точек заметен синий канал.
        floor = 36 if pigment[0] - pigment[1] > 47 else 52
        return bool(np.ptp(pigment) >= 51 and np.percentile(pixels[:, 0], 5) >= floor)
    return bool(np.ptp(pigment) >= 14)


def _exclusion(path: Path, labels: Array) -> Array | None:
    """Перевести Pieces из видимых координат обратно в кадр."""
    pieces = erase_pieces(path)
    if not pieces:
        return None
    with Image.open(path) as source:
        orientation = source.getexif().get(274, 1)
    undo = {
        2: Image.Transpose.FLIP_LEFT_RIGHT,
        3: Image.Transpose.ROTATE_180,
        4: Image.Transpose.FLIP_TOP_BOTTOM,
        5: Image.Transpose.TRANSPOSE,
        6: Image.Transpose.ROTATE_90,
        7: Image.Transpose.TRANSVERSE,
        8: Image.Transpose.ROTATE_270,
    }.get(orientation)
    h, w = labels.shape
    mask = pieces_mask(pieces, (h, w) if orientation in (5, 6, 7, 8) else (w, h))
    if undo is not None:
        mask = np.asarray(Image.fromarray(mask).transpose(undo))
    # Область замены шире самих букв на два пикселя.
    near = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8))
    return near > 0


def ignored_labels(path: Path, labels: Array) -> Array:
    """Метки под библиотечными пометами с запасом на сглаживание."""
    near = _exclusion(path, labels)
    if near is None:
        return np.empty(0, dtype=np.int32)
    return np.unique(labels[near])


def paragraphs(bgr: Array, source: Path | None = None) -> list[Paragraph]:
    """Выделить строки близкого тона до того, как защита пальцев объединит красные буквы."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    paper = cv2.dilate(gray, np.ones((25, 25), np.uint8))
    # Не использовать оттенок краски для определения ширины бледной части штриха.
    contrast = cv2.subtract(paper, gray)
    shadow = cv2.erode(paper, np.ones((25, 25), np.uint8)) < 245
    ink = (contrast > 29) & (~shadow | (contrast > 36)) & (paper > 167)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    x, y, w, h, area = stats.T
    valid = (h >= 12) & (h < 108) & (w >= 3) & (w < 4 * h) & (area > 0.075 * w * h) & (area < 0.9 * w * h) & (area > 36)
    valid[0] = False
    # Направление цвета на плотной краске. Отсекаем синюю кайму чёрных штрихов.
    small_part = (area >= 6) & (h < 48) & (w < 64)
    allowed = np.ones(len(stats), dtype=bool)
    allowed[0] = False
    excluded = _exclusion(source, labels) if source is not None else None
    if excluded is not None:
        discard = np.unique(labels[excluded])
        valid[discard] = False
        small_part[discard] = False
        allowed[discard] = False
    if valid.sum() < 5:
        return []
    core = (valid | small_part)[labels] & (gray < 166)
    ls = labels[core]
    pixels = bgr[core]
    counts = np.bincount(ls, minlength=len(stats))
    means = np.column_stack([np.bincount(ls, p, minlength=len(stats)) for p in pixels.T]) / np.maximum(
        counts[:, None], 1
    )
    chroma = means - means.mean(1, keepdims=True)
    spread = np.ptp(means, axis=1)
    color = (spread >= 17) & (counts > 0.12 * area) & valid
    color &= (means[:, 0] != means.max(1)) | (spread >= 34)
    if color.sum() < 5:
        return []
    direction = chroma / np.maximum(np.linalg.norm(chroma, axis=1, keepdims=True), 1)
    # Группируем вдоль строки. Не переносим пигмент через смену цвета в одной строке.
    cx, cy = centers.T
    # Через узкий сгиб межсловный пробел бывает уже, чем промежуток вокруг тире.
    side = np.zeros(len(stats), dtype=bool)
    if source and gray.shape[1] > gray.shape[0] and pages_to_process(source) != ["whole"]:
        line, _ = find_fold(gray)
        side = cx > np.polyval(line, cy)
    # Соседство проверяем по паре букв. У наклонной строки её концы могут
    # различаться по высоте больше чем на букву.
    order = np.flatnonzero((spread >= 12) & (counts > 0.1 * area) & valid)
    order = order[np.argsort(cx[order])]
    parent = {int(i): int(i) for i in order}

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    xx = cx[order]
    for j, i in enumerate(order):
        right = order[j + 1 : np.searchsorted(xx, xx[j] + 5 * h[i])]
        if not len(right):
            continue
        compatible = (
            (abs(cy[right] - cy[i]) < 0.52 * np.minimum(h[i], h[right]))
            & (h[right] > 0.57 * h[i])
            & (h[right] < 1.75 * h[i])
        )
        gap = x[right] - x[i] - w[i]
        step = np.minimum(h[i], h[right])
        compatible &= (side[right] == side[i]) & (direction[right] @ direction[i] > 0.88) & (gap < 3.5 * step)
        for n in np.flatnonzero(compatible & (gap >= 2 * step)):
            # Не объединять колонки через пустое поле. Длинное тире обычно уже
            # порога высоты буквы и не попадает в цепочку само.
            row = int((cy[right[n]] + cy[i]) / 2)
            half = max(1, int(step[n] * 0.24))
            between = ink[row - half : row + half, x[i] + w[i] : x[right[n]]]
            compatible[n] = between.any(axis=0).sum() > step[n]
        for neighbor in right[compatible]:
            parent[root(int(neighbor))] = root(int(i))
    clusters: dict[int, list[int]] = {}
    for i in order:
        clusters.setdefault(root(int(i)), []).append(int(i))
    lines = []
    for members in clusters.values():
        if len(members) < 3:
            continue
        line = np.array(members)
        size = np.median(h[line])
        length = (x[line] + w[line]).max() - x[line].min()
        if length < 2 * size or np.median(area[line] / (w[line] * h[line])) > 0.77:
            continue
        # Отдельные группы элементов рисунка и косые печати тоже бывают цветными.
        if np.ptp(cx[line]) < size:
            continue
        fit = np.polyfit(cx[line], cy[line], 1)
        scatter = np.std(cy[line] - np.polyval(fit, cx[line]))
        if abs(fit[0]) > 0.21 or scatter > 0.30 * size:
            continue
        lines.append(line)
    groups: list[list[Array]] = []
    for line in sorted(lines, key=lambda v: cy[v].mean()):
        for block in reversed(groups):
            prev = block[-1]
            size = np.median(h[prev])
            advance = cy[line].mean() - cy[prev].mean()
            overlap = min((x[line] + w[line]).max(), (x[prev] + w[prev]).max()) - max(x[line].min(), x[prev].min())
            if not (
                0.97 * size < advance < 2.95 * size
                and overlap > size
                and 0.75 * size < np.median(h[line]) < 1.32 * size
            ):
                continue
            if side[prev[0]] == side[line[0]] and (
                direction[prev].mean(0) @ direction[line].mean(0) > 0.87
                and abs(x[line].min() - x[prev].min()) < 3 * size
            ):
                block.append(line)
                break
        else:
            groups.append([line])
    result = []
    for block in groups:
        parts = np.concatenate(block)
        size = float(np.median(h[parts]))
        # Несколько случайных троек на рисунке ещё не образуют текстовый блок.
        if max(map(len, block)) < 6 or np.mean(color[parts]) < 0.55:
            continue
        # Дужки, точки и мелкие кусочки того же пигмента около строки.
        # Без них над цветной буквой может остаться отдельно зачернённая кратка.
        extra = np.flatnonzero(
            small_part & (h < 0.6 * size) & (spread >= 14) & (direction @ direction[parts].mean(0) > 0.87)
        )
        if len(extra):
            nearby = []
            for tag in extra:
                between = (x[parts] - size * 0.3 < cx[tag]) & (cx[tag] < x[parts] + w[parts] + size * 0.3)
                if side[tag] == side[parts[0]] and np.any(between & (abs(cy[parts] - cy[tag]) < 1.04 * size)):
                    nearby.append(int(tag))
            if nearby:
                parts = np.concatenate([parts, np.array(nearby)])
        x0 = max(0, int(x[parts].min()) - 5)
        x1 = int((x[parts] + w[parts]).max() + 5)
        y0 = max(0, int(y[parts].min()) - 5)
        y1 = int((y[parts] + h[parts]).max() + 5)
        crop = labels[y0:y1, x0:x1]
        chosen = np.zeros(len(stats), bool)
        chosen[parts] = True
        mask = chosen[crop]
        # Светлая бумага в просветах, регулярная строка. У кожи и фотографий нет такого фона.
        blank = gray[y0:y1, x0:x1] > 185
        if blank.mean() < 0.42 or mask.mean() > 0.51:
            continue
        patch = bgr[y0:y1, x0:x1]
        if not colored_core(patch[mask]):
            continue
        # Надпись на цветной плашке может иметь тот же оттенок, что и сама плашка.
        if np.ptp(np.median(patch[blank], axis=0)) > 65:
            continue
        # При разделении букв тень у поля не должна склеивать строки. После разделения
        # можно вернуть слабую сердцевину внутри уже выбранного штриха.
        close = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        surrounded = cv2.blur(mask.astype(np.float32), (5, 5)) > 0.80
        mask |= (close > 0) & surrounded & (contrast[y0:y1, x0:x1] > 12) & (crop == 0)
        # Широкая запятая отстоит от буквы дальше, чем фрагмент штриха. Её цвет
        # нужен только для отбора. Не добавляем её в образцы краски и в форму букв.
        signs = np.flatnonzero(
            small_part
            & ~chosen
            & (h <= 0.78 * size)
            & (w < 0.6 * size)
            & (spread >= 14)
            & (side == side[parts[0]])
            & (direction @ direction[parts].mean(0) > 0.92)
        )
        punctuation = []
        anchors = parts[h[parts] >= 0.8 * size]
        for tag in signs:
            gap = x[tag] - x[anchors] - w[anchors]
            offset = cy[tag] - cy[anchors]
            if not np.any((gap >= 0) & (gap < 0.42 * size) & (offset > 0.1 * size) & (offset < 0.7 * size)):
                continue
            # У отдельной точки или запятой над знаком до верха строки чистая бумага.
            # Фрагмент разрушенной буквы может быть точно такого же размера и цвета.
            top = max(0, int(y[tag] - 0.65 * size))
            above = ink[top : y[tag], x[tag] : x[tag] + w[tag]]
            if above.any():
                continue
            a, b = max(0, int(x[tag]) - 2), max(0, int(y[tag]) - 2)
            local = labels[b : y[tag] + h[tag] + 2, a : x[tag] + w[tag] + 2]
            glyph = (local == tag).astype(np.uint8)
            # Запятая тоже может бликовать. В таком случае сохраняем обработку zones5,
            # иначе вместо восстановленного штриха вернётся бледная сердцевина.
            depth = contrast[b : b + local.shape[0], a : a + local.shape[1]].astype(np.float32) * glyph / 255
            body = cv2.erode(glyph, np.ones((3, 3), np.uint8)) > 0
            if not body.any() or np.any(body & (opposing_depth(depth) - depth > 0.12)):
                continue
            near = cv2.dilate(glyph, np.ones((5, 5), np.uint8)) > 0
            punctuation.append(InkRegion(a, b, near & ((local == tag) | (local == 0))))
        protection = []
        candidates = allowed & ~chosen & (side == side[parts[0]])
        for row_ids in block:
            region = _protect_line(bgr, labels, stats, centers, row_ids, candidates, chosen)
            if region is not None:
                if excluded is not None:
                    region.letters[excluded[region.rect]] = False
                protection.append(region)
        result.append(Paragraph(x0, y0, mask, size, tuple(punctuation), tuple(protection)))
    return result


def opposing_depth(depth: Array) -> Array:
    """Глубина более светлой из двух кромок по четырём направлениям через точку."""
    best = np.zeros_like(depth)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        kernel = np.zeros((9, 9), np.uint8)
        for i in range(1, 5):
            kernel[4 + i * dy, 4 + i * dx] = 1
        first = cv2.dilate(depth, kernel)
        second = cv2.dilate(depth, kernel[::-1, ::-1])
        np.maximum(best, np.minimum(first, second), out=best)
    return best


def estimate(src: Array, block: Paragraph, method: str, mono: Array) -> tuple[Array, Array, Array, bool]:
    """Доля пигмента относительно местной бумаги, защищённая область и восстановленный цвет."""
    mask = block.letters
    paper = cv2.dilate(src, np.ones((23, 23), np.uint8)).astype(np.float32)
    paper = cv2.GaussianBlur(paper, (0, 0), 3)
    ratio = src / np.maximum(paper, 1)
    depth = 1 - ratio.mean(2)
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    inside = distance >= 1.95
    # Внутренние кромки, на которых свет не стёр цвет. Для среднего исключаем полупрозрачную бахрому.
    strong = mask & (depth >= 0.27)
    edge = strong & (distance < 4.2)
    sample = edge if method == "edges" else strong & inside
    support = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if sample.sum() < 90:
        return src, support, np.zeros(3), False
    values = depth[sample]
    # У пересжатой фотографии внутренний край лучше сохраняет насыщенность.
    # Если тени уже провалились в чёрный, расширяем выборку более светлыми пикселями.
    percentile = 95 if len(values) > 650 and np.percentile(values, 95) < 0.90 else 80
    lo = np.percentile(values, percentile if method == "edges" else 10)
    hi = np.percentile(values, 99)
    take = sample & (depth >= lo) & (depth <= hi)
    if take.sum() < 24:
        return src, support, np.zeros(3), False
    pigment = np.median(ratio[take], axis=0) if method == "edges" else ratio[take].mean(axis=0)
    # Слабая сердцевина должна быть окружена штрихом, а не бумагой в естественном просвете.
    ink = np.where(mask, depth, 0)
    peak = cv2.dilate(ink, np.ones((7, 7), np.uint8))
    faded = inside & (peak - depth > 0.15) & (depth < 0.60) & (opposing_depth(ink) - depth > 0.12)
    sure = bool(np.ptp(pigment) > 0.046 and np.mean(pigment) < 0.73)
    if not sure or faded.sum() < max(12, 0.035 * inside.sum()):
        return src, support, pigment, sure
    target = paper * pigment
    # У кромки сохраняем исходное покрытие, за пределы найденной краски не выходим.
    edge_coverage = np.clip((distance - 1.0) / 0.9, 0, 1) * np.clip((peak - depth - 0.05) / 0.12, 0, 1)
    # Если обычный zones5 уже нашёл середину, используем её форму при наличии следа
    # краски в исходнике. Цвет по-прежнему берём только из своего блока до обработки.
    mono_ink = cv2.cvtColor(mono, cv2.COLOR_BGR2GRAY) < 125
    body = cv2.distanceTransform(mono_ink.astype(np.uint8), cv2.DIST_L2, 5)
    core_coverage = np.clip((body - 1.95) / 0.85, 0, 1) * np.clip((depth - 0.09) / 0.13, 0, 1)
    coverage = np.maximum(edge_coverage, core_coverage)
    coverage *= np.clip((1 - pigment.mean() - depth) / 0.09, 0, 1)
    # Один антиалиасный пиксель целого знака не образует область блика.
    local = cv2.boxFilter(faded.astype(np.float32), -1, (15, 15), normalize=False)
    coverage *= np.clip((local - 2) / 4, 0, 1)
    if block.protection:
        protected = block.protected_inside()
        # У концов засечек даже ось толстого штриха может быть бледной.
        # Усиливаем только внутренность уже выделенной краски.
        fill = np.clip((distance - 1) / 0.8, 0, 1) * np.clip((depth - 0.09) / 0.09, 0, 1)
        fine = hairlines(src, mask, protected, block.size)
        extra = np.maximum(fill * protected, fine)
        coverage = np.maximum(coverage, extra * (depth < 1 - pigment.mean()))
        support |= fine > 0
    result = src + (target - src) * coverage[:, :, None]
    return np.uint8(np.clip(np.rint(result), 0, 255)), support, pigment, True


def apply(source: Array, base: Array, blocks: list[Paragraph], method: str) -> tuple[Array, Array]:
    """Наложить результат только в области цветных букв. Возвращает кадр и область замены."""
    if method not in METHODS:
        raise ValueError(f"Неизвестный метод {method}")
    out = base.copy()
    mask = np.zeros(base.shape[:2], bool)
    for block in blocks:
        for sign in (*block.punctuation, *block.protection):
            out[sign.rect][sign.letters] = source[sign.rect][sign.letters]
            mask[sign.rect] |= sign.letters
    for block in blocks:
        rect = block.rect
        fixed, support, _, _ = estimate(source[rect], block, method, base[rect])
        out[rect][support] = fixed[support]
        mask[rect] |= support
    return out, mask


def pale_pass(
    source: Array,
    baseline: Array,
    support: Array,
    path: Path | None,
    guard: raster.Protection,
    blocked: tuple[raster.Box, ...] = (),
) -> tuple[Array, Array, list[pale_ink.Decision]]:
    """Проверить даже строки без тёмных ядер. Вернуть только дополнительную маску в координатах JPEG.

    Строки и образцы в журнале видны после EXIF. Старые цветные буквы могут давать образец,
    но не перекрашиваются. Запреты скрываем и от детектора, и от переноса цвета.
    """
    sides = pages_to_process(path) if path is not None else ["whole"]
    if not sides:
        return baseline, np.zeros_like(support), []
    skip = _exclusion(path, support) if path is not None else None
    if skip is None:
        skip = np.zeros_like(support)
    if guard.mask is not None:
        skip |= guard.mask
    for x, y, w, h in blocked:
        skip[y : y + h, x : x + w] = True
    page, base, old = source, baseline, support
    if path is not None:
        _, (page, base, old, skip) = raster.orient(path, raster.Protection(), page, base, old, skip)
    height, width = page.shape[:2]
    spans = [(0, width)]
    if sides != ["whole"] and (len(sides) == 1 or width > height):
        line = fold_line(page)
        if len(sides) == 1:
            edge = np.polyval(line, np.arange(height))[:, None]
            left = np.arange(width) < edge
            skip = skip | (left if sides == ["right"] else ~left)
        else:
            split = int(np.clip(round(np.polyval(line, height / 2)), 1, width - 1))
            spans = [(0, split), (split, width)]
    visible = raster.Protection(skip if skip.any() else None).hide(page)
    protected = old | skip
    fixed, total, decisions = pale_ink.supplement(visible, base, protected, spans=spans)
    if not decisions:
        return baseline, np.zeros_like(support), []
    extra = total & ~protected
    if path is not None:
        _, (fixed, extra) = raster.orient(path, raster.Protection(), fixed, extra, inverse=True)
    if not fixed.flags.writeable:
        fixed = fixed.copy()
    return fixed, extra, decisions
