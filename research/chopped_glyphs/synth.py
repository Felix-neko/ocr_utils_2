"""Синтетика с истиной: python research/chopped_glyphs/synth.py dev|holdout

На чистые кадры ЭКО 1971/06 кладётся выпадение краски, снятое с настоящих изрубленных мест других кадров, затем
работает обычный ``zones5``. Истина — тот же кадр без выпадения. Кадры и маски настройки и проверки не пересекаются.
"""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ink_glare.detect import ink_depth

from chopped_glyphs.common import EKO, EKO_DONE, OUT, TORCH, Array, read, safe_output, write_png
from chopped_glyphs.find import SCORE, find_words

# Чистые кадры и кадры, с которых сняты маски.
FRAMES = {
    "dev": ("IMG_0626", "IMG_0641", "IMG_0676", "IMG_0637"),
    "holdout": ("IMG_0627", "IMG_0638", "IMG_0645", "IMG_0654", "IMG_0704", "IMG_0720"),
}
SOURCES = {
    "dev": ("IMG_0661", "IMG_0663", "IMG_0722"),
    "holdout": ("IMG_0678", "IMG_0660", "IMG_0657", "IMG_0698", "IMG_0730", "IMG_0721"),
}
# Половины окна маски, px, и сколько масок на кадр.
HALF, PER_FRAME = (115, 230), 8
# Глубина чистой краски после размытия снимка.
FULL = 0.85


def dropout(before: Array, center: tuple[int, int]) -> Array:
    """Доля краски, уцелевшая в окне вокруг ``center`` (строка, столбец)."""
    y, x = center
    box = np.s_[y - HALF[0] : y + HALF[0], x - HALF[1] : x + HALF[1]]
    depth = ink_depth(before[max(y - 250, 0) : y + 250, max(x - 400, 0) : x + 400])[0]
    top, left = max(y - 250, 0), max(x - 400, 0)
    part = depth[box[0].start - top : box[0].stop - top, box[1].start - left : box[1].stop - left]
    trace = (part > 0.12).astype(np.uint8)
    # Буква, какой она была: след, сомкнутый через разрывы; просветы букв при этом частично закрываются.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(trace, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    )
    keep = np.zeros(count, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] > 120
    left_over = np.clip(cv2.dilate(part, np.ones((3, 3), np.uint8)) / FULL, 0, 1)
    # Вне букв доля неизвестна, берётся с ближайшей буквы.
    nearest = ndimage.distance_transform_edt(~keep[labels], return_distances=False, return_indices=True)
    return np.asarray(left_over[tuple(nearest)], np.float32)


def masks(part: str) -> list[Array]:
    """Маски выпадения с самых изрубленных слов кадров-источников."""
    found = []
    for name in SOURCES[part]:
        before = read(EKO / f"{name}.jpg")
        done = read(EKO_DONE / f"{name}.jpg")
        words = find_words(before, done)[0]
        good = sorted((w for w in words if w.score >= SCORE and w.box[2] > 60), key=lambda w: -w.score)
        for word in good[:12]:
            x, y, w, h = word.box
            center = (y + h // 2, x + w // 2)
            if HALF[0] < center[0] < before.shape[0] - HALF[0] and HALF[1] < center[1] < before.shape[1] - HALF[1]:
                box = np.s_[y : y + h, x : x + w]
                # Правка здесь не работала — значит, блика нет, а краска выпала по другой причине.
                if np.mean((before[box] != done[box]).any(2)) < 0.3:
                    continue
                field = dropout(before, center)
                # Штамп, сгиб или пятно, где краска цела, маской не служат.
                if np.mean(field < 0.5) > 0.15:
                    found.append(field)
    if not found:
        raise RuntimeError(f"не нашлось масок выпадения: {part}")
    return found


def damaged(clean: Array, fields: list[Array], seed: int, spots: list[tuple[int, int]]) -> Array:
    """Кадр с выпадением краски в ``spots``."""
    rng = np.random.default_rng(seed)
    kept = np.ones(clean.shape[:2], np.float32)
    edge_y = np.clip((HALF[0] - np.abs(np.arange(-HALF[0], HALF[0]) + 0.5)) / 30, 0, 1)
    edge_x = np.clip((HALF[1] - np.abs(np.arange(-HALF[1], HALF[1]) + 0.5)) / 60, 0, 1)
    window = np.outer(edge_y, edge_x).astype(np.float32)
    for y, x in spots:
        field = fields[int(rng.integers(len(fields)))][:: int(rng.choice([1, -1])), :: int(rng.choice([1, -1]))]
        box = np.s_[y - HALF[0] : y + HALF[0], x - HALF[1] : x + HALF[1]]
        kept[box] = np.minimum(kept[box], 1 - window * (1 - field))
    paper = ink_depth(clean)[1]
    near = clean / np.maximum(paper, 1)[..., None]
    # Блик добавляет краске цвет лампы: синий канал светлеет сильнее.
    left = np.stack([kept * (0.8 + 0.2 * kept), kept, kept], axis=2)
    # Бумагу не трогаем: доля известна только для букв.
    ink = np.clip((ink_depth(clean)[0] - 0.08) / 0.17, 0, 1)[..., None]
    left = 1 - (1 - left) * ink
    out = clean + (1 - left) * np.clip(1 - near, 0, 1) * paper[..., None]
    return np.asarray(np.clip(np.where(kept[..., None] < 1, out, clean), 0, 255).round(), np.uint8)


def spots_on(clean: Array, done: Array, seed: int) -> list[tuple[int, int]]:
    """Места под маски: случайные целые длинные слова, не ближе окна друг к другу."""
    words = [w for w in find_words(clean, done)[0] if w.score < 0.1 and w.box[2] > 90]
    rng = np.random.default_rng(seed)
    chosen: list[tuple[int, int]] = []
    for index in rng.permutation(len(words)):
        x, y, w, h = words[index].box
        place = (y + h // 2, x + w // 2)
        inside = HALF[0] < place[0] < clean.shape[0] - HALF[0] and HALF[1] < place[1] < clean.shape[1] - HALF[1]
        if inside and all(abs(place[0] - a) > 2 * HALF[0] or abs(place[1] - b) > 2 * HALF[1] for a, b in chosen):
            chosen.append(place)
        if len(chosen) == PER_FRAME:
            break
    return chosen


def main(part: str) -> None:
    """Пишет ``*_before.png``, ``*_after.png``, ``*_truth.png`` для каждого кадра части."""
    from ink_glare.restore_fast import keep_heap

    sys.path.append(TORCH)
    keep_heap()
    from ink_glare.restore_cuda import restore_cuda

    out = safe_output(OUT / f"synth_{part}")
    fields = masks(part)
    print(f"масок {len(fields)}")
    for index, name in enumerate(FRAMES[part]):
        clean, done = read(EKO / f"{name}.jpg"), read(EKO_DONE / f"{name}.jpg")
        seed = 1226 + index + (100 if part == "holdout" else 0)
        spots = spots_on(clean, done, seed)
        before = damaged(clean, fields, seed, spots)
        after = restore_cuda(before)[0]
        for kind, image in (("before", before), ("after", after), ("truth", done)):
            write_png(out / f"{name}_{kind}.png", image)
        np.save(out / f"{name}_spots.npy", np.array(spots))
        print(name, "мест", len(spots))


if __name__ == "__main__":
    main(sys.argv[1])
