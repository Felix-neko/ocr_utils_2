"""Сравнение с известной цветной печатью и проба без ложной маски кожи."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

from chopped_glyphs.common import safe_output, write_png
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ink_glare import color_ink as ci
from ink_glare import restore_fast as rf
from ink_glare.detect import Array
from ink_glare.review_data import save
from ocr_utils_2._review import init_worker


def delta_e(lab1: Array, lab2: Array) -> Array:
    """CIEDE2000 для массивов N × 3 в единицах Lab, kL=kC=kH=1."""
    l1, a1, b1 = np.asarray(lab1, dtype=float).T
    l2, a2, b2 = np.asarray(lab2, dtype=float).T

    def factor(value: Array) -> Array:
        return np.sqrt(value**7 / (value**7 + 25**7))

    c = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    g = 0.5 * (1 - factor(c))
    a1, a2 = a1 * (1 + g), a2 * (1 + g)
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    h1, h2 = np.degrees(np.arctan2(b1, a1)) % 360, np.degrees(np.arctan2(b2, a2)) % 360
    none = c1 * c2 == 0
    diff = h2 - h1
    dh = np.where(none, 0, np.where(abs(diff) > 180, diff - np.sign(diff) * 360, diff))
    hue = h1 + h2
    h = np.where(none, hue, np.where(abs(diff) > 180, hue + np.where(hue < 360, 360, -360), hue) / 2)
    c = (c1 + c2) / 2

    def cos(v: Array) -> Array:
        return np.cos(np.radians(v))

    t = 1 - 0.17 * cos(h - 30) + 0.24 * cos(2 * h) + 0.32 * cos(3 * h + 6) - 0.2 * cos(4 * h - 63)
    dl = ((l1 + l2) / 2 - 50) ** 2
    light = (l2 - l1) / (1 + 0.015 * dl / np.sqrt(20 + dl))
    chroma = (c2 - c1) / (1 + 0.045 * c)
    angle = 2 * np.sqrt(c1 * c2) * np.sin(np.radians(dh / 2)) / (1 + 0.015 * c * t)
    cross = -2 * factor(c) * np.sin(np.radians(60 * np.exp(-(((h - 275) / 25) ** 2))))
    return np.sqrt(light**2 + chroma**2 + angle**2 + cross * angle * chroma)


def variants(src: Array, base: Array | None = None, source: Path | None = None) -> tuple[dict[str, Array], Array]:
    """Маска без ложной защиты только для контроля. Рабочие варианты не меняют общую маску."""
    blocks = ci.paragraphs(src, source)
    if base is None:
        base = rf.restore_fast(src)[0]
    skin = rf.finger_mask(src)
    for block in blocks:
        skin[block.rect][cv2.dilate(block.letters.astype("uint8"), np.ones((29, 29), np.uint8)) > 0] = False
    with patch.object(rf, "finger_mask", return_value=skin):
        lifted = rf.restore_fast(src)[0]
    result = {"input": src, "zones5": base, "mask": lifted}
    for method in ci.METHODS:
        out, support = ci.apply(src, base, blocks, method)
        if not np.array_equal(out[~support], base[~support]):
            raise ValueError("Правка вне цветного текста")
        result[method] = out
    return result, support


def artificial() -> tuple[Array, Array, Array]:
    """Разные насыщенности красной, синей и зелёной краски, чистые промежутки между абзацами."""
    page = Image.new("RGB", (1620, 1720), (246, 247, 241))
    draw = ImageDraw.Draw(page)
    for index, color in enumerate([(102, 31, 45), (34, 54, 143), (40, 120, 54), (156, 76, 45)]):
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 48 if index % 2 else 52)
        for j in range(4):
            draw.text((120, 100 + index * 400 + 79 * j), "строки цветной печати, проверка 0289", font=font, fill=color)
    clean = cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR)
    ink = clean.min(2) < 155
    dist = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.indices(dist.shape)
    alpha = np.clip((dist - 1.6) / 1.5, 0, 1) * (0.67 + 0.11 * np.sin(x * 0.021 + y * 0.005))
    # Часть абзаца без блика оставляем для оценки вмешательства в целые буквы.
    alpha[:, 1150:] = 0
    bad = np.uint8(np.rint(clean + (np.array([241, 247, 246]) - clean) * alpha[:, :, None]))
    ridge = (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)) - 0.01) & (dist >= 3) & (alpha > 0)
    return clean, bad, ridge


def topology(clean: Array, after: Array) -> tuple[int, int, int]:
    """Сколько прежде раздельных букв слились или потеряли внутренний просвет."""
    ink = clean.min(2) < 155
    restored = after.min(2) < 155
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype("uint8"))
    _, ids = cv2.connectedComponents(restored.astype("uint8"))
    owners: dict[int, list[int]] = {}
    filled = set()
    count = 0
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < 80:
            continue
        count += 1
        rect = np.s_[y : y + h, x : x + w]
        component = labels[rect] == i
        for found in np.unique(ids[rect][component]):
            if found:
                owners.setdefault(int(found), []).append(i)
        holes = cv2.connectedComponentsWithStats(np.pad((~component).astype("uint8"), 1, constant_values=1))
        for j in range(2, holes[0]):
            if holes[2][j, 4] >= 6 and restored[rect][holes[1][1:-1, 1:-1] == j].all():
                filled.add(i)
    merged = {i for members in owners.values() if len(members) > 1 for i in members}
    return count, len(merged), len(filled)


def photo(page: Array) -> Array:
    """Дополнительная проба с неравномерным светом, небольшим расфокусом и JPEG."""
    y, x = np.indices(page.shape[:2], dtype=np.float32)
    exposure = 0.96 + 0.05 * np.cos(x / 190 + y / 410)
    scaled = cv2.GaussianBlur(page * exposure[:, :, None], (5, 5), 0.65)
    ok, data = cv2.imencode(".jpg", np.uint8(np.clip(np.rint(scaled), 0, 255)), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Ошибка пересжатия образца")
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def synthetic(out: Path, *, jpeg: bool = False) -> None:
    """Оценка на тех же точках для всех методов, до какого-либо пересжатия."""
    init_worker()
    out = safe_output(out)
    clean, bad, ridge = artificial()
    if jpeg:
        clean, bad = photo(clean), photo(bad)

    def lab(im: Array) -> Array:
        return cv2.cvtColor(im[ridge].reshape(-1, 1, 3).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)[:, 0]

    reference = lab(clean)
    versions, _ = variants(bad)
    stats = {}
    for name, pic in versions.items():
        delta = delta_e(reference, lab(pic))
        missing = (1 - pic[ridge].mean(1) / 245) < 0.5 * (1 - clean[ridge].mean(1) / 245)
        count, merged, filled = topology(clean, pic)
        stats[name] = dict(
            axis=len(delta),
            missing=int(missing.sum()),
            de00=round(float(np.median(delta)), 3),
            p95=round(float(np.percentile(delta, 95)), 3),
            letters=count,
            merged=merged,
            filled=filled,
            clean_changes=int(np.any(pic[:, 1150:] != bad[:, 1150:], axis=2).sum()),
        )
    save(out / "synthetic.json", stats)
    write_png(
        out / "synthetic.png",
        np.vstack(
            [np.hstack([p[y : y + 72, 140:415] for p in (clean, *versions.values())]) for y in range(100, 1600, 400)]
        ),
    )
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jpeg", action="store_true", help="Дополнительная проба, JPEG и неравномерный свет")
    args = parser.parse_args()
    synthetic(args.out, jpeg=args.jpeg)
