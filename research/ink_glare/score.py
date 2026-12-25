"""Счёт восстановления по парам: python research/ink_glare/score.py dev|holdout ВАРИАНТ...

Истина — слова чистой копии, которые tesseract прочёл уверенно и которые лежат в хорошо совмещённых плитках.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing as mp
from pathlib import Path
import re
import sys
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ink_glare.align import QUALITY_TILE
from ink_glare.detect import TILE, glare_tiles, ink_depth, picture_mask, sheet_mask
from ink_glare.restore import restore
from ocr_utils_2._review import init_worker
from ocr_utils_2.spread_defects.tesseract import tesseract_tsv

PAIRS = Path("/mnt/hotstore/scan_processing/ink_glare/pairs")
MIN_CONF = 85
MIN_QUALITY = 0.8
# Слово «в блике», если в его плитке столько светлых середин.
IN_GLARE = 0.2

Word = tuple[str, float, int, int, int, int]


def read_words(image: Any, cache: Path | None = None) -> list[Word]:
    """Слова tesseract: текст, уверенность, рамка."""
    if cache is not None and cache.exists():
        return [tuple(w) for w in json.loads(cache.read_text())]
    words: list[Word] = []
    for line in tesseract_tsv(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), psm=3):
        cell = line.split("\t")
        if len(cell) == 12 and cell[0] == "5":
            text = re.sub(r"[^а-яa-z0-9]", "", cell[11].lower().replace("ё", "е"))  # noqa: RUF001
            x, y, w, h = (int(v) for v in cell[6:10])
            words.append((text, float(cell[10]), x, y, w, h))
    if cache is not None:
        cache.write_text(json.dumps(words, ensure_ascii=False))
    return words


def _reads(truth: Word, words: list[Word]) -> bool:
    """Прочитано ли слово: его центр внутри рамки слова с тем же текстом."""
    cx, cy = truth[2] + truth[4] / 2, truth[3] + truth[5] / 2
    return any(w[0] == truth[0] and w[2] <= cx <= w[2] + w[4] and w[3] - 8 <= cy <= w[3] + w[5] + 8 for w in words)


def _shaken(image: Any, quality: int) -> Any:
    """Пересжатый JPEG: незаметная глазу правка, от которой чтение tesseract уже плавает."""
    return cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR)


def _readings(image: Any, name: Path | None = None) -> list[list[Word]]:
    """Три чтения одной страницы: как есть и после двух пересжатий."""
    caches = [None if name is None else name.with_name(f"{name.name}_{k}.json") for k in range(3)]
    images = [image, _shaken(image, 92), _shaken(image, 85)]
    return [read_words(v, c) for v, c in zip(images, caches, strict=True)]


def _counters(image: Any, box: Any) -> int:
    """Число просветов букв в слове на уровне половины глубины."""
    grey = cv2.cvtColor(image[box], cv2.COLOR_BGR2GRAY)
    if grey.size == 0:
        return 0
    ink = (grey < 0.55 * np.percentile(grey, 95)).astype(np.uint8)
    contours, tree = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    return sum(tree[0][k][3] >= 0 and cv2.contourArea(c) >= 12 for k, c in enumerate(contours)) if len(contours) else 0


def make(key: str, variant: str, glare: Any) -> Any:
    """Картинка варианта; ``noise`` — контроль измерителя, ``net`` берёт готовое предсказание сети."""
    if variant == "noise":
        return _shaken(glare, 80)
    predicted = None
    if variant == "net":
        saved = cv2.imread(str(PAIRS / f"{key}_net.png"), cv2.IMREAD_GRAYSCALE)
        if saved is None:
            raise FileNotFoundError(f"нет предсказания сети для {key}: сначала net.py apply")
        predicted = saved.astype(np.float32) / 255
    if variant == "mimo":
        saved = cv2.imread(str(PAIRS / f"{key}_mimo.png"))
        if saved is None:
            raise FileNotFoundError(f"нет ответа MIMO для {key}")
        predicted = ink_depth(saved)[0]
    return restore(glare, variant, predicted)[0]


def one(job: tuple[str, str]) -> dict[str, Any]:
    """Счёт одной страницы одним вариантом."""
    key, variant = job
    glare = cv2.imread(str(PAIRS / f"{key}_glare.png"))
    clean = cv2.imread(str(PAIRS / f"{key}_clean.png"))
    quality = np.load(PAIRS / f"{key}_quality.npy")
    first, *others = _readings(clean, PAIRS / f"{key}_clean")
    truth = [w for w in first if all(_reads(w, o) for o in others)]
    before = _readings(glare, PAIRS / f"{key}_glare")
    image = make(key, variant, glare)
    after = _readings(image)
    depth, paper = ink_depth(glare)
    pale = np.nan_to_num(glare_tiles(depth, sheet_mask(glare, paper) & ~picture_mask(glare, depth)).pale)
    names = ("words", "shaky", "lost", "lost_after", "broken", "counters", "closed")
    row: dict[str, Any] = {"key": key, "variant": variant, **dict.fromkeys(names, 0)}
    for word in truth:
        if len(word[0]) < 3 or word[1] < MIN_CONF:
            continue
        cy, cx = word[3] + word[5] // 2, word[2] + word[4] // 2
        q = min(cy // QUALITY_TILE, quality.shape[0] - 1), min(cx // QUALITY_TILE, quality.shape[1] - 1)
        t = min(cy // TILE, pale.shape[0] - 1), min(cx // TILE, pale.shape[1] - 1)
        if quality[q] < MIN_QUALITY or pale[t] < IN_GLARE:
            continue
        # Считаем только устойчивое: слово читается (или не читается) во всех трёх чтениях.
        votes_before, votes_after = (sum(_reads(word, r) for r in v) for v in (before, after))
        row["words"] += 1
        if votes_before in (1, 2):
            row["shaky"] += 1
            continue
        ok_before, ok_after = votes_before == 3, votes_after >= 2
        row["lost"] += not ok_before
        row["lost_after"] += not ok_after
        row["broken"] += ok_before and not ok_after
        box = np.s_[max(word[3] - 4, 0) : word[3] + word[5] + 4, max(word[2] - 4, 0) : word[2] + word[4] + 4]
        real = _counters(clean, box)
        row["counters"] += real
        row["closed"] += max(real - _counters(image, box), 0)
    return row


# Здесь бликует сама «чистая» копия, сильнее исправляемой страницы: истиной она быть не может.
SWAPPED = {"09_0518", "11_0784", "11_0794", "11_0821", "11_0827"}


def pair_keys(part: str) -> list[str]:
    """Годные пары: ``dev`` — ХиП 1990/09, ``holdout`` — 10 и 11."""
    months = {"dev": ("09",), "holdout": ("10", "11")}[part]
    with (PAIRS / "pairs.csv").open() as fh:
        keys = [r["key"] for r in csv.DictReader(fh) if r["clean_frame"] and r["key"][:2] in months]
    return [k for k in keys if k not in SWAPPED]


def main(part: str, variants: list[str]) -> None:
    """Печатает сводку и пишет строки по страницам."""
    keys = pair_keys(part)
    context = mp.get_context("forkserver")
    with ProcessPoolExecutor(14, mp_context=context, initializer=init_worker) as pool:
        rows = list(pool.map(one, [(k, v) for k in keys for v in variants]))
    with (PAIRS.parent / f"score_{part}_{'_'.join(variants)}.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for variant in variants:
        s = {k: sum(r[k] for r in rows if r["variant"] == variant) for k in list(rows[0])[2:]}
        print(
            f"{variant:8} слов {s['words']} (шатких {s['shaky']}), потеряно {s['lost']} → {s['lost_after']} "
            f"({1 - s['lost_after'] / max(s['lost'], 1):.0%}), испорчено {s['broken']} "
            f"({s['broken'] / max(s['words'] - s['shaky'] - s['lost'], 1):.2%}), "
            f"просветов закрыто {s['closed']} из {s['counters']}"
        )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
