"""Ксерокопии вместо страниц: признаки бумаги, тонера и фона по текстовым плиткам каждой полосы разворота.

Что видно на примерах (ВЭ пак-3: 1965/12 «ксера статьи Кронрода», 1968/03 IMG_0066–0067, 1964/12-copy
IMG_0024–0032). Ксерокопия — отдельный лист, вклеенный вместо вырванной страницы. Бумага белее и холоднее
пожелтевшей книжной, без волокна и просвета. Краска (тонер) чернее и жёстче по краю. На плохих копиях фон
серый, неровный, с крапом тонера. Цвет кадра сам по себе ненадёжен: у камеры автобаланс белого. Поэтому
признаки здесь только меряются по полосам, а сравнение с медианой своего выпуска и с соседней полосой
того же кадра делает ранжирование (``relative_features``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import pandas as pd

from ocr_utils_2._review import Array
from ocr_utils_2.spread_defects.motion import TILE, line_share, midtone_share, tile_ink

# Уровень бумаги: максимум в окне (больше межстрочья) и сглаживание, px полного кадра (как в ``exposure``).
PAPER_WINDOW, PAPER_SIGMA = 41, 15
# Пиксель — бумага, если его отражение (доля уровня бумаги) не ниже этого.
PAPER_REFL = 0.93
# Краска — отражение ниже этого.
INK_REFL = 0.55
# Зерно бумаги: СКО остатка после вычитания размытия с этой сигмой, px, только по пикселям бумаги.
GRAIN_SIGMA = 3.0
# Крап: тёмная компонента площадью в этих пределах (px полного кадра, 450 dpi: 2–40 px ≈ 0.08–0.35 мм)
# на расстоянии не меньше ``SPECK_CLEAR`` px от краски букв.
SPECK_MIN, SPECK_MAX, SPECK_CLEAR = 2, 40, 9
# Крап — темнее бумаги хотя бы на эту долю (слабее — зерно и пыль на бумаге оригинала).
SPECK_REFL = 0.75
# Плитка не годится, если прямых длинных линий много (линейки, рамки таблиц, край листа).
MAX_LINES = 0.05
# Минимум текстовых плиток на полосе, чтобы считать сводку.
MIN_TILES = 8
# Ширина зоны у сгиба, которую пропускаем (тень, изгиб листа), px полного кадра.
FOLD_MARGIN = 200
# Край выпуска: столько первых и последних кадров (обложки, реклама, вклейки) не входят в опорные медианы.
EDGE_FRAMES = 6

SIDES = ("L", "R")
# Признаки плитки (и полосы — медианы по плиткам).
FEATURES = ("paper_l", "paper_a", "paper_b", "grain", "speck", "ink_refl", "midtone", "unevenness")


@dataclass(frozen=True)
class CopyTiles:
    """Сетка признаков «ксерокопии» по плиткам ``TILE`` кадра.

    Attributes:
        text: bool[gy, gx] — текстовая плитка (``motion.tile_ink``, без линеек и рамок).
        paper_l, paper_a, paper_b: float32[gy, gx] — среднее L*, a*, b* (OpenCV Lab, a/b со сдвигом −128)
            по пикселям бумаги.
        grain: float32[gy, gx] — СКО высокочастотного остатка по пикселям бумаги, уровни 0..255.
        speck: float32[gy, gx] — число отдельных тёмных пятнышек на 1000 пикселей бумаги.
        ink_refl: float32[gy, gx] — медиана отражения пикселей краски (0 — чёрная, 1 — как бумага).
        midtone: float32[gy, gx] — доля полутонов среди краски (``motion.midtone_share``).
        unevenness: float32[gy, gx] — размах уровня бумаги в плитке (p95 − p5) к его медиане.
    """

    text: Array
    paper_l: Array
    paper_a: Array
    paper_b: Array
    grain: Array
    speck: Array
    ink_refl: Array
    midtone: Array
    unevenness: Array


def speck_mask(ink: Array, dark: Array) -> Array:
    """Крап: мелкие тёмные компоненты вдали от букв.

    Args:
        ink: uint8-маска краски букв (отражение < ``INK_REFL``).
        dark: uint8-маска всего тёмного (отражение < ``SPECK_REFL``), включает ``ink``.

    Returns:
        bool-маска пикселей крапа (компоненты ``dark`` площадью ``SPECK_MIN``–``SPECK_MAX``, не касающиеся
        расширенной на ``SPECK_CLEAR`` px краски крупных компонент).
    """
    _count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    label_ids = np.asarray(labels, dtype=np.int32)
    area = stats[:, cv2.CC_STAT_AREA]
    small = (area >= SPECK_MIN) & (area <= SPECK_MAX)
    small[0] = False
    # Крупная краска (буквы, линейки) и окрестность вокруг неё: точки, запятые и обрывки букв рядом не крап.
    big = (~small)[label_ids] & (dark > 0)
    near = cv2.dilate(big.astype(np.uint8), np.ones((2 * SPECK_CLEAR + 1, 2 * SPECK_CLEAR + 1), np.uint8)) > 0
    touched = np.unique(label_ids[near & (dark > 0)])
    small[touched] = False
    return small[label_ids]


def copy_tiles(rgb: Array) -> CopyTiles:
    """Признаки «ксерокопии» по плиткам кадра полного разрешения.

    Args:
        rgb: Кадр H×W×3 uint8.

    Returns:
        ``CopyTiles`` с сеткой ``H // TILE`` × ``W // TILE`` (та же, что у ``motion_tiles`` и ``exposure_tiles``).
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    # Уровень бумаги в окрестности каждого пикселя и отражение относительно него.
    background = cv2.dilate(gray, np.ones((PAPER_WINDOW, PAPER_WINDOW), np.uint8)).astype(np.float32)
    paper = cv2.GaussianBlur(background, (0, 0), PAPER_SIGMA)
    refl = gray.astype(np.float32) / np.maximum(paper, 1.0)
    ink = (refl < INK_REFL).astype(np.uint8)
    dark = (refl < SPECK_REFL).astype(np.uint8)
    # Высокочастотный остаток для зерна бумаги.
    residual = gray.astype(np.float32) - cv2.GaussianBlur(gray.astype(np.float32), (0, 0), GRAIN_SIGMA)
    gy, gx = gray.shape[0] // TILE, gray.shape[1] // TILE
    text = np.zeros((gy, gx), bool)
    grids = {name: np.full((gy, gx), np.nan, np.float32) for name in FEATURES}
    for row in range(gy):
        for col in range(gx):
            ys, xs = slice(row * TILE, (row + 1) * TILE), slice(col * TILE, (col + 1) * TILE)
            # Только плитки печатного текста на бумаге: без обложек, пальцев, линеек и рамок.
            if tile_ink(hsv[ys, xs]) is None:
                continue
            value = hsv[ys, xs][..., 2]
            if line_share(value, float(np.percentile(value, 90))) > MAX_LINES:
                continue
            is_paper = refl[ys, xs] >= PAPER_REFL
            # Межбуквенные пиксели бумаги, отодвинутые от краски (ореол букв не зерно).
            clean = is_paper & (cv2.dilate(ink[ys, xs], np.ones((5, 5), np.uint8)) == 0)
            is_ink = ink[ys, xs].astype(bool)
            if clean.sum() < 2000 or is_ink.sum() < 500:
                continue
            text[row, col] = True
            tile_lab = lab[ys, xs]
            grids["paper_l"][row, col] = float(np.mean(tile_lab[..., 0][clean]))
            grids["paper_a"][row, col] = float(np.mean(tile_lab[..., 1][clean])) - 128.0
            grids["paper_b"][row, col] = float(np.mean(tile_lab[..., 2][clean])) - 128.0
            grids["grain"][row, col] = float(np.std(residual[ys, xs][clean]))
            specks = speck_mask(ink[ys, xs], dark[ys, xs])
            n_specks = cv2.connectedComponents(specks.astype(np.uint8), connectivity=8)[0] - 1
            grids["speck"][row, col] = 1000.0 * n_specks / float(clean.sum())
            grids["ink_refl"][row, col] = float(np.median(refl[ys, xs][is_ink]))
            grids["midtone"][row, col] = midtone_share(gray[ys, xs])
            level = paper[ys, xs]
            p5, p50, p95 = np.percentile(level, (5, 50, 95))
            grids["unevenness"][row, col] = float((p95 - p5) / max(p50, 1.0))
    return CopyTiles(text=text, **grids)


def side_summary(tiles: CopyTiles, fold_x: float) -> dict[str, Any]:
    """Сводка признаков по полосам разворота: медианы по текстовым плиткам каждой стороны сгиба.

    Args:
        tiles: Сетка кадра.
        fold_x: x сгиба посередине высоты, px полного кадра.

    Returns:
        Словарь ``<сторона>_<признак>`` (медиана по плиткам полосы) и ``<сторона>_tiles`` (число плиток);
        признаки полосы, где плиток меньше ``MIN_TILES``, не пишутся.
    """
    out: dict[str, float] = {}
    centers = (np.arange(tiles.text.shape[1]) + 0.5) * TILE
    for side, cols in (("L", centers < fold_x - FOLD_MARGIN), ("R", centers > fold_x + FOLD_MARGIN)):
        mask = tiles.text & cols[None, :]
        out[f"{side}_tiles"] = int(mask.sum())
        if mask.sum() < MIN_TILES:
            continue
        for name in FEATURES:
            out[f"{side}_{name}"] = round(float(np.nanmedian(getattr(tiles, name)[mask])), 4)
    return out


def pages_table(frames: pd.DataFrame) -> pd.DataFrame:
    """Сводка по кадрам → таблица по полосам (строка на сторону кадра).

    Args:
        frames: Сводка прогона ``copies`` (``key, issue, index, path, L_*, R_*``).

    Returns:
        Таблица ``key, issue, index, path, side`` + признаки ``FEATURES`` + ``tiles``; полосы без признаков
        (мало текстовых плиток) отброшены.
    """
    parts = []
    for side in SIDES:
        columns = {f"{side}_{name}": name for name in (*FEATURES, "tiles")}
        present = [c for c in columns if c in frames.columns]
        part = frames[["key", "issue", "index", "path", *present]].rename(columns=columns)
        part.insert(4, "side", side)
        parts.append(part)
    pages = pd.concat(parts, ignore_index=True)
    return pages.dropna(subset=[f for f in FEATURES if f in pages.columns]).reset_index(drop=True)


def relative_features(pages: pd.DataFrame) -> pd.DataFrame:
    """Признаки полос относительно своего выпуска и соседней полосы того же кадра.

    Опора — только «тело» выпуска: первые и последние ``EDGE_FRAMES`` кадров (обложки, реклама, вклейки,
    оглавление на другой бумаге) в медианы не входят и помечаются ``edge``. Ксерокопий в выпуске всегда
    меньшинство, поэтому медиана тела — это книжная бумага. Для каждого признака ``f`` добавляются:

    * ``f_iz`` — робастный z к медиане тела выпуска по той же стороне (свет и баланс белого у левой и правой
      страницы разные, но в выпуске стабильны);
    * ``f_pair`` — разность с другой полосой того же кадра (NaN, если её нет).

    Args:
        pages: Таблица ``pages_table``.

    Returns:
        Копия с новыми колонками и булевой ``edge``.
    """
    out = pages.copy()
    # Порядок кадров в выпуске и признак «край выпуска».
    order = out[["issue", "index", "key"]].drop_duplicates("key").sort_values(["issue", "index", "key"])
    order["position"] = order.groupby("issue").cumcount()
    order["count"] = order.groupby("issue")["key"].transform("size")
    order["edge"] = (order.position < EDGE_FRAMES) | (order.position >= order["count"] - EDGE_FRAMES)
    out = out.merge(order[["key", "position", "edge"]], on="key", how="left")
    for name in FEATURES:
        issue_z = np.full(len(out), np.nan)
        scales = {}
        for group_key, group in out.groupby(["issue", "side"]):
            # Опора — тело выпуска; совсем короткая папка (доскан из 5 кадров) — целиком.
            body = group if (~group.edge).sum() < 3 else group[~group.edge]
            values = body[name].to_numpy(float)
            center = float(np.median(values))
            scales[group_key] = (center, float(np.median(np.abs(values - center))))
        # Нижняя граница разброса — медиана MAD по всем выпускам: почти постоянный признак не даёт огромных z.
        floor = max(float(np.median([mad for _, mad in scales.values()])), 1e-6)
        for group_key, group in out.groupby(["issue", "side"]):
            center, mad = scales[group_key]
            issue_z[group.index] = (group[name].to_numpy(float) - center) / (1.4826 * max(mad, floor))
        out[f"{name}_iz"] = issue_z
        # Значение другой полосы того же кадра: подменяем сторону и присоединяем по (кадр, сторона).
        other = out[["key", "side", name]].rename(columns={name: "partner"})
        other["side"] = other.side.map({"L": "R", "R": "L"})
        partner = out[["key", "side"]].merge(other, on=["key", "side"], how="left")["partner"].to_numpy()
        out[f"{name}_pair"] = out[name].to_numpy() - partner
    return out
