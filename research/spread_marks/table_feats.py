"""Признаки «одна таблица через сгиб» против «двух отдельных таблиц» по разметке кандидатов пака-3.

Запуск: ``uv run --extra review python research/spread_marks/table_feats.py FRAMES_CSV LABELS_CSV OUT_CSV``,
где ``FRAMES_CSV`` — ``frames.csv`` прогона ``detect``, ``LABELS_CSV`` — ``labels_pak3.csv`` (``key,label``:
``T`` — одна таблица, ``F`` — нет, ``?`` — спорно). Печатает признаки детектора по меткам.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ocr_utils_2.spread_defects.frames import read_rgb
from ocr_utils_2.spread_defects.gutter import WORK_WIDTH, build_masks, find_fold
from ocr_utils_2.spread_marks import detect

# Ключ выпуска 1927/04 в папке с длинным хвостом имени: сравниваем по «1927/04/IMG_…».
SHORT_KEY = r"^(1927/04)[^/]*"


def features(path: str) -> dict[str, float]:
    """Признаки кадра: линейки через сгиб, длинные горизонтали, линейки столбцов у сгиба."""
    rgb = read_rgb(Path(path), reduce=2)
    height, width = rgb.shape[:2]
    work_h = int(height * WORK_WIDTH / width)
    small = cv2.resize(rgb, (WORK_WIDTH, work_h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    dark = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)[..., 2] < detect.DARK_V
    line, _cut = find_fold(gray)
    fold_at = np.clip(np.polyval(line, np.arange(work_h)), 1, WORK_WIDTH - 1)
    _ink, vertical, horizontal = build_masks(gray)
    page = detect.paper_rows(dark)
    cols_l, cols_r = detect.fold_columns(vertical, fold_at, page)
    return {
        "cross_rules": detect.cross_gutter_rules(horizontal, fold_at, page),
        "page_rules": detect.page_rules(horizontal, page),
        "fold_cols_l": round(cols_l, 3),
        "fold_cols_r": round(cols_r, 3),
    }


def main() -> None:
    """Считает признаки размеченных кадров и печатает таблицу по меткам."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames_csv", type=Path)
    parser.add_argument("labels_csv", type=Path)
    parser.add_argument("out_csv", type=Path)
    args = parser.parse_args()
    frames = pd.read_csv(args.frames_csv)
    frames["short"] = frames.key.str.replace(SHORT_KEY, r"\1", regex=True)
    labels = pd.read_csv(args.labels_csv)
    table = labels.merge(frames[["short", "path"]], left_on="key", right_on="short")
    with ProcessPoolExecutor(12) as pool:
        rows = list(pool.map(features, table.path))
    result = pd.concat([table[["key", "label"]].reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    result = result.sort_values(["label", "key"])
    result.to_csv(args.out_csv, index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
