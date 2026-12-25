"""Проверка: значок рубрики «N ЭКО 1987» находит шаблон OpenCV, а полигон переносится с образца.

Образец — один размеченный кадр. Диагональ «ЭКО» и форма квадрата одинаковы во всех выпусках, меняется только номер.
"""

import argparse
import csv
from pathlib import Path
import statistics

import cv2
import numpy as np
from numpy.typing import NDArray

WIDTH = 1600
PAD = 14
ANGLES = (-4.0, -2.0, 0.0, 2.0, 4.0)
SCALES = (0.94, 1.0, 1.06)
TOP_SHARE = 0.45

Gray = NDArray[np.uint8]
Points = NDArray[np.float64]


def load(path: str) -> Gray:
    """Кадр в сером, шириной WIDTH."""
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    height = round(image.shape[0] * WIDTH / image.shape[1])
    return np.asarray(cv2.resize(image, (WIDTH, height), interpolation=cv2.INTER_AREA), dtype=np.uint8)


def parse(points: str) -> Points:
    """Точки таблицы в массив долей кадра."""
    return np.array([[float(value) for value in point.split(",")] for point in points.split()])


def iou(first: Points, second: Points, shape: tuple[int, ...]) -> float:
    """IoU двух полигонов на растре кадра."""
    masks = []
    for points in (first, second):
        mask = np.zeros(shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [np.round(points * [shape[1], shape[0]]).astype(np.int32)], 1)
        masks.append(mask.astype(bool))
    union = int(np.count_nonzero(masks[0] | masks[1]))
    return int(np.count_nonzero(masks[0] & masks[1])) / union if union else 0.0


def find(image: Gray, patch: Gray, polygon: Points) -> tuple[float, Points]:
    """Лучшее совпадение шаблона и перенесённый полигон в долях кадра."""
    area = image[: round(image.shape[0] * TOP_SHARE)]
    height, width = patch.shape
    best_score, best_points = -1.0, polygon
    for angle in ANGLES:
        for scale in SCALES:
            matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
            turned = cv2.warpAffine(patch, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
            scores = cv2.matchTemplate(area, turned, cv2.TM_CCOEFF_NORMED)
            _, score, _, corner = cv2.minMaxLoc(scores)
            if score > best_score:
                moved = np.hstack([polygon, np.ones((len(polygon), 1))]) @ matrix.T + np.array(corner)
                best_score, best_points = score, moved / [image.shape[1], image.shape[0]]
    return best_score, best_points


def main() -> None:
    """Сверить перенесённые полигоны с разметкой и посмотреть ложные срабатывания на кадрах без значка."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regions", nargs="+", type=Path, required=True, help="части, где на кадре один значок")
    parser.add_argument("--frames", type=Path, required=True, help="frames.csv партии")
    parser.add_argument("--known", nargs="+", type=Path, required=True, help="все suspects.csv: где значок возможен")
    parser.add_argument("--negatives", type=int, default=60, help="сколько кадров без отметок триажа проверить")
    args = parser.parse_args()

    marked: list[tuple[str, Points]] = []
    for path in args.regions:
        with path.open(encoding="utf-8", newline="") as stream:
            marked += [(row["path"], parse(row["points"])) for row in csv.DictReader(stream) if row["kind"] != "none"]
    sample_path, sample_points = marked[0]
    sample = load(sample_path)
    pixels = sample_points * [sample.shape[1], sample.shape[0]]
    x0, y0 = np.maximum(np.floor(pixels.min(axis=0)).astype(int) - PAD, 0)
    x1, y1 = np.ceil(pixels.max(axis=0)).astype(int) + PAD
    patch, polygon = sample[y0:y1, x0:x1], pixels - [x0, y0]

    overlaps, scores = [], []
    for frame, reference in marked[1:]:
        image = load(frame)
        score, points = find(image, patch, polygon)
        overlap = iou(points, reference, image.shape)
        overlaps.append(overlap)
        scores.append(score)
        print(f"{'/'.join(Path(frame).parts[-2:])} совпадение {score:.2f} IoU {overlap:.2f}")
    print(f"значок есть, зон {len(scores)}: совпадение от {min(scores):.2f}, медиана {statistics.median(scores):.2f}")
    print(f"IoU медиана {statistics.median(overlaps):.2f}, ниже 0.5 зон: {sum(value < 0.5 for value in overlaps)}")

    suspects: set[str] = set()
    for path in args.known:
        with path.open(encoding="utf-8", newline="") as stream:
            suspects |= {row["path"] for row in csv.DictReader(stream)}
    with args.frames.open(encoding="utf-8", newline="") as stream:
        clean = [row["path"] for row in csv.DictReader(stream) if row["path"] not in suspects]
    step = max(len(clean) // args.negatives, 1)
    found = sorted(((find(load(frame), patch, polygon)[0], frame) for frame in clean[::step]), reverse=True)
    print(f"без отметок триажа {len(found)}: самые похожие")
    for score, frame in found[:6]:
        print(f"  {score:.2f} {'/'.join(Path(frame).parts[-2:])}")


if __name__ == "__main__":
    main()
