"""Тесты frame_flags.page_match: покрытие страниц инлаерами, маска бумаги, правило пары одного разворота."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from ocr_utils_2.frame_flags.neighbors import Features, pair_score
from ocr_utils_2.frame_flags.page_match import (
    GRID,
    PageMatch,
    match_strength,
    on_paper,
    page_coverage,
    paper_mask,
    same_spread,
)

WIDTH, HEIGHT = 1400, 1000


def _features(pts: np.ndarray, desc: np.ndarray) -> Features:
    return pts.astype(np.float32), desc, (WIDTH, HEIGHT)


def _random_descriptors(count: int, seed: int) -> np.ndarray:
    # Случайные 488-битные дескрипторы далеки друг от друга: ratio test пропускает только точные копии.
    return np.random.default_rng(seed).integers(0, 256, (count, 61), dtype=np.uint8)


def _grid_points(x0: float, x1: float, y0: float, y1: float, step: int = 25) -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(x0 + 5, x1 - 5, step), np.arange(y0 + 5, y1 - 5, step))
    return np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32)


def test_page_coverage_full_page_under_shift() -> None:
    src = _grid_points(0, 700, 0, HEIGHT)
    dst = src + np.array([12.0, -7.0], np.float32)
    assert page_coverage(src, dst, 0.0, 700.0, HEIGHT) == pytest.approx(1.0)


def test_page_coverage_clustered_matches_cover_few_cells() -> None:
    src = _grid_points(100, 180, 100, 180, step=10)
    dst = src + np.array([3.0, 3.0], np.float32)
    assert page_coverage(src, dst, 0.0, 700.0, HEIGHT) <= 2 / GRID**2


def test_page_coverage_needs_enough_matches() -> None:
    src = np.array([[10, 10], [500, 900], [300, 300]], np.float32)
    assert page_coverage(src, src, 0.0, 700.0, HEIGHT) == 0.0


def test_page_match_lifted_right_page_keeps_left_coverage() -> None:
    left = _grid_points(0, 700, 0, HEIGHT, step=40)
    right = _grid_points(700, WIDTH, 0, HEIGHT, step=40)
    pts_a = np.concatenate([left, right])
    rng = np.random.default_rng(1)
    # Правая страница поднята: точки разъехались хаотично, гомография на них не ляжет.
    jitter = rng.uniform(-150, 150, right.shape).astype(np.float32)
    pts_b = np.concatenate([left + np.array([5, 5], np.float32), right + jitter])
    desc = _random_descriptors(len(pts_a), seed=2)
    paper = np.ones((10, 14), bool)
    score = pair_score("a", _features(pts_a, desc), "b", _features(pts_b, desc), 0.5, paper)
    match = score.page_match
    assert match.cov_l > 0.9
    assert match.covp_l > 0.9
    assert match.cov_r < 0.5
    assert same_spread(match)


def test_page_match_ignores_matches_off_paper() -> None:
    pts = _grid_points(0, 700, 0, HEIGHT, step=40)
    desc = _random_descriptors(len(pts), seed=3)
    paper = np.zeros((10, 14), bool)  # всё — ткань переплёта
    feat_b = _features(pts + np.array([2, 2], np.float32), desc)
    match = pair_score("a", _features(pts, desc), "b", feat_b, 0.5, paper).page_match
    assert match.cov_l > 0.9
    assert match.covp_l == 0.0


@pytest.mark.parametrize(
    ("match", "expected"),
    [
        (PageMatch(covp_l=0.3), True),  # поднята правая страница, левая ровная
        (PageMatch(cov_r=0.5, covp_r=0.1), True),  # карточка на цветной обложке: маска бумаги её отбросила
        (PageMatch(cov_l=0.4, covp_l=0.19), False),  # соседний разворот со сходной вёрсткой
        (PageMatch(), False),
    ],
)
def test_same_spread(match: PageMatch, expected: bool) -> None:
    assert same_spread(match) is expected
    assert (match_strength(match) >= 1.0) is expected


def test_paper_mask_rejects_dark_and_saturated(tmp_path: Path) -> None:
    image = np.full((800, 1200, 3), 30, np.uint8)  # тёмное сукно
    image[:, 400:1200] = (215, 225, 230)  # бумага
    image[:, 900:1200] = (40, 60, 160)  # красная ткань переплёта (BGR)
    path = tmp_path / "frame.jpg"
    cv2.imwrite(str(path), image)
    mask = paper_mask(path)
    pts = np.array([[200, 400], [650, 400], [1100, 400]], np.float32)
    assert on_paper(mask, pts, 1200, 800).tolist() == [False, True, False]


def test_paper_mask_unreadable_frame_is_all_paper(tmp_path: Path) -> None:
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not a jpeg")
    mask = paper_mask(path)
    assert on_paper(mask, np.array([[5, 5]], np.float32), 100, 100).tolist() == [True]


def test_pair_score_without_fold_leaves_pages_empty() -> None:
    pts = _grid_points(0, WIDTH, 0, HEIGHT, step=40)
    desc = _random_descriptors(len(pts), seed=4)
    score = pair_score("a", _features(pts, desc), "b", _features(pts + np.array([2, 2], np.float32), desc))
    assert score.share > 0.9
    assert score.page_match == PageMatch()
    assert not score.same_spread
