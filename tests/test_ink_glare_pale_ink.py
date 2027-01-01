"""Цвет бледного интервью, независимые образцы на развороте и отказ при сомнении."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
import pytest

with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from ink_glare import pale_ink, pale_ink_check, pale_ink_eval  # type: ignore[import-not-found]

Image = NDArray[np.uint8]


def spread(color: tuple[int, int, int] = (192, 192, 209)) -> tuple[Image, Image]:
    """Два абзаца того же кегля и чёрный текст между ними."""
    source = np.full((330, 1050, 3), 244, np.uint8)
    for y in (70, 136):
        cv2.putText(source, "ABCDEFGHIJKL", (25, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 4)
        cv2.putText(source, "KLMNOPQRSTU", (570, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (60, 35, 135), 4)
    cv2.putText(source, "MNOPQRSTUV", (25, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (14, 14, 14), 4)
    baseline = source.copy()
    baseline[source.min(2) < 240] = 0
    return source, baseline


def test_pale_sample_and_protection() -> None:
    src, base = spread()
    protected = np.zeros(src.shape[:2], bool)
    protected[:90, :75] = True
    result, mask, lines = pale_ink.supplement(src, base, protected, spans=[(0, 525), (525, 1050)])
    assert any(d.donor and d.donor.box[0] > 525 for d in lines)
    assert np.array_equal(result[protected], base[protected])
    assert np.array_equal(result[190:], base[190:])
    assert np.array_equal(result[~mask], base[~mask])
    patch = result[:150, 90:470]
    letters = patch[src[:150, 90:470, 0] < 210]
    assert len(letters) > 1000
    assert np.median(letters[:, 2]) > np.median(letters[:, 1]) + 35
    assert 20 < np.median(letters[:, 1]) < 120


def test_pale_no_donor_on_ignored_side() -> None:
    src, base = spread()
    result, _, lines = pale_ink.supplement(src, base, np.zeros(src.shape[:2], bool), spans=[(0, 525)])
    assert len(lines) == 2
    assert all(d.donor is None for d in lines)
    assert np.array_equal(result[:150, :525], src[:150, :525])
    assert np.array_equal(result[:, 525:], base[:, 525:])


@pytest.mark.parametrize("color", [(186, 186, 186), (205, 172, 173)])
def test_pale_neutral_and_cold(color: tuple[int, int, int]) -> None:
    src, base = spread(color)
    result, _, lines = pale_ink.supplement(src, base, np.zeros(src.shape[:2], bool), spans=[(0, 525), (525, 1050)])
    assert not lines
    assert np.array_equal(result, base)


def test_pale_dataset() -> None:
    dataset = Path(__file__).resolve().parents[1] / "research/ink_glare/pale_ink.csv"
    with dataset.open(encoding="utf-8") as file:
        labels = list(csv.DictReader(file))
    splits = {key: {r["frame"] for r in labels if r["split"] == key} for key in ("dev", "test")}
    assert not splits["dev"] & splits["test"]
    for frames in splits.values():
        assert {r["group"] for r in labels if r["frame"] in frames} == {"color", "black", "pale_color", "pale_black"}


def test_pale_dataset_replay(tmp_path: Path) -> None:
    src, base = spread()
    original = tmp_path / "test.jpg"
    trial = tmp_path / "result.png"
    assert cv2.imwrite(str(original), src)
    assert cv2.imwrite(str(trial), base)
    (tmp_path / "вырезки").mkdir()
    result = pale_ink_eval.evaluate(
        original, trial, [{"id": "a", "x": "24", "y": "32", "w": "300", "h": "42"}], tmp_path
    )
    assert result[0]["before_new_black"] > 0
    assert result[0]["after_new_black"] == 0
    assert (tmp_path / "вырезки/a.png").is_file()


def test_pale_artificial_sample() -> None:
    src = np.full((170, 660, 3), 244, np.uint8)
    for y in (70, 155):
        cv2.putText(src, "ABCDEFGHIJKLMNOP", (15, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (60, 35, 135), 4)
    measure, panel = pale_ink_check.check(src, 85, 0.35)
    assert measure["change"] > 0
    assert measure["after_mae"] < measure["pale_mae"]
    assert panel.shape == (255, 660, 3)


def test_pale_invalid_span() -> None:
    src, base = spread()
    with pytest.raises(ValueError, match="Полоса"):
        pale_ink.supplement(src, base, np.zeros(src.shape[:2], bool), spans=[(-1, 500)])
