"""Перенос связей между оттисками одной буквы в исследовании ink_glare."""

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
import pytest

with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from ink_glare import letter_samples as ls  # type: ignore[import-not-found]


def _crossbar(row: int) -> NDArray[np.bool_]:
    mask = np.zeros((36, 27), bool)
    mask[:, :6] = mask[:, -6:] = True
    mask[row - 2 : row + 3] = True
    return mask


def _print(mask: NDArray[np.bool_]) -> NDArray[np.uint8]:
    crop = np.full((*mask.shape, 3), 248, np.uint8)
    crop[mask] = (51, 61, 143)
    return crop


@pytest.mark.parametrize("thin", [False, True])
def test_vote_and_color(thin: bool) -> None:
    broken = _crossbar(17)
    broken[:, 6:-6] = False
    target = _print(broken)
    prev = target.copy()
    # У первого образца перекладина сильно сдвинута.
    result = ls.transfer(target, [_crossbar(9), _crossbar(17), _crossbar(17)], thin=thin)
    assert np.array_equal(prev, target)
    assert np.array_equal(result.changed, (target != result.result).any(axis=2))
    assert np.array_equal(target[broken], result.result[broken])
    assert not result.changed[9].any()
    assert result.result[17, 13, 2] > result.result[17, 13, 0] + 30
    column = result.result[:, 13, 0] < 160
    assert (1 <= column.sum() <= 3) if thin else column.sum() == 5
    assert cv2.connectedComponents((result.result[:, :, 0] < 160).astype(np.uint8))[0] == 2


def test_restore_counter_from_different_size() -> None:
    sample = np.zeros((32, 24), np.uint8)
    cv2.ellipse(sample, (12, 16), (10, 14), 0, 0, 360, 1, 4)
    printed = cv2.resize(sample, (30, 40), interpolation=cv2.INTER_NEAREST).astype(bool)
    printed[15:23, 19:] = False
    color = np.array([63, 76, 158], np.uint8)
    result = ls.transfer(_print(printed), [sample.astype(bool)], ink=color)
    assert (result.result[19] == color).all(axis=1).any()
    assert not result.changed[10:30, 8:19].any()
    paper = np.pad(result.result[:, :, 0] >= 160, 1, constant_values=True)
    assert cv2.connectedComponents(paper.astype(np.uint8), connectivity=4)[0] == 3


@pytest.mark.parametrize("thin", [False, True])
def test_leave_intact_unmatched_and_unanchored_alone(thin: bool) -> None:
    sample = _crossbar(17)
    mismatch = np.rot90(sample)
    stem = sample.copy()
    stem[:, 6:] = False
    for target in [sample, mismatch, stem, np.zeros_like(stem)]:
        result = ls.transfer(_print(target), [sample], thin=thin)
        assert not result.changed.any()
        assert np.array_equal(result.result, _print(target))


def test_invalid_samples() -> None:
    mask = _crossbar(17)
    with pytest.raises(ValueError, match="вырезка"):
        ls.transfer(_print(mask)[:3], [mask])
    with pytest.raises(ValueError, match="маски"):
        ls.transfer(_print(mask), [])
    with pytest.raises(ValueError, match="маски"):
        ls.transfer(_print(mask), [np.zeros_like(mask)])
    with pytest.raises(ValueError, match="канала"):
        ls.transfer(_print(mask), [mask], ink=np.zeros((1, 3), np.uint8))
