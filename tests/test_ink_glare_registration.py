"""Проверки привязки формы к концам штрихов на другой странице."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from ink_glare import sample_registration as reg  # type: ignore[import-not-found]


def test_register_unequal_glyphs() -> None:
    points = np.array([[3, 5], [6, 20], [23, 18], [21, 6]], dtype=float)
    shape = (28, 30)
    ink = np.zeros(shape)
    ink[4:8, 2:24] = 1
    shifted = np.zeros((36, 44))
    shifted[9:13, 11:33] = 1
    # Один образец с ложной перемычкой не должен перетянуть медиану.
    spurious = ink.copy()
    spurious[16:19, 3:21] = 1
    samples = [reg.Imprint(shifted, points + np.array([9, 5])), reg.Imprint(ink, points), reg.Imprint(spurious, points)]
    aligned = reg.registered_shape(shape, points, samples)
    assert aligned.shape == shape
    assert np.all(aligned[6, 3:23] > 0.9)
    assert np.all(aligned[12:] == 0)
    thin = reg.registered_shape(shape, points, samples, thinning=0.75)
    assert thin.sum() < aligned.sum()
    assert np.all(thin[6, 3:23] > 0.7)
    assert np.array_equal(samples[0].density[9:13, 11:33], np.ones((4, 22)))


def test_registration_rejects_bad_landmarks() -> None:
    points = np.array([[1, 1], [4, 1], [2, 4], [4, 4]], dtype=float)
    density = np.ones((6, 6))
    with pytest.raises(ValueError, match="совпадать"):
        reg.registered_shape((6, 6), points, [reg.Imprint(density, points[:3])])
    with pytest.raises(ValueError, match="прямой"):
        reg.registered_shape((6, 6), points, [reg.Imprint(density, np.ones_like(points))])
    with pytest.raises(ValueError, match="пределах"):
        reg.registered_shape((6, 6), points + 2, [reg.Imprint(density, points)])
    with pytest.raises(ValueError, match="плотность"):
        reg.registered_shape((6, 6), points, [reg.Imprint(density * 255, points)])
    with pytest.raises(ValueError, match="образцы"):
        reg.registered_shape((6, 6), points, [])


def test_connected_open_letter() -> None:
    points = np.array([[0, 0], [8, 0], [8, 8], [0, 8]], dtype=float)
    letter = np.zeros((9, 9), dtype=bool)
    letter[0] = letter[-1] = letter[:, -1] = True
    assert reg.connected_open_letter(letter, points)
    letter[4, -1] = False
    assert not reg.connected_open_letter(letter, points)
    letter[4, -1] = True
    letter[4, 3] = True
    assert reg.connected_open_letter(letter, points)
    letter[4, :4] = True
    assert not reg.connected_open_letter(letter, points)
    letter[:, 0] = True
    assert not reg.connected_open_letter(letter, points)
