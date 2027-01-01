"""Автоматический подбор других оттисков в исследовании ink_glare."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import pytest

with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from ink_glare import auto_samples as auto  # type: ignore[import-not-found]

BOX = (20, 15, 28, 34)
CYRILLIC_EN = "\N{CYRILLIC CAPITAL LETTER EN}"


def _letter(broken: bool = True) -> NDArray[np.uint8]:
    image = np.full((34, 28, 3), 245, np.uint8)
    image[:, :6] = image[:, -6:] = (55, 35, 108)
    if not broken:
        image[15:20] = (55, 35, 108)
    return image


def _sample(x: int, char: str = CYRILLIC_EN, chroma: tuple[int, int] = (20, 73)) -> auto.Sample:
    mask = _letter(False)[:, :, 0] < 130
    return auto.Sample(char, "слово", (x, 15, 28, 34), mask, chroma)


def test_same_class_and_ink() -> None:
    broken = _letter()
    before = broken.copy()
    bank = [_sample(21), _sample(90, "И"), _sample(140, chroma=(0, 0)), _sample(210), _sample(211), _sample(260)]
    choice = auto.propose(broken, BOX, CYRILLIC_EN, bank)
    assert [s.box[0] for s in choice.samples] == [210, 260]
    assert choice.output.changed[17, 14]
    assert choice.output.result[17, 14].tolist() == [55, 35, 108]
    np.testing.assert_array_equal(broken, before)


@pytest.mark.parametrize(
    ("char", "confident"), [(CYRILLIC_EN, False), ("3", True), (CYRILLIC_EN * 2, True), ("И", True)]
)
def test_wrong_or_uncertain(char: str, confident: bool) -> None:
    choice = auto.propose(_letter(), BOX, char, [_sample(90), _sample(140)], confident=confident)
    assert not choice.output.changed.any()
    assert not choice.samples


def test_whole_and_incompatible() -> None:
    assert not auto.propose(_letter(False), BOX, CYRILLIC_EN, [_sample(80), _sample(170)]).output.changed.any()
    assert not auto.propose(_letter(), BOX, CYRILLIC_EN, [_sample(90, chroma=(0, 0))]).samples
    assert not auto.propose(_letter(), BOX, CYRILLIC_EN, [_sample(2300)]).samples
    with pytest.raises(ValueError, match="рамке"):
        auto.propose(_letter(), (10, 10, 5, 5), CYRILLIC_EN, [])


def test_self_is_excluded() -> None:
    assert not auto.propose(_letter(), BOX, CYRILLIC_EN, [_sample(20), _sample(24)]).samples


def test_page_word_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from ink_glare import auto_samples_eval as evaluation

    page = np.full((50, 85, 3), 245, np.uint8)
    page[6:40, 7:35] = _letter(False)
    page[6:40, 43:71] = _letter(False)
    cache = tmp_path / "words.json"
    cache.write_text(f'[["{CYRILLIC_EN * 2}",95,7,6,64,34]]')
    bank = evaluation.build_bank(page, 200, cache, 140)
    assert [s.box for s in bank] == [(207, 6, 28, 34), (243, 6, 28, 34)]
    assert bank[0].chroma == (20, 73)
    cache.write_text(f'[["{CYRILLIC_EN * 2}",44,7,6,64,34]]')
    assert evaluation.build_bank(page, 200, cache, 140) == []
    cache.write_text(f'[["{CYRILLIC_EN * 3}",95,7,6,64,34]]')
    assert evaluation.build_bank(page, 200, cache, 140) == []


def test_raster_is_not_a_source_of_samples() -> None:
    from ink_glare import raster

    bank = [_sample(90), _sample(140)]
    assert auto.propose(_letter(), BOX, CYRILLIC_EN, bank).samples
    guard = raster.protection((70, 200), [raster.Area(((75, 4), (177, 4), (180, 59), (80, 60)))])
    choice = auto.propose(_letter(), BOX, CYRILLIC_EN, bank, guard=guard)
    assert not choice.samples
    assert not choice.output.changed.any()
