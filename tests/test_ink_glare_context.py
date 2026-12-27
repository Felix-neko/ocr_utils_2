"""Приоритет просмотра вырезок по соседним буквам после zones5."""

from __future__ import annotations

import csv
from dataclasses import asdict, replace
import json
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
import pytest

pytest.importorskip("scipy")

with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from ink_glare import residual, residual_context  # type: ignore[import-not-found]

SPOT = (88, 48, 16, 20)
LINE = (228, 48, 58, 20)


def scene(slope: float = 0) -> NDArray[np.uint8]:
    """Два обрывка возле сгиба и три знака справа, высота строчной 20."""
    image = np.full((120, 360, 3), 255, np.uint8)
    image[48:56, 88:101] = 0
    image[60:68, 90:104] = 0
    for i in range(-1, 2):
        x = 257 + 20 * i
        y = 58 + round(20 * i * slope)
        cv2.ellipse(image, (x, y), (6, 9), 0, 0, 360, (0, 0, 0), 2)
    return image


@pytest.mark.parametrize("slope", [-0.4, 0.0, 0.38])
def test_three_letters_can_confirm_a_tilted_word(slope: float) -> None:
    image = scene(slope)
    assert residual_context.inspect(image, 20, LINE, [0, 160]).supported
    assert not residual_context.inspect(image, 20, SPOT, [0, 160]).supported
    assert residual_context.inspect(image[:, :, 0], 20, LINE, [0, 160]).letters == 3


def test_neighbors_must_be_on_the_same_side_and_same_line() -> None:
    image = scene()
    candidate = (205, 48, 16, 20)
    assert residual_context.inspect(image, 20, candidate, [0, 0]).supported
    assert not residual_context.inspect(image, 20, candidate, [0, 225]).supported
    assert not residual_context.inspect(image, 20, (228, 8, 58, 20), [0, 0]).supported


def test_fold_position_alone_does_not_remove_text() -> None:
    image = scene()
    assert residual_context.inspect(image, 20, LINE, [0, 294]).supported
    image[:, 290:293] = 0
    crease = residual_context.inspect(image, 20, LINE, [0, 294])
    assert crease.letters == 3
    assert crease.crease
    assert not crease.supported
    assert residual_context.inspect(image, 20, LINE, [0, 0]).supported


def test_clean_words_do_not_promote_a_reserve_page() -> None:
    confirmed = residual_context.Context(5, False)
    spot = residual_context.Context(1, False)
    assert residual_context.primary([spot, confirmed], [True, False]) == [False, False]
    assert residual_context.primary([confirmed], [False]) == [False]
    assert residual_context.primary([], []) == []
    with pytest.raises(ValueError, match="shorter"):
        residual_context.primary([confirmed], [])


@pytest.mark.parametrize("score", [0.62, 0.65])
def test_queue_split_keeps_original_ranks_and_severity(tmp_path: Path, score: float) -> None:
    image = scene()
    path = tmp_path / "a.jpg"
    region = residual.Region(SPOT, 0.4, 0.02, True, 6, 2, 2, 0.4, 0.22)
    spot = residual.Ranked(region, 0.5, 0.4, 1.3)
    text = residual.Ranked(replace(region, box=LINE), 0.2, 0.2, score)
    ranked = [spot, text]
    page, shown = residual.describe(
        tmp_path, "001", path, "left", image, image, ranked, 20, context_line=np.array([0, 160])
    )
    residual.tables(tmp_path, [(page, shown)], hybrid=True)
    with (tmp_path / "области.csv").open() as file:
        boxes = list(csv.DictReader(file))
    with (tmp_path / "резерв.csv").open() as file:
        (deferred,) = list(csv.DictReader(file))
    with (tmp_path / "страницы.csv").open() as file:
        (row,) = list(csv.DictReader(file))
    assert row["level"] == residual.classify(ranked, 20)[0]
    assert row["reserve"] == deferred["sheet"] == boxes[0]["sheet"]
    assert deferred["rank"] == "1"
    assert boxes[0]["queue"] == "reserve"
    assert boxes[1]["rank"] == "2"
    assert boxes[1]["line_letters"] == "3"
    mask = residual_context.main_mask(image, 20, [asdict(word) for word in ranked], [0, 160])
    assert mask == [b["queue"] == "main" for b in boxes]
    if score >= residual.REVIEW:
        assert boxes[1]["queue"] == "main"
        assert boxes[1]["sheet"] == row["sheet"]
        sheet = cv2.imread(str(tmp_path / row["sheet"]))
        assert sheet is not None
        assert np.array_equal(sheet, residual.contact(image, image, [text], [2]))
    else:
        assert not row["sheet"]
        assert boxes[1]["queue"] == "reserve"
    reserve = cv2.imread(str(tmp_path / row["reserve"]))
    assert reserve is not None
    assert reserve.shape[0] == 45 + 126 * mask.count(False)


def test_cached_masks_track_side_indices_and_empty_lists(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "frames").mkdir()
    assert cv2.imwrite(str(tmp_path / "frames/001.png"), scene())
    (tmp_path / "sample.json").write_text(json.dumps(["a", "b"]))
    word = dict(region=dict(box=LINE), score=0.8)
    data = dict(size=20, line=[0, 160], frame=1, methods=dict(H3=dict(words=[word])))
    (tmp_path / "data/001.json").write_text(json.dumps(data))
    (tmp_path / "data/002.json").write_text(json.dumps(data | {"methods": {"H3": {"words": []}}}))
    residual_context.wide_masks(tmp_path, tmp_path)
    assert (tmp_path / "wide.csv").read_text().splitlines() == ["index,mask", "1,1", "2,"]
    with pytest.raises(OSError, match="missing"):
        residual_context.load_after(tmp_path / "missing.png")


def test_old_mask_retains_rank_of_the_first_confirmed_word(tmp_path: Path) -> None:
    image = scene()
    output = tmp_path / "поиск"
    output.mkdir()
    assert cv2.imwrite(str(tmp_path / "001.png"), image)
    (tmp_path / "001.features").write_text(json.dumps(dict(size=20)))
    (tmp_path / "001.json").write_text(json.dumps(dict(line=[0, 160])))
    path = tmp_path / "a.jpg"
    region = residual.Region(SPOT, 0.3, 0.1, True, 8, 2, 2, 0.25, 0.3)
    ranked = [residual.Ranked(region, 0.5, 0.4, 1.3), residual.Ranked(replace(region, box=LINE), 0.2, 0.2, 0.7)]
    page = residual.describe(output, "001", path, "left", image, image, ranked, 20)
    mixed = residual.describe(output, "002", path, "right", image, image, ranked, 20, context_line=np.array([0, 160]))
    with pytest.raises(ValueError, match="Разные режимы"):
        residual.tables(output, [page, mixed], hybrid=True)
    residual.tables(output, [page], hybrid=True)
    with (tmp_path / "comparison.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["index", "path", "side", "prefix", "added", "part", "H3", "hit3", "truth", "crops3h"])
        writer.writerow([1, path, "left", 2, 0, "test", "medium", 2, "medium", 2])
    residual_context.old_masks(tmp_path, tmp_path, tmp_path)
    with (tmp_path / "old.csv").open() as file:
        (row,) = csv.DictReader(file)
    assert row["mask"] == "01"
    assert row["new_hit"] == "1"
    result = json.loads((tmp_path / "metrics.json").read_text())
    assert result["eko_H3"]["crops"] == 2
    assert result["eko_context"]["crops"] == 1
    assert result["eko_context"]["kept_hit"] == 1
