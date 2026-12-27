"""Повторная выборка кадров и сравнение списков при едином слепом просмотре."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("scipy")

with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from ink_glare import residual_wide as wide  # type: ignore[import-not-found]
    from ink_glare import residual_wide_report as report


def test_wide_uses_new_frames_and_allowed_sides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    old = tmp_path / "residual_20261227"
    old.mkdir()
    data = tmp_path / "dataset_chopped_20261227"
    (data / ".работа").mkdir(parents=True)
    prior = tmp_path / "ЭКО" / "1971" / "03" / "old.jpg"
    prior.parent.mkdir(parents=True)
    prior.touch()
    other = prior.with_name("other.jpg")
    other.touch()
    manual = tmp_path / "hp" / "1990" / "05" / "manual.jpg"
    manual.parent.mkdir(parents=True)
    manual.touch()
    (old / "sample.json").write_text(json.dumps([[str(prior), "left", 1, "dev"]]))
    (data / "источники.csv").write_text(f"исходный_кадр\n{manual}\n")
    monkeypatch.setattr(wide, "pages_to_process", lambda p: ["right"] if p.stem == "0" else ["left", "right"])
    for folder, table, n, c in [
        (tmp_path / "ЭКО" / "1971" / "04", data / ".работа/тяжесть_ЭКО_1970-73.csv", 110, 25),
        (manual.parent, tmp_path / "ranking.csv", 90, 15),
    ]:
        folder.mkdir(parents=True, exist_ok=True)
        rows = ["path,severity,l_severity,r_severity", f"{other},10,10,10", f"{manual},10,10,10"]
        for i in range(n):
            path = folder / f"{i}.jpg"
            path.touch()
            left = 8 if not i or i >= n - 5 else 0
            right = 0 if i < c else 2
            rows.append(f"{path},10,{left},{right}")
        table.write_text("\n".join(rows))
    sample = wide.sample(tmp_path)
    assert len(sample) == 398
    assert len({p for p, *_ in sample}) == 200
    assert all(Path(p) not in (other, manual) for p, *_ in sample)
    assert [(s, v) for p, s, v, _ in sample if Path(p).stem == "0"] == [("right", 0)] * 2
    assert wide.sample(tmp_path) == sample


@pytest.mark.parametrize(("values", "level"), [([], 0), ([0, 1], 1), ([1, 1], 2), ([2, 0], 2), ([3], 3), ([1] * 5, 3)])
def test_reviewed(values: list[int], level: int) -> None:
    assert report.reviewed(values) == level


@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        ("2 3", "нумерация"),
        ("1 4", "диапазон"),
        ("1 2 3h", "выход за границы"),
        ("1 3 2l 2m", "Повтор"),
        ("1 3 2c", "отметка"),
        ("1 2", "размечено 2 из 3"),
        ("1 3 1x", "отметка"),
    ],
)
def test_bad_marks(tmp_path: Path, bad: str, reason: str) -> None:
    file = tmp_path / "review.txt"
    file.write_text(bad)
    with pytest.raises(ValueError, match=reason):
        report.read_marks(file, 3, sparse=True)


def test_reference_does_not_allow_sparse_marks(tmp_path: Path) -> None:
    file = tmp_path / "truth.txt"
    file.write_text("1 cl\n3 4 3h")
    with pytest.raises(ValueError, match="Неверная разметка"):
        report.read_marks(file, 4, sparse=False)


def test_same_boxes_one_review_and_separate_reserve(tmp_path: Path) -> None:
    (tmp_path / "sample.json").write_text(json.dumps([["f", "left", 7, "hp"], ["f", "right", 0, "hp"]]))
    (tmp_path / "frames").mkdir()
    (tmp_path / "data").mkdir()
    assert cv2.imwrite(str(tmp_path / "frames/001.png"), np.full((100, 100), 220, np.uint8))
    a = {"region": {"box": [2, 5, 20, 10]}}
    b = {"region": {"box": [25, 5, 20, 10]}}
    for i, level in enumerate(("medium", "clean"), 1):
        methods = {name: {"words": [a, b] if name.startswith("H") else [a], "level": level} for name in report.MODES}
        (tmp_path / f"data/{i:03}.json").write_text(json.dumps({"frame": 1, "methods": methods}))
    report.boards(tmp_path)
    order = json.loads((tmp_path / "order.json").read_text())
    assert len(order) == 4
    (tmp_path / "truth.txt").write_text("1 hl")
    marks = [f"{j}h" for j, key in enumerate(order, 1) if key[1] == 25]
    (tmp_path / "review.txt").write_text("1 4 " + " ".join(marks))
    context = tmp_path / "context.csv"
    context.write_text("index,mask\n1,10\n")
    report.evaluate(tmp_path, context)
    hp = json.loads((tmp_path / "metrics.json").read_text())["hp"]
    assert hp["E"]["review"]["tp"] == 0
    assert hp["H3"]["review"]["found"] == [0, 0, 1]
    assert hp["H3"]["top"]["5"] == 1
    assert hp["K"]["main"] == {"sheets": 1, "words": 1}
    assert hp["K"]["reserve"] == {"sheets": 2, "words": 3}
    assert hp["K"]["review"]["tp"] == 0
    assert hp["K"]["all"] == hp["H3"]["all"]
    assert hp["K"]["all"]["tp"] == 2
    context.write_text("index,mask\n1,00\n")
    row, _ = report.results(tmp_path, context)
    assert row["H3"] == 2
    assert row["K"] == row["K_main"] == 0
    assert row["K_reserve"] == 2
    assert row["K_all"] == 3
    context.write_text("index,mask\n1,1\n")
    with pytest.raises(ValueError, match="Маска контекста не соответствует листу 1"):
        report.results(tmp_path, context)
