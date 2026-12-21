"""Проверки эксперимента LLAH на синтетических точках и парах без доступа к архиву."""

import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest

# research не входит в устанавливаемый пакет. Ограничиваем путь импорта этими модулями.
with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from research.pair_matching.llah.evaluate import (
        Measure,
        baseline_score,
        evaluate,
        load_truth,
        summarize,
        supported_score,
    )
    from research.pair_matching.llah.fixed import Result, compare, fixed_summary
    from research.pair_matching.llah.matcher import Index, build_index, quantile_bins, support, word_centers


@pytest.mark.parametrize(("neighbors", "subset", "levels"), [(7, 6, 25), (8, 7, 7)])
def test_rotation_preserves_correspondences(neighbors: int, subset: int, levels: int) -> None:
    points = np.random.default_rng(42).random((100, 2))
    transformed = points[::-1] @ np.array([[0.0, -2.0], [2.0, 0.0]]) + 5.0
    bins = quantile_bins([points], neighbors, subset, levels)
    left = build_index(points, neighbors, subset, bins)
    right = build_index(transformed, neighbors, subset, bins)
    matched = support(left, right)
    assert len(matched) >= 95
    assert sorted(matched) == sorted(support(right, left))


def test_degenerate_spreads() -> None:
    blank = np.full((300, 400), 255, dtype=np.uint8)
    points = word_centers(blank)
    assert points.shape == (0, 2)
    empty = build_index(points, 7)
    collinear = np.column_stack((np.arange(12.0), np.zeros(12)))
    line = build_index(collinear, 7)
    assert not len(line.codes)
    assert not len(support(empty, line))
    with pytest.raises(ValueError, match="центров"):
        quantile_bins([points], 7, 6, 25)
    with pytest.raises(ValueError, match="Вырожденные"):
        quantile_bins([collinear], 7, 6, 25)


def test_matching_counts_each_word_once_and_excludes_equal_votes() -> None:
    keys = np.arange(6, dtype=np.int64).view("V8")
    a = Index(keys, np.array([0, 0, 0, 1, 1, 2]))
    b = Index(keys, np.array([0, 0, 1, 1, 2, 2]))
    # Три голоса за центр 0 дают одно соответствие. У центра 1 и у его кандидатов ничья.
    assert support(a, b).tolist() == [2]
    assert support(b, a).tolist() == [2]


def test_fixed_rules_have_inclusive_thresholds() -> None:
    keys = np.arange(13, dtype=np.int64).view("V8")
    index = Index(keys, np.array([0] * 6 + [1] * 7))
    assert supported_score(index, index) == (2, 1)
    row = {"covp_l": "0.19", "covp_r": "0.199", "cov_l": "0.499", "cov_r": "0"}
    assert not baseline_score(row)[2]
    assert baseline_score({**row, "covp_r": "0.2"})[2]
    assert baseline_score({**row, "cov_l": "0.5"})[2]
    rows = [
        Result("A", "a", "b", "lifted_page", 0.2, 0.0, 8, True),
        Result("A", "a", "c", "other", 0.2, 0.0, 7, True),
        Result("A", "b", "c", "other", 0.2, 0.0, 8, True),
        Result("A", "c", "d", "negative", 0.2, 0.0, 7, True),
        Result("B", "e", "f", "card", 0.0, 0.5, 0, True),
    ]
    report = {(r["issue"], r["method"]): r for r in fixed_summary(rows)}
    assert report["all", "llah"]["missed_lifted_page"] == 0
    assert report["all", "llah"]["missed_other"] == 1
    assert report["all", "llah"]["missed_card"] == 1
    assert report["all", "llah"]["false_positives"] == 0
    assert report["A", "akaze"]["false_positives"] == 1
    assert report["B", "akaze"]["false_positives"] == 0


def test_reciprocal_labels(tmp_path: Path) -> None:
    parts = tmp_path / "parts"
    parts.mkdir()
    table = parts / "issue.decisions.csv"
    frames = {f"x/{key}": {"path": f"/x/{key}", "sha256": key} for key in "abcd"}
    data = "path,sha256,pair,reason\n/x/a,a,b,lifted_page\n/x/b,b,a,lifted_page\n/x/c,c,d,redundant_card_shot\n"
    table.write_text(data, encoding="utf-8")
    with pytest.raises(ValueError, match="разметка"):
        load_truth(tmp_path, frames)
    table.write_text(data + "/x/d,d,c,binding_endpaper\n", encoding="utf-8")
    assert load_truth(tmp_path, frames) == {("x/a", "x/b"): "lifted_page", ("x/c", "x/d"): "card"}


def test_thresholds_use_all_issues_and_separate_cards() -> None:
    rows = [
        Measure("A", "a", "b", "lifted_page", 0.5, 0.5, True, 9, 9, 9, 9, 9),
        Measure("B", "c", "d", "card", 0.0, 0.5, True, 0, 0, 0, 0, 0),
        Measure("B", "d", "e", "negative", 0.0, 0.1, False, 9, 9, 9, 9, 9),
    ]
    report = {(r["issue"], r["method"], r["mode"]): r for r in summarize(rows)}
    assert report["all", "akaze", "v3"]["missed_cards"] == 0
    assert report["all", "n7", "all_lifted"]["false_positives"] == 1
    assert report["all", "n7", "all_lifted"]["missed_cards"] == 1
    assert report["all", "n7", "all_pairs"]["threshold"] == 0
    assert report["A", "n7", "zero_fp"]["threshold"] == 10
    assert report["A", "n7", "zero_fp"]["missed_lifted"] == 1
    assert report["all", "n7", "zero_fp"]["false_positives"] == 0


def test_evaluate_checks_source_and_scores_repeated_image(tmp_path: Path) -> None:
    blank = np.full((800, 2200), 255, dtype=np.uint8)
    page = blank.copy()
    rng = np.random.default_rng(42)
    for y in range(50, 750, 65):
        for x in range(50, 2050, 120):
            start = x + int(rng.integers(30))
            page[y : y + 16, start : start + 35] = 0
    (tmp_path / "parts").mkdir()
    (tmp_path / ".removed").mkdir()
    frames = ["key,path,sha256,issue"]
    decisions = ["path,sha256,pair,reason"]
    for name, image, partner in [("a.jpg", page, "b.jpg"), ("b.jpg", page, "a.jpg"), ("c.jpg", blank, "")]:
        path = tmp_path / name
        assert cv2.imwrite(str(path), image)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        frames.append(f"{name},{path},{digest},A")
        if partner:
            decisions.append(f"{path},{digest},{partner},lifted_page")
    (tmp_path / "b.jpg").rename(tmp_path / ".removed/b.jpg")
    (tmp_path / "frames.csv").write_text("\n".join(frames), encoding="utf-8")
    (tmp_path / "parts/A.decisions.csv").write_text("\n".join(decisions), encoding="utf-8")
    (tmp_path / "pairs.csv").write_text("kind,key_a,key_b\nwithin,a.jpg,b.jpg\nwithin,b.jpg,c.jpg\n", encoding="utf-8")
    baseline = tmp_path / "measures.csv"
    baseline.write_text(
        "key_a,key_b,cov_l,cov_r,covp_l,covp_r\nc.jpg,b.jpg,0,0,0,0\na.jpg,b.jpg,0,0,0,0.2\n", encoding="utf-8"
    )
    out = tmp_path / "out"
    evaluate(tmp_path, baseline, out, jobs=1)
    with (out / "scores.csv").open(encoding="utf-8") as stream:
        repeated, unrelated = csv.DictReader(stream)
    assert int(repeated["supported"]) >= 8
    assert repeated["akaze"] == "True"
    assert unrelated["supported"] == "0"
    assert unrelated["akaze"] == "False"
    fixed_out = tmp_path / "fixed"
    compare(tmp_path, baseline, fixed_out, jobs=1)
    with (fixed_out / "scores.csv").open(encoding="utf-8") as stream:
        first, second = csv.DictReader(stream)
    assert first["supported"] == repeated["supported"]
    assert first["llah"] == "True"
    assert second["llah"] == "False"
    (tmp_path / "other.csv").write_text("key_a,key_b\nb.jpg,a.jpg\n", encoding="utf-8")
    with pytest.raises(ValueError, match="дополнительная пара"):
        compare(tmp_path, baseline, fixed_out, jobs=1)
    (tmp_path / "a.jpg").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Изменён файл"):
        evaluate(tmp_path, baseline, out, jobs=1)
