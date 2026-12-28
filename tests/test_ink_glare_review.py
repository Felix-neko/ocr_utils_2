"""Дефекту нужны координаты, сомнение не подтверждает разрыв."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from ocr_utils_2.baseline_exclusions.quota import QuotaError, QuotaWindow

pytest.importorskip("scipy")
with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from ink_glare import word_review as wr  # type: ignore[import-not-found]


def test_review_quota_stop_and_resume(monkeypatch: pytest.MonkeyPatch) -> None:
    week = "2027-01-04"
    windows = [QuotaWindow("codex", "weekly", 78, "codex", week + "T01:02+01:00")]
    monkeypatch.setattr(wr, "read_quota", lambda engine: windows)
    with pytest.raises(QuotaError):
        wr.quota(wr.ReviewLimit(week))
    limit = wr.ReviewLimit(week, 50)
    assert wr.quota(limit) == 78
    with pytest.raises(ValueError, match="Остаток недельной квоты"):
        wr.ReviewLimit(week, 49)
    windows.append(QuotaWindow("codex", "5h", 15, "codex"))
    with pytest.raises(QuotaError):
        wr.quota(limit)
    windows[:] = [QuotaWindow("codex", "weekly", 50, "codex", week)]
    with pytest.raises(QuotaError):
        wr.quota(limit)
    windows[:] = [QuotaWindow("codex", "weekly", 99, "codex", "2027-01-11")]
    with pytest.raises(QuotaError):
        wr.quota(limit)
    windows.clear()
    with pytest.raises(QuotaError):
        wr.quota(limit)


def test_cached_vote_is_reused_without_quota(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wr, "read_quota", lambda engine: pytest.fail("Обращение к счётчику при чтении кеша"))
    card, dest = tmp_path / "card.png", tmp_path / "vote.json"
    Image.new("RGB", (20, 20)).save(card)
    prompt = "Проверь вырезку"
    token = sha256(prompt.encode() + card.read_bytes()).hexdigest()
    dest.write_text(json.dumps({"hash": token, "answers": [["?"]]}))
    limit = wr.ReviewLimit("2027-01-04", 50)
    assert wr.ask([card], [1], prompt, dest, limit) == [["?"]]
    with pytest.raises(ValueError, match="Изменилась карточка"):
        wr.ask([card], [1], prompt + "!", dest, limit)


def test_confirm_all() -> None:
    assert wr.queue(["l"] * 8 + ["?", ""]) == list(range(9))
    assert wr.resolve(["m", "", ""]) == ""
    assert wr.resolve(["", "l", "l"]) == "l"
    assert wr.resolve(["l", "?", ""]) == "?"
    assert wr.resolve(["l", ""]) == "?"


def test_evidence() -> None:
    assert wr.parse("l ю@75:справа", True) == "l"
    assert wr.parse("m д@20:ножка ж@90:центр", True) == "m"
    for bad in ["m", "l ж@120:край", "m ю@75:справа"]:
        with pytest.raises(ValueError, match=r".+"):
            wr.parse(bad, True)


def test_page_class_and_losses() -> None:
    with pytest.MonkeyPatch.context() as paths:
        paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
        from ink_glare import review_compare as rc
    words = [({"id": "p", "rank": i, "box": [i * 150, 10, 140, 45]}, "l", "l ю@75:дуга") for i in range(5)]
    assert rc.page_level(words) == "high"
    assert rc.page_level(words[:2]) == "medium"
    assert rc.page_level([words[0], ({"id": "p", "rank": 5, "box": [68, 10, 58, 45]}, "l", "l ю@63:дуга")]) == "low"
    assert rc.page_level([(words[0][0], "?", "?")]) == "uncertain"
    assert rc.score({"a": "?"}, {"a": "l"})["fn"] == 1


def test_guard_keeps_uncertain_and_fragile() -> None:
    with pytest.MonkeyPatch.context() as paths:
        paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
        from ink_glare import review_guard as rg
    assert rg.allow_clear((7, 7, 7), ["", ""])
    assert not rg.allow_clear((6, 7, 7), ["", ""])
    assert not rg.allow_clear((7, 7, 7), ["", "?"])
    assert not rg.allow_clear((7, 7, 7), ["", "l"])
    assert not rg.allow_clear((7, 7, 7), [""])


def test_veto_even_if_component_counts_are_stable() -> None:
    with pytest.MonkeyPatch.context() as paths:
        paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
        from ink_glare import review_guard as rg
    gray = np.full((52, 100), 255, np.uint8)
    gray[12:46, 20:40] = 0
    gray[16:42, 24:36] = 255
    gray[12:46, 53:58] = 0
    assert rg.veto(gray) == ""
    gray[12:16, 29:31] = 95
    assert rg.components(gray) == (2, 2, 2)
    assert rg.veto(gray) == "замыкание просвета"
    gray[12:16, 29:31] = 190
    assert rg.components(gray) == (2, 2, 2)
    assert rg.veto(gray) == "замыкание просвета"
    gray[12:16, 29:31] = 0
    gray[19:22, 53:58] = 255
    assert rg.components(gray) == (3, 3, 3)
    assert rg.veto(gray) == "отдельная часть внутри строки"
    gray[12:19, 53:58] = 255
    gray[1:4, 53:58] = 0
    assert rg.veto(gray) == ""


def test_export_keeps_unfinished_queue_and_worst_side(tmp_path: Path) -> None:
    with pytest.MonkeyPatch.context() as paths:
        paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
        from ink_glare import review_compare, review_data, review_export, review_guard
    src = tmp_path / "source.jpg"
    Image.new("RGB", (240, 150), "white").save(src)
    batch = tmp_path / "batch0000"
    (tmp_path / "raw").mkdir()
    batch.mkdir()
    (batch / "raw").symlink_to(tmp_path / "raw")
    rows = [
        dict(src=str(src), id=f"sample__{s}", rank=1, box=[0, 0, 90, 36], old="h") for s in ["left", "right", "unseen"]
    ]
    review_data.save(tmp_path / "rows.json", rows)
    review_data.save(batch / "rows.json", rows[:2])
    a, b = map(review_data.key, rows[:2])
    for k in (a, b):
        Image.new("RGB", (90, 72), "white").save(tmp_path / "raw" / (k + ".png"))
    for name in ["new", "detail", "judge"]:
        (batch / name).mkdir()
        review_data.save(batch / name / "results.json", {a: "", b: "h" if name == "new" else "h д@55:низ"})
    review_compare.report(batch, False)
    review_guard.guard(batch, False)
    out = tmp_path / "export"
    stats = review_export.export(tmp_path, out, confirmed=True)
    assert stats["sides"] == {"clean": 1, "high": 1}
    assert stats["pending"] == 1
    assert stats["frames"] == {"high": 1}
    assert stats["verified_only"] == {"none": 1, "high": 1}
    assert stats["verified_frames"] == {"high": 1}
    confirmed = out / review_export.CONFIRMED
    assert (confirmed / "high/симлинки/sample__source.jpg").resolve(strict=True) == src
    assert list(confirmed.glob("*/вырезки/*.png")) == [confirmed / "high/вырезки/sample__right.png"]
    sides = review_data.read_csv(out / "стороны.csv")
    assert sides[0]["confirmed_crop"] == ""
    assert sides[1]["confirmed_crop"] == f"{review_export.CONFIRMED}/high/вырезки/sample__right.png"
    assert (out / "high/симлинки/sample__source.jpg").resolve(strict=True) == src
    assert review_data.read_csv(out / "осталось.csv")[0]["id"] == rows[2]["id"]
    assert len(list(out.glob("*/вырезки/*.png"))) == 2
    with pytest.raises(ValueError, match="пустой"):
        review_export.export(tmp_path, out)
    review_export.table(tmp_path / "context.csv", [{"key": b, "box": "[0,0,90,36]", "reason": "Рисунок"}])
    revised = review_export.export(
        tmp_path, tmp_path / "revised", confirmed=True, context_reserve=tmp_path / "context.csv"
    )
    assert revised["sides"] == stats["sides"]
    assert revised["verified_only"] == {"none": 2}
    assert revised["verified_frames"] == {}
    assert revised["context_reserve"] == 1
    assert revised["words"] == {"cleared": 1, "retained": 1}
    assert review_data.read_csv(batch / "protected.csv")[1]["action"] == "verified"
    review_export.table(tmp_path / "stale.csv", [{"key": b, "box": "[0,1,90,36]", "reason": "Рисунок"}])
    with pytest.raises(ValueError, match="рамка"):
        review_export.export(tmp_path, tmp_path / "wrong", context_reserve=tmp_path / "stale.csv")


def test_link_frames_only_uses_the_selected_level(tmp_path: Path) -> None:
    with pytest.MonkeyPatch.context() as paths:
        paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
        from ink_glare import review_export
    source = tmp_path / "source.jpg"
    source.touch()
    rows = [
        {"src": str(source), "id": "1991-10__source__left", "level": "high", "verified_only": "none"},
        {"src": str(source), "id": "1991-10__source__right", "level": "high", "verified_only": "medium"},
    ]
    (tmp_path / "medium/симлинки").mkdir(parents=True)
    assert review_export.link_frames(tmp_path, rows, "verified_only") == {"medium": 1}
    assert (tmp_path / "medium/симлинки/1991-10__source.jpg").resolve(strict=True) == source


def test_batch_refreshes_old_guard_without_visual_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.MonkeyPatch.context() as paths:
        paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
        from ink_glare import review_batch, review_data, review_guard
    batch = tmp_path / "batch0000"
    batch.mkdir()
    row = {"id": "p", "rank": 1, "box": [0, 0, 80, 45], "old": ""}
    review_data.save(tmp_path / "ready.json", 1)
    review_data.save(tmp_path / "rows.json", [row])
    review_data.save(batch / "rows.json", [row])
    review_data.save(batch / "guard.json", {"version": 2})
    review_data.save(batch / "final.json", {review_data.key(row): ""})
    for mode in ("detail", "judge"):
        (batch / mode).mkdir()
        review_data.save(batch / mode / "results.json", {})
    monkeypatch.setattr(review_batch, "details", lambda *args: pytest.fail("Повторный визуальный отсмотр"))
    review_batch.process(tmp_path, 1, wr.ReviewLimit("2027-01-04", 50))
    assert review_data.load(batch / "guard.json")["version"] == review_guard.GUARD_VERSION
    assert review_data.load(batch / "protected_levels.json") == {"p": "clean"}
