"""Тесты маски закраса, картинок, отбора кадров и записи: на нарисованных кадрах."""

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from ocr_utils_2._review import Array  # noqa: E402
from ocr_utils_2.library_marks import lama_fill, preview, read_marks  # noqa: E402
from ocr_utils_2.library_marks.apply import apply_marks, undo  # noqa: E402
from ocr_utils_2.library_marks.model import Mark, MarkKind, MaskMode  # noqa: E402
from ocr_utils_2.library_marks.pick import pick_inventory  # noqa: E402
from ocr_utils_2.library_marks.refine import Outline, erase_mask, mask_pieces, pieces_mask  # noqa: E402
from ocr_utils_2.library_marks.tables import FrameMarks  # noqa: E402
from ocr_utils_2.spread_marks.apply import ApplyError  # noqa: E402
from ocr_utils_2.spread_marks.marks import file_sha256  # noqa: E402

PAPER = (225, 235, 238)
VIOLET = (170, 90, 120)
BLACK = (15, 15, 15)
RED = (50, 40, 180)
WIDTH, HEIGHT = 2600, 1200


def _stopped() -> Path | None:
    return None


def _bars(image: Array, x: int, y: int, count: int, colour: tuple[int, int, int], height: int = 40) -> Array:
    """Ряд вертикальных штрихов-«букв»; возвращает их маску."""
    drawn: Array = np.zeros(image.shape[:2], bool)
    for i in range(count):
        left = x + i * 24
        image[y : y + height, left : left + 8] = colour
        drawn[y : y + height, left : left + 8] = True
    return drawn


def _rect(x0: int, y0: int, x1: int, y1: int, mode: str = "ink") -> Outline:
    return Outline([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], mode)


@pytest.fixture
def paper() -> Array:
    sheet: Array = np.full((HEIGHT, WIDTH, 3), PAPER, np.uint8)
    return sheet


def test_ink_is_covered_with_margin_and_paper_is_left(paper: Array) -> None:
    ink = _bars(paper, 1000, 500, 10, VIOLET)
    mask = erase_mask(paper, [_rect(900, 400, 1400, 640)], [])
    assert mask[ink].all()
    assert not mask[410:440, 910:1390].any()
    assert not mask[:390].any()


@pytest.mark.parametrize("colour", [BLACK, RED])
def test_kept_print_under_stamp_is_untouched(paper: Array, colour: tuple[int, int, int]) -> None:
    stamp = _bars(paper, 1012, 500, 10, VIOLET)
    text = _bars(paper, 800, 500, 30, colour)
    mask = erase_mask(paper, [_rect(980, 480, 1300, 560)], [_rect(780, 494, 1560, 546)])
    assert not mask[text].any()
    assert mask[stamp & ~text].mean() > 0.6


def test_solid_keep_protects_everything_inside(paper: Array) -> None:
    text = _bars(paper, 1000, 500, 10, VIOLET)
    stamp = _bars(paper, 1000, 600, 10, VIOLET)
    mask = erase_mask(paper, [_rect(900, 400, 1400, 700)], [_rect(980, 490, 1300, 550, "solid")])
    assert not mask[text].any()
    assert mask[stamp].all()


def test_solid_mark_fills_the_outline(paper: Array) -> None:
    mask = erase_mask(paper, [_rect(900, 400, 1000, 500, "solid")], [])
    assert mask[410:490, 910:990].all()


def test_faint_mode_sees_what_ink_mode_misses(paper: Array) -> None:
    faint = _bars(paper, 1000, 500, 10, (212, 222, 225))
    assert not erase_mask(paper, [_rect(900, 400, 1400, 640)], [])[faint].any()
    assert erase_mask(paper, [_rect(900, 400, 1400, 640, "faint")], [])[faint].all()


def test_pieces_keep_holes_and_scale() -> None:
    mask = np.zeros((400, 600), bool)
    mask[100:300, 100:400] = True
    mask[150:250, 200:300] = False
    mask[320:350, 500:560] = True
    pieces = mask_pieces(mask)
    assert sorted(len(p) for p in pieces) == [1, 2]
    restored = pieces_mask(pieces, (600, 400))
    assert (restored != mask).mean() < 0.01
    assert not restored[200, 250]
    assert pieces_mask(pieces, (300, 200))[60, 60]


def test_fill_changes_only_masked_pixels(monkeypatch: pytest.MonkeyPatch, paper: Array) -> None:
    monkeypatch.setattr(lama_fill, "_net", lambda model, torch, window, hole: np.zeros_like(window))
    mask = np.zeros(paper.shape[:2], bool)
    mask[500:560, 1000:1200] = True
    out = lama_fill.fill(None, None, paper, mask)
    assert (out[~mask] == paper[~mask]).all()
    assert (out[530, 1100] == 0).all()


def test_group_boxes_merges_chains() -> None:
    assert preview.group_boxes([(0, 0, 10, 10), (18, 0, 30, 10), (8, 0, 20, 10), (50, 50, 60, 60)]) == [
        (0, 0, 30, 10),
        (50, 50, 60, 60),
    ]


def test_pick_inventory_reads_only_chosen_frames(tmp_path: Path) -> None:
    issue = tmp_path / "1990" / "01"
    issue.mkdir(parents=True)
    for n in range(1, 21):
        (issue / f"IMG_{n:04d}.jpg").write_bytes(b"broken")  # неотобранные кадры читать нельзя
    for n in (1, 2, 9, 20):
        cv2.imwrite(str(issue / f"IMG_{n:04d}.jpg"), np.zeros((10, 12, 3), np.uint8))
    picked = pick_inventory([tmp_path], head=2, tail=1, at=[9], per_sheet=3)
    assert [(r.n, Path(r.path).name) for r in picked] == [(n, f"IMG_{n:04d}.jpg") for n in (1, 2, 9, 20)]
    assert [r.sheet for r in picked] == ["1990_01__01.jpg"] * 3 + ["1990_01__02.jpg"]


@pytest.fixture
def frame(tmp_path: Path, paper: Array) -> FrameMarks:
    _bars(paper, 1000, 500, 10, VIOLET)
    path = tmp_path / "IMG_0001.jpg"
    cv2.imwrite(str(path), paper)
    points = [(0.35, 0.35), (0.55, 0.35), (0.55, 0.55), (0.35, 0.55)]
    mark = Mark(kind=MarkKind.LIBRARY_STAMP, mode=MaskMode.INK, points=points, comment="штамп")
    return FrameMarks(path, file_sha256(path), [mark], [], ["claude-sonnet-5-6"], "2026-12-25")


def test_apply_writes_pieces_and_undo_removes(frame: FrameMarks, tmp_path: Path) -> None:
    log = tmp_path / "log" / "a.jsonl"
    assert apply_marks([frame], log, sync_root=_stopped).count("done") == 1
    record = read_marks(frame.path).record
    assert record is not None
    assert pieces_mask(record.pieces, (WIDTH, HEIGHT))[520, 1004]
    assert record.decider == "claude-sonnet-5-6"
    undo(log, sync_root=_stopped)
    assert read_marks(frame.path).record is None


def test_clean_frame_clears_old_sidecar(frame: FrameMarks, tmp_path: Path) -> None:
    log = tmp_path / "a.jsonl"
    apply_marks([frame], log, sync_root=_stopped)
    apply_marks([FrameMarks(frame.path, frame.sha256)], log, sync_root=_stopped)
    assert read_marks(frame.path).record is None


def test_apply_skips_changed_frame_and_dry_run_writes_nothing(frame: FrameMarks, tmp_path: Path) -> None:
    log = tmp_path / "a.jsonl"
    assert apply_marks([frame], log, dry_run=True).count("planned") == 1
    frame.sha256 = "0" * 64
    assert apply_marks([frame], log, sync_root=_stopped).count("skipped") == 1
    assert read_marks(frame.path).record is None


def test_empty_mask_is_a_failure(frame: FrameMarks, tmp_path: Path) -> None:
    points = [(0.7, 0.7), (0.8, 0.7), (0.8, 0.8)]
    frame.marks = [Mark(kind=MarkKind.PENCIL, points=points, comment="пусто")]
    report = apply_marks([frame], tmp_path / "a.jsonl", sync_root=_stopped)
    assert report.count("failed") == 1
    assert "пустая" in report.outcomes[0].detail


def test_apply_refuses_while_daemon_runs(frame: FrameMarks, tmp_path: Path) -> None:
    with pytest.raises(ApplyError):
        apply_marks([frame], tmp_path / "a.jsonl", sync_root=lambda: tmp_path)


def test_preview_draws_group_and_frame(frame: FrameMarks, tmp_path: Path) -> None:
    lines = preview.preview_frames([frame], tmp_path / "out", lama=False)
    assert len(lines) == 2
    assert all(Path(line).is_file() for line in lines)


def test_preview_warns_about_empty_outline(frame: FrameMarks, tmp_path: Path) -> None:
    points = [(0.7, 0.7), (0.8, 0.7), (0.8, 0.8)]
    frame.marks.append(Mark(kind=MarkKind.PENCIL, points=points, comment="пусто"))
    lines = preview.preview_frames([frame], tmp_path / "out", lama=False)
    assert any("ВНИМАНИЕ" in line for line in lines)


def test_bluish_black_print_on_coloured_cover_is_kept(paper: Array) -> None:
    """На голубой обложке чёрные буквы сняты с синевой: порог цветности меряется по строке."""
    paper[:] = (215, 190, 150)
    text = _bars(paper, 800, 500, 30, (62, 30, 22))
    mask = erase_mask(paper, [_rect(1200, 440, 1500, 560)], [_rect(780, 494, 1560, 546)])
    assert not mask[text].any()


def test_preview_enlarges_kept_lines(frame: FrameMarks, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(preview, "run_lama", lambda pairs: [image for image, _ in pairs])
    plain = cv2.imread(preview.preview_frames([frame], tmp_path / "a")[0])
    points = [(0.3, 0.42), (0.5, 0.42), (0.5, 0.45), (0.3, 0.45)]
    frame.keeps = [Mark(kind=None, points=points, comment="строка")]
    with_line = cv2.imread(preview.preview_frames([frame], tmp_path / "b")[0])
    assert with_line.shape[0] > plain.shape[0]
