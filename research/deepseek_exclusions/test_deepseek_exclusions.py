"""Тесты цикла разметки без сети: ``uv run ... pytest research/deepseek_exclusions``."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import pytest
from research.deepseek_exclusions.agent import Variant, mark_frame, parse_regions, widen_circle
from research.deepseek_exclusions.messages import (
    ActualBudget,
    Effort,
    MessagesClient,
    Reply,
    Usage,
    image_block,
    parse_usage,
)
from research.deepseek_exclusions.refine import grow_region
from research.deepseek_exclusions.score import frame_name, score_frames, summarize
from research.deepseek_exclusions.staged import mark_staged
from research.deepseek_exclusions.verify import Finding, Problem, is_caught, make_cases
from research.deepseek_layout.client import BudgetExceededError, BudgetGuard, DeepSeekError

from ocr_utils_2.baseline_exclusions.compare import Agreement
from ocr_utils_2.baseline_exclusions.model import Region, RegionKind

ZONE = {"kind": "slanted_line", "points": [[0.1, 0.1], [0.3, 0.1], [0.3, 0.2]], "comment": "угол"}


class FakeSender:
    """Отдаёт заранее заданные ответы и запоминает запросы."""

    def __init__(self, *turns: list[tuple[str, dict[str, Any]]], stop: str = "tool_use") -> None:
        self.turns = list(turns)
        self.stop = stop
        self.payloads: list[dict[str, Any]] = []

    def send(self, payload: dict[str, Any], tag: str, seed: int = 0) -> Reply:
        self.payloads.append(json.loads(json.dumps(payload)))
        calls = self.turns.pop(0) if self.turns else []
        content = [{"type": "tool_use", "id": f"c{i}", "name": n, "input": a} for i, (n, a) in enumerate(calls)]
        return Reply(content, self.stop, Usage(10, 0, 5, 0.001), False)


@pytest.fixture
def frame(tmp_path: Path) -> Path:
    path = tmp_path / "secret_folder" / "IMG_0001.jpg"
    path.parent.mkdir()
    cv2.imwrite(str(path), np.full((600, 800, 3), 230, np.uint8))
    return path


def test_loop_views_submits_and_finishes(frame: Path, tmp_path: Path) -> None:
    sender = FakeSender([("view", {"box": [0, 0, 0.4, 0.4]})], [("submit", {"regions": [ZONE]})], [("finish", {})])
    outcome = mark_frame(sender, frame, tmp_path / "work", Variant("t", Effort.OFF))
    assert (outcome.valid, outcome.stop, outcome.steps, len(outcome.regions)) == (True, "finish", 3, 1)
    assert outcome.images == 4  # кадр, вырез, оверлей, вырез зоны
    results = sender.payloads[2]["messages"][-1]["content"][0]["content"]
    assert [b["type"] for b in results] == ["text", "image", "text", "image"]


def test_bad_zone_is_returned_to_model(frame: Path, tmp_path: Path) -> None:
    bad = {**ZONE, "points": [[0.1, 0.1], [1.3, 0.1], [0.3, 0.2]]}
    sender = FakeSender([("submit", {"regions": [bad]})], [("submit", {"regions": [ZONE]})], [("finish", {})])
    outcome = mark_frame(sender, frame, tmp_path / "work", Variant("t", Effort.OFF))
    assert "zone 1" in sender.payloads[1]["messages"][-1]["content"][0]["content"][0]["text"]
    assert len(outcome.regions) == 1


def test_step_limit_and_silence(frame: Path, tmp_path: Path) -> None:
    views = [[("view", {"box": [0, 0, 1, 1]})]] * 5
    outcome = mark_frame(FakeSender(*views), frame, tmp_path / "a", Variant("t", Effort.OFF, max_steps=3))
    assert (outcome.steps, outcome.valid, outcome.stop) == (3, False, "steps")
    silent = mark_frame(FakeSender(stop="end_turn"), frame, tmp_path / "b", Variant("t", Effort.OFF))
    assert (silent.steps, silent.valid, silent.stop) == (2, False, "silent")


def test_file_names_do_not_leave_the_machine(frame: Path, tmp_path: Path) -> None:
    sender = FakeSender([("submit", {"regions": []})], [("finish", {})])
    mark_frame(sender, frame, tmp_path / "work", Variant("t", Effort.OFF))
    sent = json.dumps(sender.payloads, ensure_ascii=False)
    assert "secret_folder" not in sent
    assert "IMG_0001" not in sent


def test_parse_regions_accepts_json_string_and_rejects_logo() -> None:
    regions, errors = parse_regions(json.dumps([ZONE]))
    assert (len(regions), errors) == (1, [])
    assert parse_regions([{**ZONE, "kind": "logo"}])[1] == ["zone 1: small logos are not marked"]


def _client(tmp_path: Path, handler: Any, max_usd: float = 1.0) -> MessagesClient:
    http = httpx.Client(transport=httpx.MockTransport(handler))
    guard = BudgetGuard(tmp_path / "spend.jsonl", max_usd)
    return MessagesClient("key", guard, tmp_path / "cache", http, sleep=lambda _: None)


def test_client_retries_caches_and_separates_seeds(tmp_path: Path) -> None:
    codes = [503, 200, 200]

    def handler(request: httpx.Request) -> httpx.Response:
        body = {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "usage": {"output_tokens": 9}}
        return httpx.Response(codes.pop(0), json=body)

    client = _client(tmp_path, handler)
    assert not client.send({"a": 1}, "t").cached
    assert client.send({"a": 1}, "t").cached
    assert not client.send({"a": 1}, "t", seed=1).cached
    assert codes == []


def test_client_stops_on_budget_and_bad_request(tmp_path: Path) -> None:
    with pytest.raises(DeepSeekError, match="HTTP 400"):
        _client(tmp_path, lambda _: httpx.Response(400, text="no")).send({}, "t")
    with pytest.raises(BudgetExceededError):
        _client(tmp_path, lambda _: httpx.Response(200), max_usd=0.0).send({}, "t")


def test_usage_and_summary() -> None:
    usage = parse_usage({"input_tokens": 1_000_000, "cache_read_input_tokens": 1_000_000, "output_tokens": 1_000_000})
    assert usage.usd_peak == pytest.approx(0.30 + 0.006 + 1.20)
    score = summarize({"a": Agreement(0.5, 4, 3, 5, 4, ("м",), ("л",)), "b": Agreement(1.0, 0, 0, 0, 0, (), ())})
    assert (score.recall, score.extra, score.iou) == (0.75, pytest.approx(0.2), 0.5)


def test_images_are_uploaded_once_and_deleted(tmp_path: Path) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            seen.append("delete")
            return httpx.Response(200, json={})
        if request.url.path.endswith("/files"):
            seen.append("upload")
            return httpx.Response(200, json={"id": "f1"})
        source = json.loads(request.content)["messages"][0]["content"][0]["source"]
        seen.append(str(source))
        return httpx.Response(200, json={"content": [], "usage": {}})

    path = tmp_path / "a.jpg"
    cv2.imwrite(str(path), np.zeros((50, 50, 3), np.uint8))
    client = _client(tmp_path, handler)
    message = {"messages": [{"role": "user", "content": [image_block(path)]}]}
    client.send(message, "t")
    client.send(message, "t", seed=1)
    client.close()
    reference = "{'type': 'file', 'file_id': 'f1'}"
    assert seen == ["upload", reference, reference, "delete"]


def test_staged_outlines_each_object_and_honours_reject(frame: Path, tmp_path: Path) -> None:
    rules = tmp_path / "rules.md"
    rules.write_text("правила", encoding="utf-8")
    item = {"kind": "slanted_line", "box": [0.1, 0.1, 0.3, 0.2], "comment": "угол"}

    class ByTag(FakeSender):
        """Обводка идёт параллельно, поэтому ответ зависит от объекта, а не от порядка."""

        def send(self, payload: dict[str, Any], tag: str, seed: int = 0) -> Reply:
            first = payload["messages"][0]["content"][0]["text"]
            turn = len(payload["messages"])
            if tag.startswith("find"):
                calls = [("list_objects", {"objects": [item, {**item, "comment": "ровная строка"}]})]
            elif "ровная" in first:
                calls = [("reject", {"reason": "ровно"})]
            else:
                calls = [("outline", {"points": ZONE["points"]})] if turn == 1 else [("accept", {})]
            content = [{"type": "tool_use", "id": "c", "name": n, "input": a} for n, a in calls]
            return Reply(content, "tool_use", Usage(1, 0, 1, 0.001), False)

    outcome = mark_staged(ByTag(), frame, tmp_path / "work", Effort.OFF, Effort.OFF, 0, rules)
    assert (outcome.valid, outcome.steps, [r.comment for r in outcome.regions]) == (True, 4, ["угол"])


def test_grow_region_covers_original_with_margin() -> None:
    region = Region(kind=RegionKind.OTHER, points=[(0.2, 0.2), (0.4, 0.2), (0.4, 0.4), (0.2, 0.4)], comment="к")
    grown = grow_region(region, (4000, 3000), 0.01)
    xs, ys = [p[0] for p in grown.points], [p[1] for p in grown.points]
    assert (min(xs), max(xs)) == pytest.approx((0.19, 0.41), abs=0.002)
    assert (min(ys), max(ys)) == pytest.approx((0.2 - 0.01 * 4 / 3, 0.4 + 0.01 * 4 / 3), abs=0.002)


def test_widen_circle_moves_points_outward_in_pixels() -> None:
    circle = [(0.5 + 0.1 * math.cos(a), 0.5 + 0.2 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 16, False)]
    wide = widen_circle(circle, (2000, 1000), 0.01)
    assert wide[0][0] == pytest.approx(0.61, abs=1e-6)
    assert wide[4][1] == pytest.approx(0.72, abs=1e-6)


def test_verifier_cases_and_matching(frame: Path) -> None:
    regions = [
        Region(kind=RegionKind.OTHER, points=[(x, y), (x + 0.1, y), (x + 0.1, y + 0.05)], comment="з")
        for x, y in ((0.2, 0.25), (0.6, 0.3), (0.3, 0.7))
    ]
    cases = make_cases({frame: regions}, per_problem=2, clean=1)
    by_problem = {p: [c for c in cases if c.problem is p] for p in Problem}
    assert {p.value: len(c) for p, c in by_problem.items()} == {"missed": 2, "shifted": 2, "extra": 2, "none": 1}
    assert [len(c.regions) for c in cases] == [2, 2, 3, 3, 4, 4, 3]
    case = by_problem[Problem.MISSED][0]
    assert case.box is not None
    assert is_caught(case, [Finding(Problem.MISSED, case.box, "")])
    assert not is_caught(case, [Finding(Problem.EXTRA, case.box, "")])
    assert not is_caught(case, [Finding(Problem.MISSED, (0.9, 0.9, 0.95, 0.95), "")])


def test_actual_budget_counts_current_tariff(tmp_path: Path) -> None:
    log = tmp_path / "spend.jsonl"
    log.write_text('{"cost_usd_peak": 2.0, "cost_usd_est": 1.0}\n', encoding="utf-8")
    assert ActualBudget(log, 5.0).spent_usd == 1.0


def test_same_file_name_in_two_issues_is_scored_twice(tmp_path: Path) -> None:
    paths = [tmp_path / "1978" / "11 оплачено" / "IMG_0350.jpg", tmp_path / "1980" / "03 оплачено" / "IMG_0350.jpg"]
    for path in paths:
        path.parent.mkdir(parents=True)
        cv2.imwrite(str(path), np.full((300, 400, 3), 255, np.uint8))
    zone = Region(
        kind=RegionKind.SLANTED_TEXT, points=[(0.1, 0.1), (0.5, 0.1), (0.5, 0.5), (0.1, 0.5)], comment="штамп"
    )

    score, by_frame = score_frames(
        {p: [zone] for p in paths}, {paths[0]: [zone]}, ("эталон", "модель"), tmp_path / "out"
    )

    assert (score.frames, score.zones, score.recall) == (2, 2, 0.5)
    assert set(by_frame) == {frame_name(p) for p in paths}
