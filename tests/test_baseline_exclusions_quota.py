"""Чтение остатка лимита у разных ИИ-движков (без запуска самих движков)."""

from __future__ import annotations

import json

from click.testing import CliRunner
import pytest

from ocr_utils_2.baseline_exclusions import quota
from ocr_utils_2.baseline_exclusions.cli import main
from ocr_utils_2.baseline_exclusions.quota import QuotaError, QuotaWindow

CLAUDE = """You are currently using your subscription to power your Claude Code usage

Current session: 4% used · 4h 7m of 5h · resets Dec 25, 2:10am (Europe/Berlin)
Current week (all models): 11% used · day 3 of 7 · resets Dec 29, 7pm (Europe/Berlin)

  52%  Turn off skills you don't use
"""


def codex_answer(used: object = 77, resets_at: int = 2000) -> dict[str, object]:
    primary = {"usedPercent": used, "windowDurationMins": 10080, "resetsAt": resets_at}
    return {"rateLimitsByLimitId": {"codex": {"primary": primary, "secondary": None}}}


def test_claude_reports_left_not_used() -> None:
    windows = quota.parse_claude(CLAUDE)
    assert [(w.window, w.left, w.group) for w in windows] == [("5h", 96, ""), ("weekly", 89, "all models")]
    assert windows[0].resets == "Dec 25, 2:10am (Europe/Berlin)"


def test_codex_window_by_duration() -> None:
    (window,) = quota.parse_codex(codex_answer(), now=1000)
    assert (window.window, window.left, window.group) == ("weekly", 23, "codex")


def test_codex_stale_snapshot_is_error() -> None:
    with pytest.raises(QuotaError, match="устарел"):
        quota.parse_codex(codex_answer(resets_at=1000), now=1000)


@pytest.mark.parametrize("used", [None, "много", 101, -1, float("nan")])
def test_bad_percent_is_error(used: object) -> None:
    with pytest.raises(QuotaError):
        quota.parse_codex(codex_answer(used), now=1000)


def test_agy_groups() -> None:
    buckets = [{"window": "weekly", "remaining_fraction": 1}, {"window": "5h", "remaining_fraction": 0.25}]
    text = json.dumps({"command": {"data": {"groups": [{"name": "Gemini Models", "buckets": buckets}]}}})
    assert [(w.window, w.left) for w in quota.parse_agy(text)] == [("weekly", 100), ("5h", 25)]


def test_agy_unknown_answer_is_error() -> None:
    with pytest.raises(QuotaError):
        quota.parse_agy("not json")


def test_missing_window_is_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(quota.READERS, "codex", lambda: [QuotaWindow("codex", "weekly", 23, "codex")])
    with pytest.raises(QuotaError, match="weekly"):
        quota.read_quota("codex", window="5h")


@pytest.mark.parametrize(("left", "code"), [(6, 0), (5, 3), (0, 3)])
def test_cli_reserve(left: float, code: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(quota.READERS, "claude", lambda: [QuotaWindow("claude", "5h", left)])
    result = CliRunner().invoke(main, ["quota", "--engine", "claude", "--window", "5h", "--reserve", "5"])
    assert result.exit_code == code, result.output


def test_cli_read_failure_is_not_success(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> list[QuotaWindow]:
        raise QuotaError("нет ответа")

    monkeypatch.setitem(quota.READERS, "claude", broken)
    assert CliRunner().invoke(main, ["quota"]).exit_code == 1
