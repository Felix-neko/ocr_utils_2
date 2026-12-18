"""Тесты git-хука commit-msg (scripts/git_hooks/strip_ai_attribution.py): вызывается так же, как его вызывает git."""

from pathlib import Path
import subprocess
import sys

import pytest

HOOK = Path(__file__).resolve().parents[1] / "scripts" / "git_hooks" / "strip_ai_attribution.py"
SUBJECT = "Добавить модуль"
BODY = "Подробности изменения."


def run_hook(message_file: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(HOOK), str(message_file)], capture_output=True, text=True, check=False, timeout=60
    )


@pytest.mark.parametrize(
    "line",
    [
        "Co-Authored-By: Claude <noreply@anthropic.com>",
        "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
        "co-authored-by: Claude Sonnet 5.5 (1M context) <someone@example.com>",
        "Co-authored-by: Codex <noreply@openai.com>",
        "Co-authored-by: Cursor <cursoragent@cursor.com>",
        "Co-authored-by: Copilot <175728472+Copilot@users.noreply.github.com>",
        "Claude-Session: https://claude.ai/code/session_01ABC",
        "Session-Id: 0f3c-77",
        "https://claude.ai/code/session_01ABC",
        "🤖 Generated with [Claude Code](https://claude.com/claude-code)",
        "Generated with Codex",
    ],
)
def test_attribution_line_is_removed(tmp_path: Path, line: str) -> None:
    message_file = tmp_path / "COMMIT_EDITMSG"
    message_file.write_text(f"{SUBJECT}\n\n{BODY}\n\n{line}\n", encoding="utf-8")

    result = run_hook(message_file)

    assert result.returncode == 0, result.stderr
    assert message_file.read_text(encoding="utf-8") == f"{SUBJECT}\n\n{BODY}\n"
    assert line in result.stdout


@pytest.mark.parametrize(
    "line",
    [
        "Co-Authored-By: Felix Neko <felix@example.com>",
        "Co-Authored-By: Claude Monet <monet@example.com>",
        "Обновить хуки для Claude Code и Codex",
        "Убрать строку Co-Authored-By: Claude из старых коммитов",
        "Session: handle expired tokens",
        "+Co-Authored-By: Claude <noreply@anthropic.com>",
    ],
)
def test_other_lines_are_kept(tmp_path: Path, line: str) -> None:
    message = f"Заголовок\n\n{line}\n"
    message_file = tmp_path / "COMMIT_EDITMSG"
    message_file.write_text(message, encoding="utf-8")

    result = run_hook(message_file)

    assert result.returncode == 0, result.stderr
    assert message_file.read_text(encoding="utf-8") == message
    assert result.stdout == ""


def test_human_coauthor_survives_next_to_agent(tmp_path: Path) -> None:
    human = "Co-Authored-By: Felix Neko <felix@example.com>"
    message_file = tmp_path / "COMMIT_EDITMSG"
    message_file.write_text(f"Заголовок\n\n{human}\nCo-Authored-By: Claude <noreply@anthropic.com>\n", encoding="utf-8")

    run_hook(message_file)

    assert message_file.read_text(encoding="utf-8") == f"Заголовок\n\n{human}\n"


def test_missing_argument_is_an_error() -> None:
    result = subprocess.run([sys.executable, str(HOOK)], capture_output=True, text=True, check=False, timeout=60)
    assert result.returncode == 2
