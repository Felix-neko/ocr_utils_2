"""Тесты git-хука pre-commit (scripts/git_hooks/check_status_fresh.py) на настоящем временном репозитории."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

HOOK = Path(__file__).resolve().parents[1] / "scripts" / "git_hooks" / "check_status_fresh.py"
STATUS = "docs/status.md"
RECORD = "research/deskew/README.md"


def run(repo: Path, *command: str) -> subprocess.CompletedProcess[str]:
    # Без GIT_*: если тесты запущены из git-хука, эти переменные указывают на настоящий репозиторий
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    return subprocess.run(command, cwd=repo, env=env, capture_output=True, text=True, check=False, timeout=60)


def stage(repo: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        file = repo / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
    assert run(repo, "git", "add", "-A").returncode == 0


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    assert run(tmp_path, "git", "init", "-q").returncode == 0
    stage(tmp_path, {STATUS: "| `deskew` | в работе |\n| `binarize` | идея |\n", RECORD: "v1\n"})
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
    assert run(tmp_path, "git", *identity, "commit", "-q", "--no-verify", "-m", "init").returncode == 0
    return tmp_path


def run_hook(repo: Path) -> subprocess.CompletedProcess[str]:
    return run(repo, sys.executable, str(HOOK))


@pytest.mark.parametrize(
    "files",
    [
        {RECORD: "v2\n"},
        {"research/deskew/заметки.py": "x = 1\n"},
        # статус изменён, но про другое направление
        {RECORD: "v2\n", STATUS: "| `deskew` | в работе |\n| `binarize` | в работе |\n"},
        {RECORD: "v2\n", STATUS: "| `deskew` | в работе |\n| `binarize` | идея |\n| `deskew_v2` | идея |\n"},
    ],
)
def test_research_change_without_status_is_blocked(repo: Path, files: dict[str, str]) -> None:
    stage(repo, files)

    result = run_hook(repo)

    assert result.returncode == 1, result
    assert "меняет направления: deskew," in result.stdout


def test_deleted_direction_is_blocked(repo: Path) -> None:
    (repo / RECORD).unlink()
    stage(repo, {})
    assert run_hook(repo).returncode == 1


def test_unstaged_status_does_not_count(repo: Path) -> None:
    stage(repo, {RECORD: "v2\n"})
    (repo / STATUS).write_text("| `deskew` | заморожено |\n", encoding="utf-8")
    assert run_hook(repo).returncode == 1


@pytest.mark.parametrize(
    "files",
    [
        {},
        {RECORD: "v2\n", STATUS: "| `deskew` | заморожено |\n| `binarize` | идея |\n"},
        {"src/module.py": "x = 1\n"},
        {"research/README.md": "правила\n", "research/_template/README.md": "шаблон\n"},
    ],
)
def test_other_commits_pass(repo: Path, files: dict[str, str]) -> None:
    stage(repo, files)
    result = run_hook(repo)
    assert result.returncode == 0, result
