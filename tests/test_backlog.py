"""Тесты списка задач: scripts/git_hooks/backlog.py, напоминание в hooks.py и формат docs/backlog.md."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = "scripts/git_hooks/backlog.py"
BACKLOG = "docs/backlog.md"
CODE = "research/deskew/run.py"
TASK = "- [ ] `deskew` — проверить на газетах\n"
HEADER = "# Задачи\n\n## Геометрия\n\n"


def run(repo: Path, *command: str) -> subprocess.CompletedProcess[str]:
    # Без GIT_*: если тесты запущены из git-хука, эти переменные указывают на настоящий репозиторий
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    return subprocess.run(command, cwd=repo, env=env, capture_output=True, text=True, check=False, timeout=60)


def write(repo: Path, name: str, text: str) -> None:
    (repo / name).parent.mkdir(parents=True, exist_ok=True)
    (repo / name).write_text(text, encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    shutil.copytree(
        PROJECT_ROOT / "scripts", tmp_path / "scripts", ignore=shutil.ignore_patterns("__pycache__", ".*_cache")
    )
    write(tmp_path, ".gitignore", "__pycache__/\n")
    write(tmp_path, BACKLOG, HEADER + TASK)
    write(tmp_path, CODE, "v1\n")
    assert run(tmp_path, "git", "init", "-q").returncode == 0
    commit(tmp_path)
    return tmp_path


def commit(repo: Path) -> None:
    assert run(repo, "git", "add", "-A").returncode == 0
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
    assert run(repo, "git", *identity, "commit", "-q", "--no-verify", "-m", "x").returncode == 0


def commit_hook(repo: Path) -> subprocess.CompletedProcess[str]:
    assert run(repo, "git", "add", "-A").returncode == 0
    return run(repo, sys.executable, SCRIPT, "commit")


def stop_hook(repo: Path) -> str:
    """Выполнить конец хода без ruff / mypy / pytest и вернуть текст для агента."""
    code = (
        "import sys; sys.path.insert(0, 'scripts/agent_hooks'); import hooks; "
        "hooks.run_checks = lambda: None; hooks.cmd_check('claude', {})"
    )
    result = run(repo, sys.executable, "-c", code)
    assert "Traceback" not in result.stderr, result.stderr
    return result.stderr


def test_project_backlog_is_valid(tmp_path: Path) -> None:
    text = (PROJECT_ROOT / BACKLOG).read_text(encoding="utf-8")
    write(tmp_path, "backlog.md", text)
    code = "import sys, backlog; print(*backlog.format_problems(open(sys.argv[1], encoding='utf-8').read()), sep='\\n')"
    result = run(PROJECT_ROOT / "scripts" / "git_hooks", sys.executable, "-c", code, str(tmp_path / "backlog.md"))
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""


def test_done_tasks_are_removed_with_continuation(repo: Path) -> None:
    done = "- [x] `deskew` — готово\n  продолжение\n- [X] `project` — тоже\n"
    write(repo, BACKLOG, HEADER + done + TASK)
    result = run(repo, sys.executable, SCRIPT, "prune")
    assert result.returncode == 0, result.stderr
    assert (repo / BACKLOG).read_text(encoding="utf-8") == HEADER + TASK
    assert result.stdout.count("- [") == 2


def test_commit_stops_until_pruned_backlog_is_staged(repo: Path) -> None:
    write(repo, BACKLOG, HEADER + "- [x] `deskew` — готово\n")
    first = commit_hook(repo)
    assert first.returncode == 1
    assert "готово" in first.stdout
    assert commit_hook(repo).returncode == 0


@pytest.mark.parametrize("path", [CODE, "src/ocr_utils_2/deskew/api.py", "src/ocr_utils_2/deskew.py"])
def test_commit_of_area_with_open_tasks_needs_review(repo: Path, path: str) -> None:
    write(repo, path, "v2\n")
    result = commit_hook(repo)
    assert result.returncode == 1
    assert "deskew" in result.stdout
    write(repo, BACKLOG, HEADER + TASK + "- [ ] `deskew` — добавить тесты\n")
    assert commit_hook(repo).returncode == 0


def test_commit_of_area_without_tasks_passes(repo: Path) -> None:
    write(repo, "research/binarize/run.py", "v1\n")
    assert commit_hook(repo).returncode == 0


@pytest.mark.parametrize("line", ["- проверить\n", "- [ ] без метки\n", "- [ ] `deskew` — " + "я" * 300 + "\n"])
def test_bad_format_stops_commit(repo: Path, line: str) -> None:
    write(repo, BACKLOG, HEADER + line)
    assert commit_hook(repo).returncode == 1


def test_stop_hook_reminds_once_and_prunes(repo: Path) -> None:
    assert stop_hook(repo) == ""
    write(repo, CODE, "v2\n")
    old = (repo / BACKLOG).stat().st_mtime - 100
    os.utime(repo / BACKLOG, (old, old))
    assert "docs/backlog.md" in stop_hook(repo)
    write(repo, CODE, "v3\n")
    assert stop_hook(repo) == ""  # не чаще раза в час
    write(repo, BACKLOG, HEADER + "- [x] `deskew` — готово\n" + TASK)
    stop_hook(repo)
    assert (repo / BACKLOG).read_text(encoding="utf-8") == HEADER + TASK
