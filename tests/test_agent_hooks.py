"""Tests for the shared AI-agent hook script (scripts/agent_hooks/hooks.py).

The script is exercised as a black box, exactly as agents call it: JSON on stdin, verdict via exit code/stdout.
"""

import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

HOOKS = Path(__file__).resolve().parents[1] / "scripts" / "agent_hooks" / "hooks.py"


def run_hook(command: str, agent: str, payload: dict[str, Any]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(HOOKS), command, "--agent", agent],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def bash(cmd: str) -> dict[str, Any]:
    return {"tool_name": "Bash", "tool_input": {"command": cmd}}


@pytest.mark.parametrize(
    "cmd",
    [
        "pip install requests",
        "uv pip install requests",
        "cd src && python3.11 -m pip install numpy",
        "python -m venv .venv",
        "sed -i 's/a/b/' uv.lock",
        "echo x > uv.lock",
        "git push --force origin main",
        "rm -rf /",
        "rm -rf ~",
        "ls; rm -fr ..",
    ],
)
def test_guard_blocks_forbidden_commands(cmd: str) -> None:
    result = run_hook("guard", "claude", bash(cmd))
    assert result.returncode == 2, result
    assert "Blocked by project policy" in result.stderr


@pytest.mark.parametrize(
    "cmd",
    [
        "uv run pytest -q",
        "uv add numpy",
        "uv add --dev hypothesis",
        "git push --force-with-lease",
        "rm -rf build dist",
        "grep pip README.md",
        "cat uv.lock",
    ],
)
def test_guard_allows_regular_commands(cmd: str) -> None:
    result = run_hook("guard", "claude", bash(cmd))
    assert result.returncode == 0, result


def test_guard_ignores_heredoc_bodies() -> None:
    cmd = "cat > README.md <<'EOF'\nNever run pip install or python -m venv here.\nEOF\nuv run pytest"
    assert run_hook("guard", "claude", bash(cmd)).returncode == 0


def test_guard_checks_rest_of_heredoc_line() -> None:
    cmd = "cat > notes.txt <<EOF && pip install requests\ntext\nEOF"
    assert run_hook("guard", "claude", bash(cmd)).returncode == 2


def test_guard_blocks_uv_lock_edit() -> None:
    result = run_hook("guard", "claude", {"tool_name": "Edit", "tool_input": {"file_path": "/x/uv.lock"}})
    assert result.returncode == 2


def test_guard_codex_apply_patch_on_uv_lock() -> None:
    patch = "*** Begin Patch\n*** Update File: uv.lock\n@@\n-a\n+b\n*** End Patch\n"
    result = run_hook("guard", "codex", {"tool_name": "apply_patch", "tool_input": {"command": patch}})
    assert result.returncode == 2


def test_guard_cursor_protocol() -> None:
    result = run_hook("guard", "cursor", {"command": "pip install x", "cwd": "/tmp"})
    assert result.returncode == 0
    assert json.loads(result.stdout)["permission"] == "deny"


def test_guard_antigravity_protocol() -> None:
    payload = {"toolCall": {"name": "run_command", "args": {"CommandLine": "pip install x"}}}
    result = run_hook("guard", "antigravity", payload)
    assert result.returncode == 0
    assert json.loads(result.stdout)["decision"] == "deny"


def test_guard_ignores_garbage_input() -> None:
    result = subprocess.run(
        [sys.executable, str(HOOKS), "guard"], input="not json", capture_output=True, text=True, check=False
    )
    assert result.returncode == 0


def test_format_fixes_python_file(tmp_path: Path) -> None:
    # The hook only touches files inside the project, so put the sample into tests/ temporarily.
    sample = HOOKS.parents[2] / "tests" / f"_tmp_format_sample_{tmp_path.name}.py"
    sample.write_text("import sys\nimport os\nx=[1,2 ,3]\nprint(os, sys, x)\n")
    try:
        result = run_hook("format", "cursor", {"file_path": str(sample)})
        assert result.returncode == 0, result
        assert sample.read_text() == "import os\nimport sys\n\nx = [1, 2, 3]\nprint(os, sys, x)\n"
    finally:
        sample.unlink()


def test_check_respects_stop_hook_active() -> None:
    result = run_hook("check", "claude", {"stop_hook_active": True})
    assert result.returncode == 0
