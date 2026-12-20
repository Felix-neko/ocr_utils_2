"""Тесты общего скрипта хуков AI-агентов (scripts/agent_hooks/hooks.py).

Скрипт проверяется как чёрный ящик, ровно так, как его вызывают агенты: JSON в stdin, вердикт —
кодом возврата / stdout.
"""

import json
import os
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
    assert "Заблокировано правилами проекта" in result.stderr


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
    # Хук трогает только файлы внутри проекта, поэтому образец временно кладём в tests/.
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


YANDEX = "/mnt/dump3/yandex_disk_linux_baby_zergling"


@pytest.mark.parametrize(
    "cmd",
    [
        f"mkdir -p {YANDEX}/day1/cw",
        f"mv {YANDEX}/day1/DSCF0001.RAF {YANDEX}/day1/cw/",
        f"mv {YANDEX}/day1/DSCF0001.RAF /tmp/DSCF0001.RAF",
        f"cp /tmp/a.jpg {YANDEX}/day1/a.jpg",
        f"rm {YANDEX}/day1/DSCF0001.RAF",
        f"rmdir {YANDEX}/day1/cw",
        f"echo hi > {YANDEX}/note.txt",
        f"cat > {YANDEX}/note.txt <<'EOF'\nhello\nEOF",
        f"exiftool -q -overwrite_original -n -Orientation=6 -ext RAF {YANDEX}/day1/cw",
        f"exiftool -Orientation=8 {YANDEX}/day1/DSCF0001.RAF",
        f"exiftool -q -b -PreviewImage -w {YANDEX}/out/%f.jpg /tmp/a.RAF",
        f'cd "{YANDEX}/day1" && mv -n DSCF0001.RAF cw/',
        f'cd "{YANDEX}/day1" && exiftool -overwrite_original -n -Orientation=6 -ext RAF .',
        f'cd "{YANDEX}/day1" && echo x > bad.txt',
    ],
)
def test_guard_blocks_direct_yandex_disk_writes(cmd: str) -> None:
    result = run_hook("guard", "claude", bash(cmd))
    assert result.returncode == 2, result
    assert "Яндекс.Диска" in result.stderr


@pytest.mark.parametrize(
    "cmd",
    [
        f"ls -la {YANDEX}/day1",
        f'cd "{YANDEX}/day1" && exiftool -q -T -Directory -FileName -Orientation -ImageSize -r -ext RAF .',
        (
            f'S=/tmp/raf-orient-1; cd "{YANDEX}/day1" && '
            'for d in */; do mkdir -p "$S/${d%/}"; exiftool -q -b -PreviewImage -w "$S/${d%/}/%f.jpg" "$d"; done'
        ),
        f"cp {YANDEX}/day1/DSCF0001.RAF /tmp/copy.RAF",
        "yandex-disk status",
        "yandex-disk stop",
        "yandex-disk start",
        "pgrep -x yandex-disk",
        'setsid bash "$S/apply.sh" > "$S/apply.log" 2>&1 < /dev/null & PID=$!',
        'while kill -0 "$PID" 2>/dev/null; do sleep 10; done',
        f"cat > /tmp/raf-orient/apply.sh <<'EOF'\n#!/bin/bash\nmv -n {YANDEX}/a.RAF {YANDEX}/cw/\nEOF",
        f"mkdir -p {YANDEX}_backup/test",
    ],
)
def test_guard_allows_safe_raf_orientation_commands(cmd: str) -> None:
    result = run_hook("guard", "claude", bash(cmd))
    assert result.returncode == 0, result


def test_guard_blocks_yandex_disk_edit_tool() -> None:
    payload = {"tool_name": "Write", "tool_input": {"file_path": f"{YANDEX}/day1/foo.txt"}}
    result = run_hook("guard", "claude", payload)
    assert result.returncode == 2
    assert "Яндекс.Диска" in result.stderr


def test_guard_blocks_yandex_disk_across_agent_protocols() -> None:
    cmd = f"mkdir -p {YANDEX}/day1/cw"
    antigravity = run_hook("guard", "antigravity", {"toolCall": {"name": "run_command", "args": {"CommandLine": cmd}}})
    assert antigravity.returncode == 0
    assert json.loads(antigravity.stdout)["decision"] == "deny"

    cursor = run_hook("guard", "cursor", {"command": cmd, "cwd": "/tmp"})
    assert cursor.returncode == 0
    assert json.loads(cursor.stdout)["permission"] == "deny"

    opencode = run_hook("guard", "opencode", {"command": cmd, "cwd": "/tmp"})
    assert opencode.returncode == 2

    codex = run_hook("guard", "codex", bash(cmd))
    assert codex.returncode == 2


@pytest.mark.parametrize(
    "cmd",
    [
        "pgrep -f exiftool",
        "pkill -f score4.sh",
        "pgrep --full apply.sh",
        "while pgrep -x yandex-disk; do sleep 5; done",
        "ls /mnt/SYSTEM/raw",
        "find / -name '*.RAF'",
        "grep -rn foo /",
        "rg pattern /",
        "rm pack1.sqlite",
        "rm -f ~/Projects/mts_markup/pack1.sqlite",
        "rm -rf ~/Projects/mts_markup/debug",
    ],
)
def test_guard_blocks_additional_deny_rules(cmd: str) -> None:
    result = run_hook("guard", "claude", bash(cmd))
    assert result.returncode == 2, result


@pytest.mark.parametrize(
    "cmd",
    [
        "pgrep -f '[e]xiftool'",
        "pgrep -f -u felix '[e]xiftool'",
        "pgrep -x yandex-disk",
        "ls /mnt/system/raw",
        "find /tmp/raf-orient -name '*.jpg'",
        'git commit -m "Document /mnt/SYSTEM and pgrep -f traps"',
    ],
)
def test_guard_allows_safe_variants_of_deny_rules(cmd: str) -> None:
    result = run_hook("guard", "claude", bash(cmd))
    assert result.returncode == 0, result


@pytest.mark.parametrize(
    "cmd",
    [
        # путь в переменной, заданной в той же команде
        f'R="{YANDEX}/day1"; mv a.RAF "$R/cw/"',
        f'R={YANDEX}; mkdir -p "${{R}}/day1/cw"',
        f'export R={YANDEX}/day1 && exiftool -overwrite_original -n -Orientation=6 "$R"',
        'R=/mnt/dump3; mv a "$R/yandex_disk_linux_baby_zergling/x"',
        # подстановка команды
        f'R=$(realpath "{YANDEX}/day1"); mv a.RAF "$R/"',
        f'R=`echo {YANDEX}`; touch "$R/x"',
        f'cd "{YANDEX}/day1" && R=$(pwd) && cd /tmp && touch "$R/x"',
        # переменная цикла и read
        f'for f in "{YANDEX}"/day1/*.RAF; do exiftool -Orientation=6 "$f"; done',
        f'D={YANDEX}/day1; for d in "$D"/*/; do mkdir -p "$d/cw"; done',
        f'ls {YANDEX}/day1 | while read -r f; do touch "$f"; done',
        # cd в переменную или относительно
        f'R={YANDEX}; cd "$R/day1" && mv a.RAF cw/',
        "cd /mnt/dump3 && cd yandex_disk_linux_baby_zergling/day1 && touch x",
        # глоб и неизвестный хвост, которые могут вести в корень
        "mv a /mnt/dump3/yan*/x",
        'mv a "/mnt/dump3/$NOPE_UNSET_VAR"',
        # путь вычислить нельзя, а команда касается Я.Диска
        f'ls {YANDEX}/day1 > /tmp/list.txt; R=$(head -1 /tmp/list.txt); mv a "$R"',
        # вложенный shell, eval, heredoc в shell
        f'bash -c "mkdir -p {YANDEX}/day1/cw"',
        f"sh -c 'cd \"{YANDEX}/day1\" && mv a b'",
        f'eval "mkdir {YANDEX}/x"',
        f"bash <<'EOF'\nmkdir -p {YANDEX}/day1/cw\nEOF",
        f"cat <<'EOF' | bash\nmkdir -p {YANDEX}/day1/cw\nEOF",
        # xargs и find
        f"ls {YANDEX}/day1/*.RAF | xargs exiftool -overwrite_original -Orientation=6",
        f"ls {YANDEX}/day1 | xargs -I{{}} mv {{}} cw/",
        f"find {YANDEX}/day1 -name '*.RAF' -exec exiftool -Orientation=6 {{}} +",
        f"find {YANDEX}/day1 -name '*.tmp' -delete",
    ],
)
def test_guard_blocks_indirect_yandex_disk_writes(cmd: str) -> None:
    result = run_hook("guard", "claude", bash(cmd))
    assert result.returncode == 2, result
    assert "Яндекс.Диска" in result.stderr


@pytest.mark.parametrize(
    "cmd",
    [
        'M=~/Projects/mts_markup; rm -rf "$M/debug"',
        'DB=pack1.sqlite; rm "$DB"',
        "find ~/Projects/mts_markup -name '*.tmp' -delete",
        "ls ~/Projects/mts_markup | xargs rm",
        'bash -c "rm -f ~/Projects/mts_markup/pack1.sqlite"',
    ],
)
def test_guard_blocks_indirect_markup_deletion(cmd: str) -> None:
    result = run_hook("guard", "claude", bash(cmd))
    assert result.returncode == 2, result
    assert "может только пользователь" in result.stderr


@pytest.mark.parametrize(
    "cmd",
    [
        # рабочий каталог навыка — вне Я.Диска, хотя команда Я.Диск упоминает
        (
            f'S=$(mktemp -d /tmp/raf-orient-XXXXXX); cd "{YANDEX}/day1" && '
            'exiftool -q -b -PreviewImage -w "$S/%f.jpg" -ext RAF .'
        ),
        (
            f'S=/tmp/raf-orient-1; for f in "{YANDEX}"/day1/*.RAF; do '
            'exiftool -b -PreviewImage "$f" > "$S/$(basename "$f").jpg"; done'
        ),
        f'echo "$(ls {YANDEX}/day1 | wc -l)" > /tmp/count.txt',
        f"ls {YANDEX}/day1 | xargs -n1 echo",
        f"find {YANDEX}/day1 -name '*.RAF' -exec exiftool -s3 -Orientation {{}} +",
        f'R={YANDEX}; ls "$R/day1"',
        f'bash -c "ls {YANDEX}/day1"',
        f"python3 - <<'EOF'\nprint('{YANDEX}')\nEOF",
        f'cd "{YANDEX}/day1" && convert DSCF0001.jpg rgb:- | md5sum',
        # переменные без Я.Диска в команде не мешают обычной работе
        'R=/tmp/work; mkdir -p "$R" && mv a "$R/"',
        'mv build/out.txt "$SOME_UNSET_DIR/"',
        "find . -name __pycache__ -exec rm -rf {} +",
        'bash -c "echo hi > /tmp/x"',
        "pgrep -x yandex-disk >/dev/null && echo running",
    ],
)
def test_guard_allows_indirect_safe_commands(cmd: str) -> None:
    result = run_hook("guard", "claude", bash(cmd))
    assert result.returncode == 0, result


@pytest.mark.parametrize(
    ("changed_file", "expected_code"),
    [("module.py", 2), ("docs.md", 2), ("заметки.md", 2), ("notes.txt", 0)],
)
def test_check_runs_only_for_relevant_changes(tmp_path: Path, changed_file: str, expected_code: int) -> None:
    """Проверки запускаются и после правок одних документов; вместо uv — заглушка, которая всегда падает."""
    repo = tmp_path / "repo"
    hooks_copy = repo / "scripts" / "agent_hooks" / "hooks.py"
    hooks_copy.parent.mkdir(parents=True)
    hooks_copy.write_bytes(HOOKS.read_bytes())
    fake_uv = tmp_path / "bin" / "uv"
    fake_uv.parent.mkdir()
    fake_uv.write_text("#!/bin/sh\necho fake-uv-called\nexit 1\n")
    fake_uv.chmod(0o755)
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env["PATH"] = f"{fake_uv.parent}{os.pathsep}{env['PATH']}"
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
    for args in (["init", "-q"], ["add", "-A"], [*identity, "commit", "-q", "--no-verify", "-m", "init"]):
        subprocess.run(["git", *args], cwd=repo, env=env, check=True, timeout=60)
    (repo / changed_file).write_text("текст\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(hooks_copy), "check", "--agent", "claude"],
        input="{}",
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
        env=env,
    )

    assert result.returncode == expected_code, result.stderr
    assert ("fake-uv-called" in result.stderr) == (expected_code == 2)


def test_check_reminds_about_stale_status_once(tmp_path: Path) -> None:
    """Запись направления новее docs/status.md: одно напоминание на каждое её содержимое; uv — заглушка, всё зелёное."""
    repo = tmp_path / "repo"
    hooks_copy = repo / "scripts" / "agent_hooks" / "hooks.py"
    record = repo / "research" / "deskew" / "README.md"
    status = repo / "docs" / "status.md"
    for file in (hooks_copy, record, status):
        file.parent.mkdir(parents=True)
        file.write_text("текст\n", encoding="utf-8")
    hooks_copy.write_bytes(HOOKS.read_bytes())
    fake_uv = tmp_path / "bin" / "uv"
    fake_uv.parent.mkdir()
    fake_uv.write_text("#!/bin/sh\nexit 0\n")
    fake_uv.chmod(0o755)
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env["PATH"] = f"{fake_uv.parent}{os.pathsep}{env['PATH']}"
    subprocess.run(["git", "init", "-q"], cwd=repo, env=env, check=True, timeout=60)

    def check(record_text: str, record_mtime: int) -> subprocess.CompletedProcess[str]:
        record.write_text(record_text, encoding="utf-8")
        os.utime(record, (record_mtime, record_mtime))
        os.utime(status, (1000, 1000))
        command = [sys.executable, str(hooks_copy), "check", "--agent", "claude"]
        return subprocess.run(command, input="{}", capture_output=True, text=True, check=False, timeout=60, env=env)

    assert check("v1\n", 900).returncode == 0
    first = check("v2\n", 1100)
    assert first.returncode == 2, first
    assert "`deskew`" in first.stderr
    assert check("v2\n", 1100).returncode == 0
    assert check("v3\n", 1200).returncode == 2
