#!/usr/bin/env python3
"""Хуки, общие для всех AI-агентов, настроенных в этом репозитории, и не зависящие от агента.

Каждый агент (Claude Code, Codex, Cursor, Antigravity, OpenCode) вызывает этот единственный скрипт;
различается только протокол stdin/stdout, он выбирается флагом ``--agent``. Только stdlib, поэтому
скрипт работает под любым ``python3`` без venv проекта.

Подкоманды:
    guard   перед shell-командой / правкой файла: блокирует запрещённое (pip install, правка uv.lock, ...)
    format  после правки файла: ``ruff check --fix`` + ``ruff format`` по изменённым Python-файлам
    check   когда агент завершает ход: ruff + mypy + pytest, ошибки возвращаются агенту; если всё зелёное —
            напоминание обновить docs/status.md, когда запись в research/ новее него, и сверить docs/backlog.md;
            выполненные задачи (`[x]`) удаляются из docs/backlog.md в любом случае
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from typing import Any, Literal

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AGENTS = ("claude", "codex", "cursor", "antigravity", "opencode")
MAX_FEEDBACK_CHARS = 6000
BACKLOG_REMINDER_SECONDS = 3600

YANDEX_ROOT = Path("/mnt/dump3/yandex_disk_linux_baby_zergling")
MARKUP_ROOT = Path.home() / "Projects" / "mts_markup"

# --------------------------------------------------------------------------------------------- input


def _get(data: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def extract_command(payload: dict[str, Any]) -> str | None:
    """Shell-команда, которую агент собирается выполнить, если есть."""
    for candidate in (
        _get(payload, "tool_input", "command"),  # Claude Code, Codex
        payload.get("command"),  # Cursor, OpenCode
        _get(payload, "toolCall", "args", "CommandLine"),  # Antigravity
    ):
        if isinstance(candidate, str) and candidate.strip():
            if is_patch(candidate):
                return None
            return candidate
    return None


def is_patch(text: str) -> bool:
    return text.lstrip().startswith("*** Begin Patch")


_PATCH_FILE_RE = re.compile(r"^\*\*\* (?:Add|Update|Delete) File: (.+)$|^\*\*\* Move to: (.+)$", re.MULTILINE)


def extract_file_paths(payload: dict[str, Any]) -> list[Path]:
    """Файлы, которые агент изменил (или собирается изменить)."""
    raw: list[str] = []
    for candidate in (
        _get(payload, "tool_input", "file_path"),  # Claude Code Edit/Write
        _get(payload, "tool_input", "notebook_path"),
        payload.get("file_path"),  # Cursor, OpenCode
        _get(payload, "toolCall", "args", "Path"),  # Antigravity
        _get(payload, "toolCall", "args", "TargetFile"),
    ):
        if isinstance(candidate, str) and candidate:
            raw.append(candidate)
    patch = _get(payload, "tool_input", "command")  # Codex apply_patch
    if isinstance(patch, str) and is_patch(patch):
        for match in _PATCH_FILE_RE.finditer(patch):
            raw.append((match.group(1) or match.group(2)).strip())

    cwd = Path(payload.get("cwd") or PROJECT_ROOT)
    paths = []
    for item in raw:
        path = Path(item)
        paths.append((path if path.is_absolute() else cwd / path).resolve())
    return paths


# --------------------------------------------------------------------------------------------- guard

_SEGMENT_SPLIT_RE = re.compile(r"\|\||&&|[;|&\n()]")
_RULES: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"(^|\s)(uv\s+)?pip3?\s+install\b|python[0-9.]*\s+-m\s+pip\s+install\b"),
        "Нельзя вызывать pip напрямую: runtime-пакеты добавляйте через `uv add <pkg>`, dev — `uv add --dev <pkg>`.",
    ),
    (
        re.compile(r"python[0-9.]*\s+-m\s+(venv|virtualenv)\b|(^|\s)virtualenv\s"),
        "Нельзя создавать виртуальные окружения вручную: `.venv` управляет `uv sync`.",
    ),
    (
        re.compile(r"(>|\btee\b[^|;&]*|\bsed\s+-i[^|;&]*)\s*\S*uv\.lock\b"),
        "Нельзя править uv.lock вручную: этот файл пересоздают `uv add` / `uv remove` / `uv lock`.",
    ),
    (
        re.compile(r"\bgit\s+push\b.*\s(--force(?!-with-lease)\b|-f\b)"),
        "Force-push агентам запрещён; попросите пользователя выполнить push самостоятельно.",
    ),
]
_DANGEROUS_RM_TARGETS = {"/", "/*", "~", "~/", "~/*", "$HOME", "$HOME/", "..", "../", "*", ".", "./"}
_SHELL_WRAPPERS = {"do", "then", "else", "elif", "!", "exec", "setsid", "sudo", "time", "nice", "ionice", "env"}
_COPY_LIKE = {"cp", "rsync", "scp", "install"}
_WRITE_ANY = {
    "mv",
    "mkdir",
    "touch",
    "rm",
    "rmdir",
    "truncate",
    "tee",
    "dd",
    "ln",
    "chmod",
    "chown",
    "unzip",
    "tar",
}
_OUT_OPTION_RE = re.compile(r"^--?(out|output|dest|destination|target|debug|save|report|share)[\w-]*$")
_EXIFTOOL_WRITE_TAG_RE = re.compile(r"^-[A-Za-z0-9_:-]+=")
_EXIFTOOL_VALUE_OPTS = {"-ext", "-w", "-o", "-@", "-tagsFromFile", "-if", "-p", "-d", "-charset"}
_PGREP_VALUE_OPTS = {
    "-u",
    "-U",
    "-g",
    "-G",
    "-P",
    "-s",
    "-t",
    "-F",
    "-d",
    "--uid",
    "--euid",
    "--group",
    "--parent",
    "--session",
    "--terminal",
    "--pidfile",
    "--delimiter",
}
_REDIRECT_RE = re.compile(r"(?:^|[\s\d&])>>?\s*(?!&)(?:\"([^\"]+)\"|'([^']+)'|(\S+))")
_HEREDOC_RE = re.compile(r"(<<-?\s*(['\"]?)(\w+)\2)([^\n]*)\n.*?^\s*\3\s*$", re.DOTALL | re.MULTILINE)
_COMMIT_MSG_RE = re.compile(r"(git\s+commit\b[^\n]*?)\s-m\s+(\"(?:[^\"\\]|\\.)*\"|'[^']*')")
_MNT_SYSTEM_RE = re.compile(r"/mnt/[sS][yY][sS][tT][eE][mM]\b")
_ROOT_TRAVERSAL_RE = re.compile(r"\bfind\s+/\s|\b(find|grep\s+-r\w*|rg)\s+.*\s/\s*$")


def _tokenize(segment: str) -> list[str]:
    try:
        return shlex.split(segment, posix=True)
    except ValueError:
        return segment.split()


def _strip_wrappers(tokens: list[str]) -> list[str]:
    idx = 0
    while idx < len(tokens) and (
        tokens[idx] in _SHELL_WRAPPERS or ("=" in tokens[idx] and not tokens[idx].startswith("-"))
    ):
        idx += 1
    return tokens[idx:]


def _is_under(path: Path, root: Path) -> bool:
    return path == root or path.is_relative_to(root)


# Путь часто записан не буквально: `R=/mnt/...; mv a "$R/b"`, `for f in ...; do ... "$f"`, `$(pwd)`,
# `bash -c "..."`, `... | xargs exiftool ...`. Поэтому guard ведёт маленькую модель shell (cwd и переменные,
# заданные в той же командной строке) и разворачивает слова перед проверкой. То, что вычислить нельзя,
# помечается _UNKNOWN; такая цель записи блокируется, если команда вообще касается защищённого корня.

_UNKNOWN = "\x00"
_MAX_CANDIDATES = 64
_VAR_RE = re.compile(r"\$(?:\{[#!]?(\w*)[^}]*\}|(\w+)|[@*#?$!-]|(?![\w{]))|`")
_GLOB_RE = re.compile(r"[*?\[]")
_ASSIGN_RE = re.compile(r"^([A-Za-z_]\w*)=(.*)$", re.DOTALL)
_DECLARE_CMDS = {"export", "local", "declare", "readonly", "typeset"}
_READ_CMDS = {"read", "mapfile", "readarray"}
_SHELLS = {"bash", "sh", "zsh", "dash", "ksh"}
_XARGS_VALUE_OPTS = {
    "-I",
    "-n",
    "-P",
    "-L",
    "-d",
    "-E",
    "-s",
    "-a",
    "--max-args",
    "--max-procs",
    "--max-lines",
    "--delimiter",
    "--arg-file",
    "--eof",
}
_XARGS_INPUT = "${__xargs_input__}"
_FIND_EXEC = {"-exec", "-execdir", "-ok", "-okdir"}
_SHELL_HEREDOC_HEAD_RE = re.compile(
    r"(?:^|[;&|(]|\b(?:sudo|setsid|env|exec))\s*(?:\S*/)?(?:ba|z|da|k)?sh(?:\s+[-+][a-zA-Z]+)*\s*$"
)
_SHELL_PIPE_TAIL_RE = re.compile(r"\|\s*(?:sudo\s+)?(?:\S*/)?(?:ba|z|da|k)?sh\b")
_YANDEX_KEYWORDS = ("yandex",)
_MARKUP_KEYWORDS = ("mts_markup", ".sqlite")

Risk = Literal["hit", "unknown", "clear"]


@dataclass
class _ShellState:
    """Что guard знает о shell, пока проходит одну командную строку сегмент за сегментом."""

    cwd: Path | None
    text: str = ""  # вся команда в нижнем регистре: затронут ли защищённый корень вообще
    cwd_lost: bool = False  # `cd` ушёл туда, куда guard не смог вычислить
    tainted: set[Path] = field(default_factory=set)  # защищённые корни, внутри которых может быть потерянный cwd
    env: dict[str, list[str]] = field(default_factory=dict)  # переменная -> возможные значения
    substitutions: dict[str, str] = field(default_factory=dict)  # плейсхолдер -> тело `$(...)`
    counter: Iterator[int] = field(default_factory=itertools.count)  # общий для форков: уникальные плейсхолдеры

    def fork(self) -> _ShellState:
        """Состояние для подоболочки (`bash -c`, `$(...)`): видит переменные родителя, но не меняет их."""
        return _ShellState(
            cwd=self.cwd,
            text=self.text,
            cwd_lost=self.cwd_lost,
            tainted=set(self.tainted),
            env=dict(self.env),
            substitutions=dict(self.substitutions),
            counter=self.counter,
        )

    def in_play(self, root: Path, keywords: Iterable[str]) -> bool:
        return (
            any(k in self.text for k in keywords)
            or root in self.tainted
            or (self.cwd is not None and _is_under(self.cwd, root))
        )


def _append(word: str, text: str) -> str:
    return word if _UNKNOWN in word else word + text


def _cap(words: list[str]) -> list[str]:
    unique = list(dict.fromkeys(words))
    if len(unique) > _MAX_CANDIDATES:
        return [*unique[:_MAX_CANDIDATES], _UNKNOWN]  # отброшенные варианты всё равно считаются «где угодно»
    return unique


def _lookup(name: str, state: _ShellState) -> list[str]:
    if name in state.env:
        return state.env[name]
    if name in state.substitutions:
        # вычисляется лениво, чтобы `cd X && R=$(pwd)` видел cwd в точке использования
        return _substitution_value(state.substitutions[name], state)
    if name in os.environ:
        return [os.environ[name]]
    return [_UNKNOWN]


def _expand(token: str, state: _ShellState) -> list[str]:
    """Возможные значения слова shell; неизвестная часть становится _UNKNOWN и обрывает значение."""
    words = [""]
    pos = 0
    for match in _VAR_RE.finditer(token):
        literal = token[pos : match.start()]
        name = match.group(1) or match.group(2)
        values = _lookup(name, state) if name else [_UNKNOWN]
        words = _cap([_append(_append(word, literal), value) for word in words for value in values])
        pos = match.end()
    return _cap([_append(word, token[pos:]) for word in words])


def _substitution_value(body: str, state: _ShellState) -> list[str]:
    """Вывод немногих команд в `$(...)`, которыми агенты получают пути; всё остальное неизвестно."""
    argv = _strip_wrappers(_tokenize(body.strip()))
    if not argv:
        return [_UNKNOWN]
    name = Path(argv[0]).name
    args = [a for a in argv[1:] if not a.startswith("-")]
    if name == "pwd":
        return [str(state.cwd)] if state.cwd is not None else [_UNKNOWN]
    if name == "mktemp":
        tmpdir: str | None = None
        template: str | None = None
        options = iter(argv[1:])
        for arg in options:
            if arg in ("-p", "--tmpdir"):
                tmpdir = next(options, None)
            elif arg.startswith("--tmpdir="):
                tmpdir = arg.partition("=")[2]
            elif arg == "-t":
                tmpdir = tmpdir or os.environ.get("TMPDIR", "/tmp")
            elif not arg.startswith("-"):
                template = arg
        if template is None:
            base = tmpdir or os.environ.get("TMPDIR", "/tmp")
            return _expand(f"{base.rstrip('/')}/{_XARGS_INPUT}", state)
        if tmpdir is not None and not template.startswith("/"):
            template = f"{tmpdir.rstrip('/')}/{template}"
        return _expand(template, state)
    if name in {"realpath", "readlink", "echo"} and len(args) == 1:
        return _expand(args[0], state)
    if name == "dirname" and len(args) == 1:
        return [w if _UNKNOWN in w else str(Path(w).parent) for w in _expand(args[0], state)]
    return [_UNKNOWN]


def _path_risk(token: str, root: Path, state: _ShellState) -> Risk:
    """Лежит ли путь под `root` (`hit`), может ли лежать (`unknown`) или точно нет (`clear`)."""
    if not token or token in ("-", "/dev/null") or token.startswith("-") or token.endswith(":-"):
        return "clear"
    risk: Risk = "clear"
    for word in _expand(token, state):
        if word.startswith(_UNKNOWN):
            risk = "unknown"
            continue
        cut = word.find(_UNKNOWN)
        text = word if cut < 0 else word[:cut]
        partial = cut >= 0
        if (glob := _GLOB_RE.search(text)) is not None:
            text = text[: glob.start()]
            partial = True

        if text.startswith("~"):
            base = Path(text).expanduser()
        elif text.startswith("/"):
            base = Path(text)
        elif state.cwd is not None:
            base = state.cwd / text
        elif root in state.tainted:
            return "hit"
        else:
            risk = "unknown" if state.cwd_lost else risk
            continue

        path = base.resolve(strict=False)
        if _is_under(path, root):
            return "hit"
        if partial:
            # неизвестный хвост или глоб ещё может привести в root: `/mnt/dump3/$X`, `/mnt/dump3/yan*`
            at_component_start = text == "" or text.endswith("/")
            if root.is_relative_to(path) if at_component_start else str(root).startswith(str(path)):
                return "hit"
    return risk


def _change_dir(argv: list[str], state: _ShellState) -> None:
    target = argv[1] if len(argv) > 1 else "~"
    words = _expand(target, state)
    if target != "-" and len(words) == 1 and _UNKNOWN not in words[0] and not _GLOB_RE.search(words[0]):
        word = words[0]
        if word.startswith("~"):
            state.cwd = Path(word).expanduser().resolve(strict=False)
        elif word.startswith("/"):
            state.cwd = Path(word).resolve(strict=False)
        elif state.cwd is not None:
            state.cwd = (state.cwd / word).resolve(strict=False)
        else:
            return  # относительный cd без известной точки отсчёта: знание не меняется
        state.cwd_lost = False
        state.tainted.clear()
        return
    for root in (YANDEX_ROOT, MARKUP_ROOT):
        if _path_risk(target, root, state) == "hit":
            state.tainted.add(root)
    state.cwd = None
    state.cwd_lost = True


def _record_assignments(tokens: list[str], state: _ShellState) -> None:
    idx = 0
    while idx < len(tokens) and tokens[idx] in _SHELL_WRAPPERS:
        idx += 1
    head = tokens[idx:]
    if not head:
        return
    if head[0] in _DECLARE_CMDS:
        assignments = [t for t in head[1:] if not t.startswith("-")]
    else:
        assignments = list(itertools.takewhile(lambda t: _ASSIGN_RE.match(t) is not None, head))
    for token in assignments:
        if (match := _ASSIGN_RE.match(token)) is not None:
            state.env[match.group(1)] = _expand(match.group(2), state)

    if head[0] in ("for", "select") and len(head) >= 2:
        if len(head) >= 3 and head[2] == "in":
            values = [word for item in head[3:] for word in _expand(item, state)]
            state.env[head[1]] = _cap(values) or [_UNKNOWN]
        else:
            state.env[head[1]] = [_UNKNOWN]  # `for x; do` перебирает "$@"
    elif head[0] in _READ_CMDS:
        for token in head[1:]:
            if re.fullmatch(r"[A-Za-z_]\w*", token):
                state.env[token] = [_UNKNOWN]


def _matching_paren(text: str, open_idx: int) -> int:
    depth = 0
    quote: str | None = None
    for idx in range(open_idx, len(text)):
        char = text[idx]
        if quote is not None:
            if char == quote:
                quote = None
        elif char in "'\"":
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return idx
    return len(text)


def _extract_substitutions(command: str, state: _ShellState) -> tuple[str, list[str]]:
    """Заменить каждую подстановку верхнего уровня `$(...)` / обратные кавычки плейсхолдером `${__substN__}`."""
    out: list[str] = []
    bodies: list[str] = []
    in_single = in_double = False
    idx = 0
    while idx < len(command):
        char = command[idx]
        if in_single:
            in_single = char != "'"
            out.append(char)
            idx += 1
            continue
        if char == "\\" and idx + 1 < len(command):
            out.append(command[idx : idx + 2])
            idx += 2
            continue
        if char == "'" and not in_double:
            in_single = True
        elif char == '"':
            in_double = not in_double
        if command.startswith("$(", idx):
            end = _matching_paren(command, idx + 1)
            body = command[idx + 2 : end]
        elif char == "`":
            end = command.find("`", idx + 1)
            end = len(command) if end < 0 else end
            body = command[idx + 1 : end]
        else:
            out.append(char)
            idx += 1
            continue
        name = f"__subst{next(state.counter)}__"
        state.substitutions[name] = body
        bodies.append(body)
        out.append("${" + name + "}")
        idx = end + 1
    return "".join(out), bodies


def _split_segments(command: str) -> list[str]:
    """Разбить командную строку на простые команды по `; & | && || ( )` и переводам строк вне кавычек."""
    segments: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    idx = 0
    while idx < len(command):
        char = command[idx]
        if quote is not None:
            if char == "\\" and quote == '"' and idx + 1 < len(command):
                buf.append(command[idx : idx + 2])
                idx += 2
                continue
            if char == quote:
                quote = None
            buf.append(char)
        elif char == "\\" and idx + 1 < len(command):
            buf.append(command[idx : idx + 2])
            idx += 2
            continue
        elif char in "'\"":
            quote = char
            buf.append(char)
        elif char == "#" and (not buf or buf[-1][-1].isspace()):
            newline = command.find("\n", idx)  # комментарий: апостроф в нём не должен открывать кавычку
            idx = len(command) if newline < 0 else newline
            continue
        elif char == "&" and ((buf and buf[-1].endswith((">", "<"))) or command.startswith(">", idx + 1)):
            buf.append(char)  # `2>&1`, `&>file`: перенаправление, а не разделитель
        elif char in ";|&\n()":
            segments.append("".join(buf))
            buf = []
        else:
            buf.append(char)
        idx += 1
    segments.append("".join(buf))
    return segments


def _dangerous_rm(argv: list[str]) -> bool:
    if not argv or Path(argv[0]).name != "rm":
        return False
    flags = [t for t in argv[1:] if t.startswith("-")]
    recursive = any(f in ("-r", "-R", "--recursive") or (not f.startswith("--") and "r" in f.lower()) for f in flags)
    targets = [t for t in argv[1:] if not t.startswith("-")]
    home = str(Path.home())
    return recursive and any(
        t in _DANGEROUS_RM_TARGETS or t.rstrip("/") == home or (t.startswith("/") and t.rstrip("/").count("/") <= 1)
        for t in targets
    )


def _check_protected_rm(argv: list[str], state: _ShellState) -> str | None:
    if not argv or Path(argv[0]).name != "rm":
        return None
    for arg in argv[1:]:
        if arg.startswith("-"):
            continue
        if any(word.endswith(".sqlite") for word in _expand(arg, state)):
            return (
                f"rm `{arg}`: базы разметки SQLite невосполнимы (недели ручной работы); "
                "удалять их может только пользователь (см. docs/data_layout.md)."
            )
        risk = _path_risk(arg, MARKUP_ROOT, state)
        if risk == "hit" or (risk == "unknown" and state.in_play(MARKUP_ROOT, _MARKUP_KEYWORDS)):
            return (
                f"rm `{arg}`: файлы в ~/Projects/mts_markup — невосполнимая ручная разметка; "
                "удалять их может только пользователь (см. docs/data_layout.md)."
            )
    return None


def _check_pgrep(argv: list[str]) -> str | None:
    if not argv or Path(argv[0]).name not in {"pgrep", "pkill"}:
        return None
    args = argv[1:]
    uses_f = any((a.startswith("-") and not a.startswith("--") and "f" in a) or a == "--full" for a in args)
    if not uses_f:
        return None
    patterns: list[str] = []
    skip_next = False
    for a in args:
        if skip_next:
            skip_next = False
            continue
        if a in _PGREP_VALUE_OPTS:
            skip_next = True
            continue
        if a.startswith("-"):
            continue
        patterns.append(a)
    if any("[" not in p for p in patterns):
        cmd_name = Path(argv[0]).name
        return (
            f"{cmd_name} -f находит командную строку собственного shell (pgrep зависает навсегда, pkill убивает "
            'текущий вызов). Ждите по сохранённому PID (`kill -0 "$PID"`) или разорвите шаблон символьным классом: '
            "`pgrep -f '[e]xiftool'`."
        )
    return None


def _segment_write_targets(argv: list[str], segment: str) -> list[str]:
    targets: list[str] = []
    if argv:
        name = Path(argv[0]).name
        positional: list[str] = []
        skip_next = False
        for i, arg in enumerate(argv[1:], start=1):
            if skip_next:
                skip_next = False
                continue
            if name in (_COPY_LIKE | {"mv"}) and arg == "-t" and i + 1 < len(argv):
                targets.append(argv[i + 1])
                skip_next = True
                continue
            if name == "dd" and arg.startswith("of="):
                targets.append(arg.removeprefix("of="))
                continue
            if "=" in arg and arg.startswith("-"):
                opt, _, val = arg.partition("=")
                if _OUT_OPTION_RE.match(opt):
                    targets.append(val)
                continue
            if _OUT_OPTION_RE.match(arg) and i + 1 < len(argv):
                targets.append(argv[i + 1])
                skip_next = True
                continue
            if name == "exiftool" and arg in {"-w", "-o"} and i + 1 < len(argv):
                targets.append(argv[i + 1])
                skip_next = True
                continue
            if name == "exiftool" and arg in _EXIFTOOL_VALUE_OPTS and i + 1 < len(argv):
                skip_next = True
                continue
            if not arg.startswith("-"):
                positional.append(arg)

        if name in _COPY_LIKE and positional:
            targets.append(positional[-1])
        elif name in _WRITE_ANY:
            targets.extend(positional)
        elif name == "exiftool":
            writes_in_place = any(
                a in {"-overwrite_original", "-overwrite_original_in_place"} or _EXIFTOOL_WRITE_TAG_RE.match(a)
                for a in argv[1:]
            )
            if writes_in_place:
                targets.extend(positional)

    for match in _REDIRECT_RE.finditer(segment):
        target = match.group(1) or match.group(2) or match.group(3)
        if target:
            targets.append(target)
    return targets


def _heredoc_replacement(match: re.Match[str]) -> str:
    line_start = match.string.rfind("\n", 0, match.start()) + 1
    head = match.string[line_start : match.start()]
    if _SHELL_HEREDOC_HEAD_RE.search(head) or _SHELL_PIPE_TAIL_RE.search(match.group(4)):
        return match.group(0)  # `bash <<EOF` / `cat <<EOF | sh`: тело — это скрипт, его надо проверять
    return match.group(1) + match.group(4)


def strip_heredocs(command: str) -> str:
    """Убрать тела heredoc (это данные, например содержимое файла), кроме тех, что исполняет shell."""
    return _HEREDOC_RE.sub(_heredoc_replacement, command)


def strip_text_payloads(command: str) -> str:
    """Убрать текст, который не является командой (тела heredoc и сообщения git commit)."""
    return _COMMIT_MSG_RE.sub(r"\1 -m MSG", strip_heredocs(command))


def guard_command(command: str, cwd: Path | None = None) -> str | None:
    """Вернуть причину блокировки команды или None, если она разрешена."""
    stripped = strip_text_payloads(command)

    bad_case = [m for m in _MNT_SYSTEM_RE.findall(stripped) if m != "/mnt/system"]
    if bad_case:
        return (
            f"Путь `{bad_case[0]}` написан в неверном регистре: том смонтирован строчными буквами, `/mnt/system` "
            "(см. docs/data_layout.md)."
        )

    if re.search(r"\bwhile\s+pgrep\b", stripped):
        return '`while pgrep ...` находит сам себя. Ждите по сохранённому PID: `while kill -0 "$PID"`.'

    if _ROOT_TRAVERSAL_RE.search(stripped + " "):
        return (
            "Рекурсивный обход от `/` упирается в `/mnt/dump3` (11 ТБ, NTFS-3G) и надолго загружает диск. "
            "Ограничьте поиск конкретной папкой (см. docs/data_layout.md)."
        )

    state = _ShellState(cwd=cwd.resolve(strict=False) if cwd is not None else None, text=stripped.lower())
    return _guard_segments(stripped, state)


def _guard_segments(command: str, state: _ShellState) -> str | None:
    text, bodies = _extract_substitutions(command, state)
    for body in bodies:
        if (reason := _guard_segments(body, state.fork())) is not None:
            return reason

    for raw_segment in _split_segments(text):
        segment = raw_segment.strip()
        if not segment:
            continue
        for pattern, rule_reason in _RULES:
            if pattern.search(segment):
                return rule_reason

        tokens = _tokenize(segment)
        _record_assignments(tokens, state)
        argv = _strip_wrappers(tokens)
        if argv and (reason := _check_argv(argv, segment, state)) is not None:
            return reason
    return None


def _shell_c_script(argv: list[str]) -> str | None:
    for idx, token in enumerate(argv[1:], start=1):
        if token.startswith("-") and not token.startswith("--") and "c" in token[1:]:
            return argv[idx + 1] if idx + 1 < len(argv) else None
    return None


def _xargs_command(argv: list[str]) -> list[str]:
    """Команда, которую запустит xargs; аргументы из stdin представлены неизвестным словом."""
    idx = 1
    replace: str | None = None
    while idx < len(argv) and argv[idx].startswith("-"):
        token = argv[idx]
        if token == "-I" and idx + 1 < len(argv):
            replace = argv[idx + 1]
            idx += 2
        elif token.startswith("-I"):
            replace = token[2:]
            idx += 1
        elif token in _XARGS_VALUE_OPTS:
            idx += 2
        else:
            idx += 1
    inner = argv[idx:]
    if not inner:
        return []
    if replace:
        return [t.replace(replace, _XARGS_INPUT) for t in inner]
    return [*inner, _XARGS_INPUT]


def _check_find(argv: list[str], state: _ShellState) -> str | None:
    roots: list[str] = []
    for token in argv[1:]:
        if token.startswith("-") or token in ("(", "!", ")"):
            break
        roots.append(token)
    # `{}` — это объект внутри корня поиска, а не сам корень: `find . -exec rm -rf {} +` не равно `rm -rf .`
    children = [f"{root.rstrip('/') or ''}/{_XARGS_INPUT}" for root in roots or ["."]]
    if "-delete" in argv and (reason := _check_argv(["rm", *children], "", state)) is not None:
        return reason
    for idx, token in enumerate(argv):
        if token not in _FIND_EXEC:
            continue
        inner = list(itertools.takewhile(lambda t: t not in (";", "+"), argv[idx + 1 :]))
        for child in children:
            sub_argv = [t.replace("{}", child) for t in inner]
            if sub_argv and (reason := _check_argv(sub_argv, "", state)) is not None:
                return reason
    return None


def _yandex_write_reason(target: str, risk: Risk) -> str:
    if risk == "hit":
        return (
            f"Прямая запись в `{target}` внутри живого корня Яндекс.Диска ({YANDEX_ROOT}) запрещена: "
            "запись при работающем демоне может испортить или перезаписать оригиналы. Сгенерируйте вне "
            "Яндекс.Диска скрипт, который проверяет `yandex-disk status` после остановки демона "
            "(см. docs/data_layout.md и навык `raf-orientation`)."
        )
    return (
        f"Нельзя определить, куда пишет команда: `{target}` (переменная, `$(...)`, ввод xargs/find или cd, который "
        f"guard не может вычислить), при этом она затрагивает живой корень Яндекс.Диска ({YANDEX_ROOT}). Укажите "
        "буквальные пути или задайте переменную в той же команде; запись в Яндекс.Диск идёт только через "
        "сгенерированный скрипт, который проверяет `yandex-disk status` (см. навык `raf-orientation`)."
    )


def _check_argv(argv: list[str], segment: str, state: _ShellState) -> str | None:
    name = Path(argv[0]).name
    if name == "cd":
        _change_dir(argv, state)
        return None
    if name in _SHELLS and (script := _shell_c_script(argv)) is not None:
        return _guard_segments(strip_text_payloads(script), state.fork())
    if name == "eval":
        return _guard_segments(" ".join(argv[1:]), state)
    if name == "xargs":
        inner = _xargs_command(argv)
        return _check_argv(inner, "", state) if inner else None
    if name == "find" and (reason := _check_find(argv, state)) is not None:
        return reason

    if _dangerous_rm(argv):
        return "Рекурсивный rm для /, ~, $HOME, текущей или родительской папки запрещён."
    if (reason := _check_protected_rm(argv, state)) is not None:
        return reason
    if (reason := _check_pgrep(argv)) is not None:
        return reason

    for target in _segment_write_targets(argv, segment):
        risk = _path_risk(target, YANDEX_ROOT, state)
        if risk == "hit" or (risk == "unknown" and state.in_play(YANDEX_ROOT, _YANDEX_KEYWORDS)):
            return _yandex_write_reason(target, risk)
    return None


def guard_paths(paths: Iterable[Path]) -> str | None:
    for path in paths:
        if path.name == "uv.lock":
            return "Нельзя править uv.lock вручную: этот файл пересоздают `uv add` / `uv remove` / `uv lock`."
        if ".venv" in path.parts:
            return "Нельзя править файлы внутри .venv: этой папкой управляет `uv sync`."
        if _is_under(path, YANDEX_ROOT):
            return (
                f"Прямая правка файлов в живом корне Яндекс.Диска ({YANDEX_ROOT}) запрещена "
                "(см. docs/data_layout.md и навык `raf-orientation`)."
            )
    return None


def cmd_guard(agent: str, payload: dict[str, Any]) -> int:
    command = extract_command(payload)
    cwd_raw = payload.get("cwd")
    cwd = Path(cwd_raw) if isinstance(cwd_raw, str) and cwd_raw else None
    reason = guard_command(command, cwd=cwd) if command else None
    reason = reason or guard_paths(extract_file_paths(payload))
    if reason is None:
        return 0
    reason = f"Заблокировано правилами проекта (см. AGENTS.md): {reason}"
    if agent == "cursor":
        print(json.dumps({"permission": "deny", "user_message": reason, "agent_message": reason}))
        return 0
    if agent == "antigravity":  # при ненулевом коде Antigravity пропускает команду: нужен JSON + код 0
        print(json.dumps({"decision": "deny", "reason": reason}))
        return 0
    print(reason, file=sys.stderr)  # Claude Code, Codex, плагин OpenCode: код 2 блокирует
    return 2


# --------------------------------------------------------------------------------------------- format


def _run(args: list[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=timeout, check=False)


def cmd_format(agent: str, payload: dict[str, Any]) -> int:
    files = [
        str(p)
        for p in extract_file_paths(payload)
        if p.suffix in (".py", ".pyi") and p.is_file() and p.is_relative_to(PROJECT_ROOT) and ".venv" not in p.parts
    ]
    if not files:
        return 0
    uv_ruff = ["uv", "run", "--frozen", "--quiet", "ruff"]
    _run([*uv_ruff, "check", "--fix", "--quiet", *files])
    _run([*uv_ruff, "format", "--quiet", *files])
    remaining = _run([*uv_ruff, "check", "--output-format", "concise", "--quiet", *files])
    if remaining.returncode != 0 and agent == "claude":
        # Claude Code показывает модели stderr хука PostToolUse с кодом 2 (сама правка сохраняется).
        print(
            f"ruff нашёл ошибки, которые не смог исправить автоматически:\n{remaining.stdout.strip()}", file=sys.stderr
        )
        return 2
    return 0


# --------------------------------------------------------------------------------------------- check

CHECKS: list[tuple[str, list[str]]] = [
    ("ruff check", ["uv", "run", "--frozen", "--quiet", "ruff", "check", "."]),
    ("ruff format", ["uv", "run", "--frozen", "--quiet", "ruff", "format", "--check", "."]),
    ("mypy", ["uv", "run", "--frozen", "--quiet", "mypy"]),
    ("pytest", ["uv", "run", "--frozen", "--quiet", "pytest", "-q", "-x", "--no-header"]),
]


def _state_fingerprint() -> str | None:
    """Отпечаток незакоммиченных изменений; None, если проверять нечего."""
    # quotePath=false: иначе git экранирует кириллицу в именах, и содержимое таких файлов не попадёт в отпечаток
    git = _run(["git", "-c", "core.quotePath=false", "status", "--porcelain", "--untracked-files=all"], timeout=30)
    if git.returncode != 0:
        return "no-git"
    relevant = []
    for line in git.stdout.splitlines():
        path = line[3:].split(" -> ")[-1].strip('"')
        if path.endswith((".py", ".pyi", ".toml", ".cfg", ".ini", ".md")) or path.startswith("tests/data/"):
            relevant.append(path)
    if not relevant:
        return None
    digest = hashlib.sha256()
    for rel in sorted(relevant):
        file = PROJECT_ROOT / rel
        digest.update(rel.encode())
        if file.is_file():
            digest.update(file.read_bytes())
    return digest.hexdigest()


def _stamp_file() -> Path:
    git_dir = _run(["git", "rev-parse", "--git-dir"], timeout=30).stdout.strip() or ".git"
    return (PROJECT_ROOT / git_dir / "agent_hooks_last_ok_check").resolve()


def run_checks() -> str | None:
    """Запустить все проверки; вернуть отчёт об ошибках или None, если всё зелёное (или не менялось)."""
    fingerprint = _state_fingerprint()
    if fingerprint is None:
        return None
    stamp = _stamp_file()
    if stamp.is_file() and stamp.read_text().strip() == fingerprint:
        return None
    for name, args in CHECKS:
        result = _run(args, timeout=900)
        if result.returncode != 0:
            output = (result.stdout + result.stderr).strip()
            if len(output) > MAX_FEEDBACK_CHARS:
                output = "...\n" + output[-MAX_FEEDBACK_CHARS:]
            hint = "Исправьте это до завершения работы (см. AGENTS.md, «Критерии готовности»)"
            return f"Проверка {name} не прошла (`{shlex.join(args)}`). {hint}:\n{output}"
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(fingerprint)
    return None


def status_reminder() -> str | None:
    """Напомнить про docs/status.md, если незакоммиченная запись направления новее него (один раз на содержимое)."""
    status_file = PROJECT_ROOT / "docs" / "status.md"
    git = _run(["git", "status", "--porcelain", "-z", "--untracked-files=all", "--", "research"], timeout=30)
    if git.returncode != 0 or not status_file.is_file():
        return None
    changed = [PROJECT_ROOT / entry[3:] for entry in git.stdout.split("\0")]
    status_mtime = status_file.stat().st_mtime
    stale = [
        record
        for record in sorted((PROJECT_ROOT / "research").glob("[!._]*/README.md"))
        if record in changed and record.stat().st_mtime > status_mtime
    ]
    if not stale:
        return None
    digest = hashlib.sha256()
    for record in stale:
        digest.update(str(record).encode())
        digest.update(record.read_bytes())
    stamp = _stamp_file().with_name("agent_hooks_last_status_reminder")
    if stamp.is_file() and stamp.read_text().strip() == digest.hexdigest():
        return None
    stamp.write_text(digest.hexdigest())
    names = ", ".join(f"`{record.parent.name}`" for record in stale)
    return (
        f"Записи направлений изменены позже docs/status.md: {names}. Обновите в нём статус, итог одной фразой, "
        "«Сейчас в работе» и «Открытые вопросы» (навык `finish-experiment`, шаг 6). Статусы `принято` и `отвергнуто` "
        "требуют согласия пользователя. Если состояние не изменилось, ничего не правьте и так и скажите."
    )


def prune_backlog() -> None:
    """Удалить из docs/backlog.md задачи, отмеченные выполненными."""
    script = PROJECT_ROOT / "scripts" / "git_hooks" / "backlog.py"
    result = _run([sys.executable, str(script), "prune"], timeout=30)
    if result.returncode != 0:
        print(f"docs/backlog.md не очищен: {result.stderr.strip()}", file=sys.stderr)


def backlog_reminder() -> str | None:
    """Попросить сверить docs/backlog.md, если есть работа новее него; не чаще раза в час, чтобы не мешать."""
    backlog = PROJECT_ROOT / "docs" / "backlog.md"
    areas = ["research", "src", "scripts", ".agents"]
    git = _run(["git", "status", "--porcelain", "-z", "--untracked-files=all", "--", *areas], timeout=30)
    if git.returncode != 0 or not backlog.is_file():
        return None
    stamp = _stamp_file().with_name("agent_hooks_last_backlog_reminder")
    reminded = stamp.stat().st_mtime if stamp.is_file() else 0.0
    if time.time() - reminded < BACKLOG_REMINDER_SECONDS:
        return None
    seen = max(reminded, backlog.stat().st_mtime)
    changed = [PROJECT_ROOT / entry[3:] for entry in git.stdout.split("\0")]
    if not any(file.is_file() and file.stat().st_mtime > seen for file in changed):
        return None
    stamp.touch()
    return (
        "После последней правки docs/backlog.md менялись файлы проекта. Сверьте список (навык `backlog`): сделанное и "
        "проверенное в этой сессии отметьте `[x]`, хук удалит строку; недоделанное допишите в свою тематику. "
        "Чужие задачи не трогайте. Если менять нечего, ничего не правьте и так и скажите."
    )


def cmd_check(agent: str, payload: dict[str, Any]) -> int:
    prune_backlog()  # до выхода по stop_hook_active: иначе отмеченное после напоминания осталось бы в файле
    # Не зацикливаться: дать агенту один дополнительный круг на исправления, потом отпустить.
    if payload.get("stop_hook_active") or payload.get("continuationActive"):
        return 0
    if agent == "cursor" and (payload.get("status") not in (None, "completed") or payload.get("loop_count", 0) >= 1):
        return 0
    report = run_checks() or status_reminder() or backlog_reminder()
    if report is None:
        return 0
    if agent == "cursor":
        print(json.dumps({"followup_message": report}))
        return 0
    if agent == "antigravity":
        print(json.dumps({"decision": "continue", "reason": report}))
        return 0
    print(report, file=sys.stderr)  # Claude Code / Codex: код 2 на Stop заставляет агента продолжить
    return 2


# --------------------------------------------------------------------------------------------- main

COMMANDS = {"guard": cmd_guard, "format": cmd_format, "check": cmd_check}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("--agent", choices=AGENTS, default="claude")
    args = parser.parse_args(argv)

    raw = sys.stdin.read() if not sys.stdin.isatty() else ""
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    try:
        return COMMANDS[args.command](args.agent, payload)
    except Exception as exc:  # сломанный хук никогда не должен блокировать агента
        print(f"хук агента '{args.command}' упал: {exc!r}", file=sys.stderr)
        return 0 if args.command != "guard" else 1


if __name__ == "__main__":
    sys.exit(main())
