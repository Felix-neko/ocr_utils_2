"""Остаток лимита подписки у разных ИИ-движков: Claude Code, Codex, Antigravity.

Каждый движок спрашиваем его же программой, без обращения к модели: ``claude -p /usage``, ``codex app-server``,
``agy -p /usage``. Остаток не оценивается по времени или счётчикам токенов: нет свежих данных — ``QuotaError``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time

WINDOW_5H = "5h"
WINDOW_WEEK = "weekly"
READ_TIMEOUT = 60.0

_CLAUDE_LINE = re.compile(r"^Current (session|week)(?: \(([^)]*)\))?: (\d+(?:\.\d+)?)% used(.*)$", re.MULTILINE)
_MINUTES = {300: WINDOW_5H, 10080: WINDOW_WEEK}


class QuotaError(RuntimeError):
    """Остаток лимита узнать не удалось: программы нет, она не ответила или ответ непонятен."""


@dataclass(frozen=True)
class QuotaWindow:
    """Одно окно лимита: ``left`` — остаток в процентах, ``group`` — группа моделей, ``resets`` — время сброса."""

    engine: str
    window: str
    left: float
    group: str = ""
    resets: str = ""


def parse_claude(text: str) -> list[QuotaWindow]:
    """Окна из текста ``/usage`` Claude Code (там проценты расхода, а не остатка)."""
    windows = []
    for kind, group, used, tail in _CLAUDE_LINE.findall(text):
        resets = re.search(r"resets (.+)$", tail)
        window = WINDOW_5H if kind == "session" else WINDOW_WEEK
        windows.append(QuotaWindow("claude", window, _left(used), group, resets.group(1).strip() if resets else ""))
    return windows


def parse_codex(data: Mapping[str, object], now: float) -> list[QuotaWindow]:
    """Окна из ответа ``account/rateLimits/read``; устаревший снимок (сброс уже прошёл) — ошибка."""
    by_id = data.get("rateLimitsByLimitId")
    buckets = dict(by_id) if isinstance(by_id, Mapping) and by_id else {"codex": data.get("rateLimits")}
    windows = []
    for limit_id, bucket in buckets.items():
        if not isinstance(bucket, Mapping):
            continue
        for key in ("primary", "secondary"):
            item = bucket.get(key)
            if not isinstance(item, Mapping):
                continue
            resets_at = item.get("resetsAt")
            resets = ""
            if isinstance(resets_at, int | float):
                if resets_at <= now:
                    raise QuotaError("codex: снимок лимита устарел")
                resets = datetime.fromtimestamp(resets_at).astimezone().isoformat(timespec="minutes")
            minutes = item.get("windowDurationMins")
            name = _MINUTES.get(minutes, f"{minutes}min") if isinstance(minutes, int) else "?"
            windows.append(QuotaWindow("codex", name, _left(item.get("usedPercent")), str(limit_id), resets))
    return windows


def parse_agy(text: str) -> list[QuotaWindow]:
    """Окна из JSON-ответа ``agy -p /usage --output-format json``."""
    try:
        groups = json.loads(text)["command"]["data"]["groups"]
        return [
            QuotaWindow(
                "agy",
                str(bucket["window"]),
                _left(100 - 100 * float(bucket["remaining_fraction"])),
                str(group["name"]),
                str(bucket.get("reset_time", "")),
            )
            for group in groups
            for bucket in group["buckets"]
        ]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise QuotaError(f"agy: непонятный ответ /usage ({type(exc).__name__})") from exc


def read_claude() -> list[QuotaWindow]:
    """Лимиты подписки Claude Code."""
    return parse_claude(_run([_program("claude"), "-p", "/usage"]))


def read_agy() -> list[QuotaWindow]:
    """Лимиты Antigravity CLI."""
    return parse_agy(_run([_program("agy"), "-p", "/usage", "--output-format", "json"]))


def codex_program() -> tuple[str, dict[str, str]]:
    """Программа Codex и окружение для неё; без ``codex`` в PATH берётся копия из PyCharm."""
    env = os.environ.copy()
    agents = Path.home() / ".cache/JetBrains"
    found = shutil.which("codex")
    if found is None:
        bundled = _newest(agents.glob("*/acp-agents/codex-acp/*/node_modules/.bin/codex"))
        if bundled is None:
            raise QuotaError("codex: программа не найдена")
        found = str(bundled)
        node = _newest(agents.glob("*/acp-agents/.runtimes/node/*/bin"))
        if node is not None:
            env["PATH"] = f"{node}{os.pathsep}{env.get('PATH', '')}"
    return found, env


def read_codex() -> list[QuotaWindow]:
    """Лимиты Codex через его локальный app-server."""
    return parse_codex(_codex_answer(*codex_program()), time.time())


READERS: dict[str, Callable[[], list[QuotaWindow]]] = {
    "claude": read_claude,
    "codex": read_codex,
    "agy": read_agy,
}


def read_quota(engine: str, window: str = "", group: str = "") -> list[QuotaWindow]:
    """Окна лимита движка.

    Args:
        engine: Ключ из ``READERS``.
        window: Только это окно (``5h``, ``weekly``); пусто — все.
        group: Только группы моделей, в названии которых есть эта строка (без учёта регистра).

    Raises:
        QuotaError: Движок неизвестен, не ответил или подходящих окон в ответе нет.
    """
    reader = READERS.get(engine)
    if reader is None:
        raise QuotaError(f"неизвестный движок {engine!r}, есть: {', '.join(READERS)}")
    windows = reader()
    chosen = [w for w in windows if window in ("", w.window) and group.lower() in w.group.lower()]
    if not chosen:
        known = ", ".join(f"{w.window} [{w.group}]" for w in windows) or "нет ни одного"
        raise QuotaError(f"{engine}: нет окна {window or 'любого'} [{group}]; в ответе: {known}")
    return chosen


def exhausted(windows: Iterable[QuotaWindow], reserve: float) -> list[QuotaWindow]:
    """Окна, где осталось не больше ``reserve`` процентов."""
    return [w for w in windows if w.left <= reserve]


def _left(used: object) -> float:
    try:
        value = float(str(used))
    except ValueError as exc:
        raise QuotaError(f"непонятный процент расхода: {used!r}") from exc
    if not 0 <= value <= 100:
        raise QuotaError(f"процент расхода вне 0…100: {used!r}")
    return round(100 - value, 2)


def _program(name: str) -> str:
    found = shutil.which(name)
    if found is None:
        raise QuotaError(f"{name}: программа не найдена в PATH")
    return found


def _newest(paths: Iterable[Path]) -> Path | None:
    return max(paths, key=lambda p: p.stat().st_mtime, default=None)


def _run(command: Sequence[str]) -> str:
    # Пустой каталог: иначе движок загрузит инструкции и хуки проекта.
    with tempfile.TemporaryDirectory() as empty:
        try:
            done = subprocess.run(
                command,
                cwd=empty,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=READ_TIMEOUT,
                check=True,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise QuotaError(f"{Path(command[0]).name}: лимит не прочитан ({type(exc).__name__})") from exc
    return done.stdout


def _codex_answer(program: str, env: Mapping[str, str]) -> dict[str, object]:
    requests: list[dict[str, object]] = [
        {
            "id": 1,
            "method": "initialize",
            "params": {"clientInfo": {"name": "bx_quota", "version": "1.0"}},
        },
        {"method": "initialized", "params": {}},
        {"id": 2, "method": "account/rateLimits/read", "params": {"excludeResetCreditDetails": True}},
    ]
    with tempfile.TemporaryDirectory() as empty:
        try:
            proc = subprocess.Popen(
                [program, "app-server", "--stdio"],
                cwd=empty,
                env=dict(env),
                text=True,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            raise QuotaError(f"codex: не запустился ({type(exc).__name__})") from exc
        return _codex_dialog(proc, requests)


def _codex_dialog(proc: subprocess.Popen[str], requests: Sequence[dict[str, object]]) -> dict[str, object]:
    assert proc.stdin is not None
    assert proc.stdout is not None
    # Чтение строк блокирует: при зависшем сервере его прерывает таймер.
    timer = threading.Timer(READ_TIMEOUT, proc.kill)
    timer.start()
    try:
        for request in requests:
            proc.stdin.write(json.dumps(request) + "\n")
            proc.stdin.flush()
            if "id" not in request:
                continue
            answer = _codex_response(proc.stdout, request["id"])
        return answer
    except (OSError, json.JSONDecodeError) as exc:
        raise QuotaError(f"codex: сбой обмена ({type(exc).__name__})") from exc
    finally:
        timer.cancel()
        proc.kill()
        proc.wait()
        proc.stdin.close()
        proc.stdout.close()


def _codex_response(lines: Iterable[str], request_id: object) -> dict[str, object]:
    for line in lines:
        message = json.loads(line)
        if message.get("id") != request_id:
            continue
        if "error" in message:
            raise QuotaError(f"codex: {str(message['error'].get('message', 'ошибка'))[:120]}")
        result: dict[str, object] = message["result"]
        return result
    raise QuotaError("codex: сервер не ответил")
