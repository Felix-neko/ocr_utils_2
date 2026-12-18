#!/usr/bin/env python3
"""Git-хук commit-msg: вырезает из сообщения коммита подписи ИИ-агентов и ссылки на их сессии.

Настройка ``attribution`` действует только в Claude Code, а этот хук — при любом агенте и клиенте git.
Соавторы-люди сохраняются. Только stdlib: хук запускается любым ``python3`` без venv проекта.
"""

from __future__ import annotations

from pathlib import Path
import re
import sys

_AGENT = (
    r"(?:claude(?:\s+code)?|codex|cursor(?:\s+agent)?|(?:github\s+)?copilot|gemini(?:\s+cli)?"
    r"|opencode|antigravity)"
)
_MODEL = r"(?:\s+(?:opus|sonnet|haiku|fable|[\d.]+|\([^)]*\)))*"

# Все шаблоны привязаны к началу строки: упоминание агента внутри обычного текста не считается подписью.
_PATTERNS = [
    # Имя целиком состоит из названия агента и модели, поэтому «Claude Monet <...>» не подходит
    re.compile(rf"co-authored-by:\s*{_AGENT}{_MODEL}\s*(?:<[^>]*>)?\s*$", re.IGNORECASE),
    re.compile(r"co-authored-by:.*<[^>]*@(?:anthropic\.com|openai\.com|cursor\.com|opencode\.ai)>\s*$", re.IGNORECASE),
    re.compile(r"(?:claude-|codex-)?session(?:-id|-url)?:\s*\S+\s*$", re.IGNORECASE),
    re.compile(r"https://claude\.ai/code/\S+\s*$", re.IGNORECASE),
    re.compile(rf"(?:🤖\s*)?generated (?:with|by) \[?{_AGENT}\b(?:\]\([^)]*\))?\.?\s*$", re.IGNORECASE),
]


def strip_attribution(message: str) -> tuple[str, list[str]]:
    """Вернуть сообщение без подписей агентов и список вырезанных строк."""
    kept: list[str] = []
    removed: list[str] = []
    for line in message.splitlines():
        is_attribution = any(pattern.match(line) for pattern in _PATTERNS)
        (removed if is_attribution else kept).append(line)
    if not removed:
        return message, []
    cleaned = "\n".join(kept).rstrip()
    return (f"{cleaned}\n" if cleaned else ""), removed


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: strip_ai_attribution.py <файл сообщения коммита>", file=sys.stderr)
        return 2
    message_file = Path(argv[0])
    cleaned, removed = strip_attribution(message_file.read_text(encoding="utf-8"))
    if removed:
        message_file.write_text(cleaned, encoding="utf-8")
        print("Из сообщения коммита вырезаны подписи ИИ-агентов:", *removed, sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
