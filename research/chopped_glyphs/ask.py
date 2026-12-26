"""Вопросы моделям: DeepSeek Flash через API, Claude через ``claude -p``, Astra через ``codex exec``.

Ответы кэшируются, расход — в журнал."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import jinja2

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.deepseek_exclusions.messages import (
    MODEL,
    ActualBudget,
    Effort,
    MessagesClient,
    image_block,
    text_block,
    thinking_fields,
)
from research.deepseek_layout.client import load_api_key

from chopped_glyphs.common import OUT
from ocr_utils_2.baseline_exclusions.quota import codex_program, exhausted, read_quota

# Предел трат DeepSeek за всё исследование: 2026-12-26 пользователь сообщил об остатке 7 $ сверх потраченных 3.
MAX_USD = 8.0
# Остаток окна 5 ч и недельного, %, ниже которого Claude больше не спрашиваем.
RESERVE = 10
CLAUDE = ("opus", "sonnet", "haiku")
CODEX = {"astra": "gpt-6.3-astra"}
PROMPTS = Path(__file__).with_name("prompts")
JOURNAL = OUT / "journal.jsonl"
SYSTEM = "You examine pictures of printed text precisely and answer with the required JSON."
_LOCK = threading.Lock()


class QuotaStopError(RuntimeError):
    """Окно Claude близко к пределу: дальше не спрашиваем."""


@dataclass(frozen=True)
class Question:
    """Один запрос: картинка, текст и схема ответа."""

    image: Path
    prompt: str
    schema: dict[str, Any]
    tag: str
    image_first: bool = True


@dataclass(frozen=True)
class Answer:
    """Ответ модели; ``data`` пуст, если JSON не разобран."""

    data: dict[str, Any]
    usd: float
    cached: bool


def render(name: str, lang: str = "en", **values: Any) -> str:
    """Промпт из ``prompts/``."""
    suffix = ".ru.md.j2" if lang == "ru" else ".md.j2"
    text = (PROMPTS / f"{name}{suffix}").read_text(encoding="utf-8")
    return jinja2.Template(text, undefined=jinja2.StrictUndefined).render(**values)


def items(properties: dict[str, Any]) -> dict[str, Any]:
    """Схема ответа ``{"items": [...]}`` с обязательными полями."""
    entry = {"type": "object", "properties": properties, "required": list(properties)}
    return {"type": "object", "properties": {"items": {"type": "array", "items": entry}}, "required": ["items"]}


def journal(row: dict[str, Any]) -> None:
    """Строка расхода."""
    with _LOCK, JOURNAL.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"time": round(time.time()), **row}, ensure_ascii=False) + "\n")


def parse(text: str) -> dict[str, Any]:
    """JSON из ответа, где вокруг может быть разметка."""
    start, stop = text.find("{"), text.rfind("}")
    if start < 0 or stop < start:
        return {}
    try:
        data = json.loads(text[start : stop + 1])
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def key_of(question: Question, model: str, seed: int) -> str:
    """Ключ кэша: модель, картинка, текст, схема, номер повтора."""
    parts = [model, question.prompt, json.dumps(question.schema, sort_keys=True), str(seed), str(question.image_first)]
    return hashlib.sha256("\0".join(parts).encode() + question.image.read_bytes()).hexdigest()[:24]


def ask_claude(question: Question, model: str, seed: int = 0, effort: Effort = Effort.OFF) -> Answer:
    """Один вопрос модели Claude; ей доступно только чтение картинки."""
    # ``OFF`` — усилие по умолчанию: совсем выключить рассуждения ключом нельзя.
    label = model if effort is Effort.OFF else f"{model}:{effort.value}"
    saved = OUT / "cache" / "claude" / f"{key_of(question, label, seed)}.json"
    if saved.exists():
        raw = json.loads(saved.read_text(encoding="utf-8"))
        return Answer(
            raw.get("structured_output") or parse(raw.get("result", "")), raw.get("total_cost_usd", 0.0), True
        )
    program = shutil.which("claude")
    if program is None:
        raise RuntimeError("claude: программа не найдена")
    with tempfile.TemporaryDirectory() as folder:
        shutil.copyfile(question.image, Path(folder) / "sheet.png")
        command = [
            program,
            "-p",
            f"Read the picture sheet.png in the current folder, then answer.\n\n{question.prompt}",
        ]
        command += ["--model", model, "--output-format", "json", "--json-schema", json.dumps(question.schema)]
        command += ["--tools", "Read", "--allowedTools", "Read", "--restricted", "--strict-mcp-config"]
        command += ["--no-session-persistence", "--disable-slash-commands"]
        command += ["--system-prompt", SYSTEM]
        if effort is not Effort.OFF:
            command += ["--effort", effort.value]
        done = subprocess.run(
            command, cwd=folder, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900, check=False
        )
    raw = parse(done.stdout)
    if done.returncode != 0 or raw.get("is_error") or not raw:
        raise RuntimeError(f"claude {model}: код {done.returncode}, {(done.stdout or done.stderr)[:300]}")
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    usd = float(raw.get("total_cost_usd", 0.0))
    journal({"model": label, "tag": question.tag, "usd": usd, "models": list(raw.get("modelUsage", {}))})
    return Answer(raw.get("structured_output") or parse(raw.get("result", "")), usd, False)


def closed(schema: Any) -> Any:
    """Схема, где у каждого объекта запрещены лишние поля: без этого Codex её не принимает."""
    if isinstance(schema, list):
        return [closed(part) for part in schema]
    if not isinstance(schema, dict):
        return schema
    out = {name: closed(part) for name, part in schema.items()}
    return out | {"additionalProperties": False} if schema.get("type") == "object" else out


def ask_codex(question: Question, model: str, seed: int = 0, effort: Effort = Effort.OFF, tries: int = 2) -> Answer:
    """Один вопрос модели Codex: картинка приложена, настроек и правил проекта модель не видит."""
    level = "medium" if effort is Effort.OFF else effort.value
    saved = OUT / "cache" / "codex" / f"{key_of(question, f'{model}:{level}', seed)}.json"
    if saved.exists():
        return Answer(json.loads(saved.read_text(encoding="utf-8")), 0.0, True)
    program, env = codex_program()
    with tempfile.TemporaryDirectory() as folder:
        schema, reply = Path(folder) / "schema.json", Path(folder) / "reply.json"
        schema.write_text(json.dumps(closed(question.schema)), encoding="utf-8")
        command = [program, "exec", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules"]
        command += ["--no-read-memories", "--no-subagents", "-s", "read-only", "-C", folder]
        command += ["-m", CODEX[model], "--effort", level, "-i", str(question.image)]
        command += ["--output-schema", str(schema), "-o", str(reply), "--json", "--", f"{SYSTEM}\n\n{question.prompt}"]
        done = subprocess.run(
            command, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900, check=False
        )
        data = parse(reply.read_text(encoding="utf-8")) if reply.exists() else {}
    if done.returncode != 0 or not data:
        if tries > 1:
            return ask_codex(question, model, seed, effort, tries - 1)
        raise RuntimeError(f"codex {model}: код {done.returncode}, {(done.stdout + done.stderr)[-600:]}")
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    usage = [json.loads(line).get("usage") for line in done.stdout.splitlines() if '"turn.completed"' in line]
    journal({"model": f"{model}:{level}", "tag": question.tag, "usage": usage[-1] if usage else None})
    return Answer(data, 0.0, False)


def ask_deepseek(client: MessagesClient, question: Question, seed: int, effort: Effort, tokens: int) -> Answer:
    """Один вопрос DeepSeek Flash; схема передаётся текстом."""
    text = f"{question.prompt}\nReturn only JSON that follows this schema:\n{json.dumps(question.schema)}"
    content = [image_block(question.image), text_block(text)]
    if not question.image_first:
        content.reverse()
    payload = {"model": MODEL, "max_tokens": tokens, "messages": [{"role": "user", "content": content}]}
    reply = client.send(payload | thinking_fields(effort), question.tag, seed)
    return Answer(parse(reply.text), reply.usage.usd_peak, reply.cached)


def ask_all(
    questions: Sequence[Question], model: str, seed: int = 0, effort: Effort = Effort.OFF, tokens: int = 8000
) -> list[Answer]:
    """Все вопросы одной модели параллельно; у Claude и Codex остаток лимита проверяется до партии."""
    if model in CODEX:
        # У Codex бывает только недельное окно; годятся все, какие он назвал.
        spent = exhausted(read_quota("codex"), RESERVE)
        if spent:
            raise QuotaStopError(f"codex: в окне {spent[0].window} осталось {spent[0].left} %")
        with ThreadPoolExecutor(8) as pool:
            return list(pool.map(lambda q: ask_codex(q, model, seed, effort), questions))
    if model not in CLAUDE:
        budget = ActualBudget(OUT / "deepseek_spend.jsonl", MAX_USD)
        client = MessagesClient(load_api_key(), budget, OUT / "cache" / "deepseek")
        try:
            with ThreadPoolExecutor(24) as pool:
                return list(pool.map(lambda q: ask_deepseek(client, q, seed, effort, tokens), questions))
        finally:
            client.close()
    left = read_quota("claude", "5h")
    week = read_quota("claude", "weekly")
    if exhausted(left, RESERVE) or exhausted(week, RESERVE):
        raise QuotaStopError(f"осталось: окно 5 ч {left[0].left} %, недельное {week[0].left} %")
    with ThreadPoolExecutor(8) as pool:
        answers = list(pool.map(lambda q: ask_claude(q, model, seed, effort), questions))
    after = read_quota("claude", "5h")[0].left
    fresh = sum(not a.cached for a in answers)
    if fresh:
        journal(
            {"model": model, "tag": questions[0].tag, "batch": fresh, "left_before": left[0].left, "left_after": after}
        )
    return answers
