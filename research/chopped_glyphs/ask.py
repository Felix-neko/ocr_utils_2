"""Вопросы моделям: DeepSeek Flash (API), Claude (``claude -p``), Codex (``codex exec``), Gemini (``agy -p``).

Ответы кэшируются, расход — в журнал."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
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

import cv2
import jinja2
import numpy as np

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

from chopped_glyphs.common import OUT, read
from ocr_utils_2.baseline_exclusions.quota import codex_program, read_quota

# Предел трат DeepSeek за всё исследование: 2026-12-26 пользователь сообщил об остатке 7 $ сверх потраченных 3.
MAX_USD = 8.0
# Остаток окна 5 ч и недельного, %, ниже которого Claude больше не спрашиваем.
RESERVE = 10
CLAUDE = ("opus", "sonnet", "haiku")
CODEX = {"astra": "gpt-6.3-astra", "sol": "gpt-6.2-sol", "terra": "gpt-6.1-terra", "luna": "gpt-6-luna"}
AGY = {"neon": "gemini-4-neon", "helium": "gemini-helium"}
PROMPTS = Path(__file__).with_name("prompts")
JOURNAL = OUT / "journal.jsonl"
SYSTEM = "You examine pictures of printed text precisely and answer with the required JSON."
_LOCK = threading.Lock()


class QuotaStopError(RuntimeError):
    """Окно подписки близко к пределу или запрещены новые запросы."""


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
    usage: dict[str, int] | None = None


# Кредиты Standard за миллион токенов на 2026-12-26. Вход, кэшированный вход, выход.
RATES = {"astra": (200, 10, 1000), "terra": (25, 1.25, 125), "sol": (50, 2.5, 250), "luna": (2.5, 0.25, 12.5)}


def credits(model: str, usage: dict[str, int]) -> float:
    """Стоимость запроса по шкале Codex Standard, без двойного учёта кэша и рассуждений."""
    price, hit_price, output = RATES[model]
    hit = usage.get("cached_input_tokens", 0)
    return ((usage["input_tokens"] - hit) * price + hit * hit_price + usage["output_tokens"] * output) / 1e6


def token_parts(usage: dict[str, int]) -> tuple[int, int, int, int]:
    """Непересекающиеся токены Codex: свежий вход, кэш провайдера, рассуждения, прочий выход."""
    hit = usage.get("cached_input_tokens", 0)
    reasoning = usage.get("reasoning_output_tokens", 0)
    return usage["input_tokens"] - hit, hit, reasoning, usage["output_tokens"] - reasoning


def agy_token_parts(usage: dict[str, int]) -> tuple[int, int, int, int]:
    """Токены Antigravity: вход, чтение кэша, рассуждения, выход."""
    return (
        usage.get("input_tokens", 0),
        usage.get("cache_read_tokens", 0),
        usage.get("thinking_tokens", 0),
        usage.get("output_tokens", 0),
    )


def _read_engine_quota(engine: str) -> list[Any]:
    """Читает окна лимита движка; для ``agy`` берёт только группу моделей Gemini."""
    return read_quota(engine, group="Gemini") if engine == "agy" else read_quota(engine)


@dataclass
class Run:
    """Общие для всех чтецов и рисовальщиков одного запуска нижние границы остатка в процентах."""

    log: Path | None = None
    offline: bool = False
    compact: bool = False
    codex_week: float = RESERVE
    claude_week: float = RESERVE
    claude_session: float = RESERVE
    agy_week: float = RESERVE
    agy_session: float = RESERVE
    workers: int = 8
    reference: Path | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    serial: str = field(default_factory=lambda: str(time.time_ns()), init=False)
    engines: set[str] = field(default_factory=set, init=False)

    def finish(self, *, stopped: bool = False) -> None:
        """Последний снимок и сводка. При остановке используем уже записанный остаток."""
        if not stopped:
            for engine in sorted(self.engines):
                self.record(engine=engine, quota=[vars(w) for w in _read_engine_quota(engine)], final=True)
        if self.log is None or not self.log.exists():
            return
        with self.log.open(encoding="utf-8") as fh:
            rows = [r for line in fh if (r := json.loads(line)).get("run") == self.serial]
        for label in sorted({r["model"] for r in rows if "model" in r}):
            entries = [r for r in rows if r.get("model") == label]
            hits = sum(bool(r.get("cached")) for r in entries)
            failures = sum("error" in r for r in entries)
            spent = [r for r in entries if not r.get("cached")]
            msg = f"{label}: новых запросов {len(spent)}, из кэша {hits}, ошибок {failures}"
            if spent and label.partition(":")[0] in CODEX:
                cost = sum(r.get("credits") or 0 for r in spent)
                missing = sum(r.get("credits") is None for r in spent)
                msg += f", Standard {cost:.2f} кр., без счётчиков {missing}"
            print(msg, flush=True)
            if label.partition(":")[0] in CODEX:
                for drawing, title in ((False, "чтение"), (True, "линии")):
                    parts = [
                        token_parts(r["usage"])
                        for r in spent
                        if r.get("usage") and (":pen:" in r["tag"] or ":lines:" in r["tag"]) == drawing
                    ]
                    if parts:
                        fresh, hit, reasoning, rest = (sum(column) for column in zip(*parts, strict=True))
                        print(
                            f"  {title}, токены: вход {fresh}, кэш {hit}, рассуждения {reasoning}, прочий выход {rest}",
                            flush=True,
                        )
            if label.partition(":")[0] in AGY:
                for drawing, title in ((False, "чтение"), (True, "линии")):
                    parts = [
                        agy_token_parts(r["usage"])
                        for r in spent
                        if r.get("usage") and (":pen:" in r["tag"] or ":lines:" in r["tag"]) == drawing
                    ]
                    if parts:
                        fresh, hit, reasoning, output = (sum(column) for column in zip(*parts, strict=True))
                        print(
                            f"  {title}, токены: вход {fresh}, кэш {hit}, рассуждения {reasoning}, выход {output}",
                            flush=True,
                        )
        for engine in sorted(self.engines):
            snapshots = [r["quota"] for r in rows if r.get("engine") == engine]
            if snapshots:
                for w in snapshots[-1]:
                    first = next(
                        (v for v in snapshots[0] if v["group"] == w["group"] and v["window"] == w["window"]), None
                    )
                    if first:
                        print(f"{engine} {w['window']} [{w['group']}]: остаток {first['left']} → {w['left']} %")

    def __post_init__(self) -> None:
        if not 1 <= self.workers <= 8 or not all(
            RESERVE <= n <= 100
            for n in (self.codex_week, self.claude_week, self.claude_session, self.agy_week, self.agy_session)
        ):
            raise ValueError("Нужно от 1 до 8 процессов и остатки от 10 до 100 %")

    def record(self, **row: Any) -> None:
        """Журнал конкретного прогона, включая попадания в кэш."""
        if self.log is not None:
            journal({"run": self.serial, **row}, self.log)

    def sheet(self, path: Path) -> Path:
        """Для старых кэшей: разрешить лишь единичные расхождения округления OpenCV в сохранённом листе."""
        if self.reference is None:
            return path
        original = self.reference / path.parent.name / path.name
        if not original.is_file():
            return path
        old, fresh = read(original), read(path)
        if old.shape == fresh.shape:
            diff = cv2.absdiff(old, fresh)
            if diff.max() <= 1 and np.mean(diff != 0) < 0.001:
                return original
        return path

    def check(self, engine: str) -> None:
        """Не начинать новую волну запросов при достижении границы в любом окне."""
        if self.offline:
            raise QuotaStopError(f"{engine}: нет ответа в кэше, сетевые запросы запрещены")
        windows = _read_engine_quota(engine)
        self.engines.add(engine)
        self.record(engine=engine, quota=[vars(w) for w in windows])
        if engine == "codex":
            limits = {"weekly": self.codex_week}
        elif engine == "agy":
            limits = {"weekly": self.agy_week, "5h": self.agy_session}
        else:
            limits = {"weekly": self.claude_week, "5h": self.claude_session}
        for kind, floor in limits.items():
            if (floor > RESERVE or engine in ("claude", "agy")) and not any(w.window == kind for w in windows):
                raise QuotaStopError(f"{engine}: нет данных для окна {kind}")
        for w in windows:
            if w.left <= limits.get(w.window, RESERVE):
                raise QuotaStopError(f"{engine}: в окне {w.window} осталось {w.left} %")


def render(name: str, lang: str = "en", **values: Any) -> str:
    """Промпт из ``prompts/``."""
    suffix = ".ru.md.j2" if lang == "ru" else ".md.j2"
    text = (PROMPTS / f"{name}{suffix}").read_text(encoding="utf-8")
    return jinja2.Template(text, undefined=jinja2.StrictUndefined).render(**values)


def items(properties: dict[str, Any]) -> dict[str, Any]:
    """Схема ответа ``{"items": [...]}`` с обязательными полями."""
    entry = {"type": "object", "properties": properties, "required": list(properties)}
    return {"type": "object", "properties": {"items": {"type": "array", "items": entry}}, "required": ["items"]}


def journal(row: dict[str, Any], path: Path | None = None) -> None:
    """Строка расхода."""
    target = JOURNAL if path is None else path
    with _LOCK, target.open("a", encoding="utf-8") as fh:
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


def save_answer(path: Path, raw: dict[str, Any]) -> None:
    """Незавершённый запрос не должен оставлять битую запись при перезапуске."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as fh:
        json.dump(raw, fh, ensure_ascii=False)
    Path(fh.name).replace(path)


def ask_claude(question: Question, model: str, seed: int = 0, effort: Effort = Effort.OFF) -> Answer:
    """Один вопрос модели Claude; ей доступно только чтение картинки."""
    # ``OFF`` — усилие по умолчанию: совсем выключить рассуждения ключом нельзя.
    label = model if effort is Effort.OFF else f"{model}:{effort.value}"
    saved = OUT / "cache" / "claude" / f"{key_of(question, label, seed)}.json"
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
    if not isinstance((raw.get("structured_output") or parse(raw.get("result", ""))).get("items"), list):
        raise RuntimeError(f"claude {model}: нет массива items")
    save_answer(saved, raw)
    usd = float(raw.get("total_cost_usd", 0.0))
    journal({"model": label, "tag": question.tag, "usd": usd, "models": list(raw.get("modelUsage", {}))})
    return Answer(raw.get("structured_output") or parse(raw.get("result", "")), usd, False, raw.get("usage"))


def closed(schema: Any) -> Any:
    """Схема, где у каждого объекта запрещены лишние поля: без этого Codex её не принимает."""
    if isinstance(schema, list):
        return [closed(part) for part in schema]
    if not isinstance(schema, dict):
        return schema
    out = {name: closed(part) for name, part in schema.items()}
    return out | {"additionalProperties": False} if schema.get("type") == "object" else out


def label_of(model: str, effort: Effort, compact: bool) -> str:
    """Не смешивать ответы с разным усилием и набором инструментов."""
    if model in CODEX or model in AGY:
        level = "medium" if effort is Effort.OFF else effort.value
        return f"{model}:{level}" + (":compact" if compact else "")
    return model if effort is Effort.OFF else f"{model}:{effort.value}"


def ask_agy(
    question: Question, model: str, seed: int = 0, effort: Effort = Effort.OFF, compact: bool = False
) -> Answer:
    """Один вопрос Gemini через ``agy -p`` в пустой папке с приложенным изображением."""
    label = label_of(model, effort, compact)
    level = label.split(":")[1]
    saved = OUT / "cache" / "agy" / f"{key_of(question, label, seed)}.json"
    program = shutil.which("agy")
    if program is None:
        raise RuntimeError("agy: программа не найдена")
    strict_schema = closed(question.schema)
    if compact:
        lead = (
            "Read the picture sheet.png in the current folder ONCE using read_file in high resolution, "
            "then answer immediately.\n"
            "IMPORTANT: Do NOT call run_command, write_file, edit_file, or any other tools. "
            "Do NOT run Python or shell scripts. Examine sheet.png visually and output the JSON directly.\n"
        )
    else:
        lead = "Read the picture sheet.png in the current folder in high resolution, then answer.\n"
    prompt = (
        f"{lead}"
        f"{SYSTEM}\n\n"
        f"{question.prompt}\n\n"
        f"Return ONLY valid JSON matching this schema:\n{json.dumps(strict_schema)}"
    )
    with tempfile.TemporaryDirectory() as folder:
        shutil.copyfile(question.image, Path(folder) / "sheet.png")
        schema_path = Path(folder) / "schema.json"
        schema_path.write_text(json.dumps(strict_schema), encoding="utf-8")
        command = [
            program,
            "-p",
            prompt,
            "--model",
            f"{AGY[model]}-{level}",
            "--output-format",
            "json",
            "--json-schema",
            str(schema_path),
            "--disable-slash-commands",
            "--mode",
            "plan" if compact else "auto",
            "--print-timeout",
            "900s",
        ]
        done = subprocess.run(
            command, cwd=folder, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=960, check=False
        )
    raw = parse(done.stdout)
    structured = raw.get("structured_output")
    data = structured if isinstance(structured, dict) else parse(str(raw.get("response", "")))
    usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else None
    journal(
        {
            "model": label,
            "tag": question.tag,
            "usage": usage,
            "seconds": raw.get("duration_seconds"),
            "turns": raw.get("num_turns"),
            "exit": done.returncode,
        }
    )
    if done.returncode != 0 or raw.get("status") != "SUCCESS" or not isinstance(data.get("items"), list):
        raise RuntimeError(f"agy {model}: код {done.returncode}, {(done.stdout + done.stderr)[-600:]}")
    save_answer(
        saved,
        {
            "data": data,
            "usage": usage,
            "duration_seconds": raw.get("duration_seconds"),
            "num_turns": raw.get("num_turns"),
        },
    )
    return Answer(data, 0.0, False, usage)


def ask_codex(
    question: Question, model: str, seed: int = 0, effort: Effort = Effort.OFF, compact: bool = False
) -> Answer:
    """Один вопрос Codex в пустой папке с приложенным изображением."""
    label = label_of(model, effort, compact)
    level = label.split(":")[1]
    saved = OUT / "cache" / "codex" / f"{key_of(question, label, seed)}.json"
    program, env = codex_program()
    with tempfile.TemporaryDirectory() as folder:
        schema, reply = Path(folder) / "schema.json", Path(folder) / "reply.json"
        schema.write_text(json.dumps(closed(question.schema)), encoding="utf-8")
        command = [program, "exec", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules"]
        command += ["--no-read-memories", "--no-subagents", "-s", "read-only", "-C", folder]
        if compact:
            command += ["--web-search", "disabled", "--disable", "shell_tool", "--disable", "unified_exec"]
        command += ["-m", CODEX[model], "--effort", level, "-i", str(question.image.resolve())]
        command += ["--output-schema", str(schema), "-o", str(reply), "--json", "--", f"{SYSTEM}\n\n{question.prompt}"]
        done = subprocess.run(
            command, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900, check=False
        )
        data = parse(reply.read_text(encoding="utf-8")) if reply.exists() else {}
    events = [parse(line) for line in done.stdout.splitlines()]
    usage = next((e.get("usage") for e in reversed(events) if e.get("type") == "turn.completed"), None)
    tools = [e["item"]["type"] for e in events if e.get("type") == "item.completed" and "item" in e]
    journal({"model": label, "tag": question.tag, "usage": usage, "events": tools, "exit": done.returncode})
    if done.returncode != 0 or not isinstance(data.get("items"), list):
        raise RuntimeError(f"codex {model}: код {done.returncode}, {(done.stdout + done.stderr)[-600:]}")
    save_answer(saved, {"data": data, "usage": usage})
    return Answer(data, 0.0, False, usage)


def ask_deepseek(client: MessagesClient, question: Question, seed: int, effort: Effort, tokens: int) -> Answer:
    """Один вопрос DeepSeek Flash; схема передаётся текстом."""
    text = f"{question.prompt}\nReturn only JSON that follows this schema:\n{json.dumps(question.schema)}"
    content = [image_block(question.image), text_block(text)]
    if not question.image_first:
        content.reverse()
    payload = {"model": MODEL, "max_tokens": tokens, "messages": [{"role": "user", "content": content}]}
    reply = client.send(payload | thinking_fields(effort), question.tag, seed)
    return Answer(parse(reply.text), reply.usage.usd_peak, reply.cached)


def cached_answer(path: Path, engine: str) -> Answer | None:
    """Читает ответы нового и старого формата. Повреждённую запись нельзя принимать за пустую правку."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Повреждён кэш {path}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Повреждён кэш {path}")
    data = (
        raw.get("data", raw)
        if engine in ("codex", "agy")
        else raw.get("structured_output") or parse(raw.get("result", ""))
    )
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ValueError(f"Кэш без массива items: {path}")
    return Answer(data, raw.get("total_cost_usd", 0.0), True, raw.get("usage"))


def ask_all(
    questions: Sequence[Question],
    model: str,
    seed: int = 0,
    effort: Effort = Effort.OFF,
    tokens: int = 8000,
    *,
    run: Run | None = None,
) -> list[Answer]:
    """Сначала кэш. В подписках каждую волну и повтор ограничивает один общий контроль."""
    run = run or Run()
    if model not in CODEX and model not in CLAUDE and model not in AGY and model != "deepseek":
        raise ValueError(f"Неизвестная модель: {model}")
    if not questions:
        return []
    if model == "deepseek":
        if run.offline:
            raise QuotaStopError("Автономный режим доступен для Codex, Claude и Antigravity")
        budget = ActualBudget(OUT / "deepseek_spend.jsonl", MAX_USD)
        client = MessagesClient(load_api_key(), budget, OUT / "cache" / "deepseek")
        try:
            with ThreadPoolExecutor(24) as pool:
                return list(pool.map(lambda q: ask_deepseek(client, q, seed, effort, tokens), questions))
        finally:
            client.close()

    engine = "codex" if model in CODEX else "agy" if model in AGY else "claude"
    label = label_of(model, effort, run.compact)
    if run.reference:
        questions = [replace(q, image=run.sheet(q.image)) for q in questions]
    keys = [key_of(q, label, seed) for q in questions]
    unique = dict(zip(keys, questions, strict=True))
    found: dict[str, Answer] = {}

    def fetch(key: str, attempt: int = 1, cached: Answer | None = None) -> None:
        question = unique[key]
        start = time.monotonic()
        info = dict(model=label, tag=question.tag, image=question.image.name, key=key, attempt=attempt)
        try:
            if cached is not None:
                answer = cached
            elif engine == "codex":
                answer = ask_codex(question, model, seed, effort, run.compact)
            elif engine == "agy":
                answer = ask_agy(question, model, seed, effort, run.compact)
            else:
                answer = ask_claude(question, model, seed, effort)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            run.record(**info, error=type(exc).__name__, seconds=time.monotonic() - start)
            if attempt == 2 or engine == "claude":
                raise
            return
        cost = credits(model, answer.usage) if model in CODEX and answer.usage else None
        run.record(
            **info,
            cached=answer.cached,
            seconds=time.monotonic() - start,
            usage=answer.usage,
            credits=cost,
            usd=answer.usd,
        )
        found[key] = answer

    with run.lock:
        for key in unique:
            cached = cached_answer(OUT / "cache" / engine / f"{key}.json", engine)
            if cached is not None:
                fetch(key, cached=cached)
        with ThreadPoolExecutor(run.workers) as pool:
            for attempt in (1, 2):
                todo = [key for key in unique if key not in found]
                for start in range(0, len(todo), run.workers):
                    run.check(engine)
                    jobs = [pool.submit(fetch, key, attempt) for key in todo[start : start + run.workers]]
                    for job in jobs:
                        job.result()
    return [found[key] for key in keys]
