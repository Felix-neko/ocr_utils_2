"""Расход субагентов baseline-exclusions по статьям: разбор журналов Claude Code.

Каждый кусок контекста платится один раз как запись в кэш и потом как чтение на каждом следующем ходу. Поэтому прирост
контекста между соседними ходами раскладывается по тому, что его вызвало (картинка, инструкция, вывод команды), и к
каждой статье прибавляется цена её повторного чтения до конца работы субагента.
"""

import argparse
import base64
from collections import Counter, defaultdict
from collections.abc import Iterator
import csv
from dataclasses import dataclass, field
import io
import json
from pathlib import Path
import re
from typing import Any

from PIL import Image

PRICE_INPUT = 2.0
PRICE_WRITE_5M = 2.5
PRICE_WRITE_1H = 4.0
PRICE_READ = 0.1
PRICE_OUTPUT = 10.0
MILLION = 1_000_000
CHARS_PER_TOKEN = 2.1  # русский текст с путями: 26,6 тыс. знаков инструкции дали около 12,9 тыс. токенов
PIXELS_PER_TOKEN = 750.0


@dataclass
class Turn:
    """Один ответ API и то, что пришло в контекст перед ним."""

    usage: dict[str, Any]
    incoming: Counter[str] = field(default_factory=Counter)


@dataclass
class AgentCost:
    """Итог по одному субагенту: токены и деньги по статьям."""

    name: str
    turns: int = 0
    frames: int = 0
    images: Counter[str] = field(default_factory=Counter)
    tokens: Counter[str] = field(default_factory=Counter)
    write_usd: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    read_usd: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    output_usd: float = 0.0
    total_usd: float = 0.0
    raw: Counter[str] = field(default_factory=Counter)


def image_kind(path: str) -> str:
    """Статья расхода для открытой картинки по её пути."""
    name = Path(path).name
    if "/sheets/" in path:
        return "листы"
    if re.search(r"badges|_all|^all_|zones_m|montage|_zm|full_check|z_over", name):
        return "свои монтажи"
    if name.endswith("__zones.jpg"):
        return "оверлей: вырезы зон"
    if "overlay" in path:
        return "оверлей: кадр"
    if "grid" in name or re.fullmatch(r"(.*_)?\d{4}\.jpg", name):
        return "сетка кадра"
    return "вырезы (сетка)"


def text_kind(tool_input: dict[str, Any], text: str) -> str:
    """Статья расхода для текстового результата инструмента."""
    source = json.dumps(tool_input, ensure_ascii=False)
    is_rules = re.search(r"SKILL\.md|cases\.md|subagent\.md|AGENTS\.md", source) or "Размечать" in text[:20000]
    return "инструкции навыка" if is_rules else "вывод команд"


def block_size(block: dict[str, Any], tool_input: dict[str, Any]) -> Iterator[tuple[str, float, bool]]:
    """Статья, примерный размер в токенах и признак картинки для каждого куска результата."""
    content = block.get("content") or ""
    parts: list[dict[str, Any]] = content if isinstance(content, list) else [{"type": "text", "text": content}]
    for part in parts:
        if part.get("type") == "image":
            data = base64.b64decode(part["source"]["data"])
            width, height = Image.open(io.BytesIO(data)).size
            yield image_kind(str(tool_input.get("file_path", ""))), width * height / PIXELS_PER_TOKEN, True
        else:
            text = str(part.get("text", ""))
            yield text_kind(tool_input, text), len(text) / CHARS_PER_TOKEN, False


def read_turns(path: Path) -> tuple[list[Turn], Counter[str], set[str]]:
    """Ходы без повторов одного message.id, число картинок по статьям и имена просмотренных кадров."""
    turns: dict[str, Turn] = {}
    inputs: dict[str, dict[str, Any]] = {}
    pending: Counter[str] = Counter()
    images: Counter[str] = Counter()
    frames: set[str] = set()
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            record = json.loads(line)
            if record.get("type") not in {"assistant", "user"}:
                continue
            message = record.get("message") or {}
            blocks = message.get("content")
            blocks = blocks if isinstance(blocks, list) else []
            if record["type"] == "assistant":
                message_id = message.get("id", "")
                if message_id not in turns:
                    turns[message_id] = Turn(usage={}, incoming=pending)
                    pending = Counter()
                turns[message_id].usage = message.get("usage") or {}
                for block in blocks:
                    if block.get("type") == "tool_use":
                        frames.update(re.findall(r"IMG_\d+|DSCF\d+", str(block["input"].get("file_path", ""))))
                        inputs[block["id"]] = block["input"]
                continue
            for block in blocks:
                if block.get("type") != "tool_result":
                    continue
                for kind, size, is_image in block_size(block, inputs.get(str(block["tool_use_id"]), {})):
                    pending[kind] += round(size)
                    if is_image:
                        images[kind] += 1
    return list(turns.values()), images, frames


def write_price(usage: dict[str, Any]) -> tuple[int, float]:
    """Записано в кэш токенов и сколько это стоило (часовая запись дороже)."""
    total = int(usage.get("cache_creation_input_tokens") or 0)
    hour = int((usage.get("cache_creation") or {}).get("ephemeral_1h_input_tokens") or 0)
    return total, ((total - hour) * PRICE_WRITE_5M + hour * PRICE_WRITE_1H) / MILLION


def agent_cost(name: str, path: Path) -> AgentCost:
    """Разложить расход одного субагента по статьям."""
    turns, images, frames = read_turns(path)
    cost = AgentCost(name=name, turns=len(turns), frames=len(frames), images=images)
    context: Counter[str] = Counter()
    context_size = 0
    previous_output = 0
    for turn in turns:
        usage = turn.usage
        written, written_usd = write_price(usage)
        cached = int(usage.get("cache_read_input_tokens") or 0)
        fresh = int(usage.get("input_tokens") or 0)
        output = int(usage.get("output_tokens") or 0)
        size = written + cached + fresh
        growth = max(size - context_size, 0)

        added: Counter[str] = Counter()
        if not context:
            added["система, AGENTS.md, задание"] = growth
        else:
            own_text = min(previous_output, growth)
            added["свои ответы в контексте"] = own_text
            estimated = sum(turn.incoming.values())
            sized = turn.incoming.items() if estimated else ()
            for kind, estimate in sized:
                added[kind] += round((growth - own_text) * estimate / estimated)
            if not estimated:
                added["служебное"] += growth - own_text

        rewritten = max(written - growth, 0)
        write_unit = written_usd / written if written else 0.0
        for kind, tokens in added.items():
            cost.tokens[kind] += tokens
            cost.write_usd[kind] += min(written, growth) * write_unit * tokens / max(growth, 1)
        cost.write_usd["перезапись кэша"] += rewritten * write_unit
        total_context = max(sum(context.values()), 1)
        for kind, tokens in context.items():
            cost.read_usd[kind] += cached * PRICE_READ / MILLION * tokens / total_context
        if not context:
            cost.read_usd["система, AGENTS.md, задание"] += cached * PRICE_READ / MILLION

        cost.output_usd += output * PRICE_OUTPUT / MILLION
        cost.total_usd += written_usd + (cached * PRICE_READ + fresh * PRICE_INPUT + output * PRICE_OUTPUT) / MILLION
        cost.raw.update(запись=written, чтение=cached, вход=fresh, выход=output)
        context.update(added)
        context_size = size
        previous_output = output
    return cost


def find_agents(folders: list[Path], agent_type: str, name_filter: str, only_finished: bool) -> list[AgentCost]:
    """Субагенты нужного типа из папок журналов."""
    found = []
    for folder in folders:
        for meta_path in sorted(folder.glob("*.meta.json")):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            log = meta_path.with_name(meta_path.name.replace(".meta.json", ".jsonl"))
            description = str(meta.get("description", ""))
            if meta.get("agentType") != agent_type or not re.search(name_filter, description) or not log.exists():
                continue
            if only_finished and "SubagentHandback" not in log.read_text(encoding="utf-8")[-8000:]:
                continue
            found.append(agent_cost(description, log))
    return found


def main() -> None:
    """Напечатать таблицы и сохранить их в CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path, help="папки subagents, где лежат журналы")
    parser.add_argument("--type", default="bx-marker")
    parser.add_argument("--filter", default="", help="регулярное выражение по описанию субагента")
    parser.add_argument("--all", action="store_true", help="брать и незаконченных")
    parser.add_argument("--out", type=Path, help="куда записать CSV по статьям")
    args = parser.parse_args()

    agents = find_agents(args.folders, args.type, args.filter, not args.all)
    kinds: Counter[str] = Counter()
    write: defaultdict[str, float] = defaultdict(float)
    read: defaultdict[str, float] = defaultdict(float)
    images: Counter[str] = Counter()
    for cost in agents:
        print(
            f"{cost.name:28} кадров {cost.frames:2} ходов {cost.turns:3}  ${cost.total_usd:.3f}  {dict(cost.raw)}"
            f"  картинки {dict(cost.images)}"
        )
        kinds.update(cost.tokens)
        images.update(cost.images)
        for kind, usd in cost.write_usd.items():
            write[kind] += usd
        for kind, usd in cost.read_usd.items():
            read[kind] += usd
    total = sum(cost.total_usd for cost in agents)
    output = sum(cost.output_usd for cost in agents)
    rows: list[tuple[str, int, int, float, float, float]] = [
        (kind, images[kind], kinds[kind], write[kind], read[kind], write[kind] + read[kind])
        for kind in sorted(set(write) | set(read), key=lambda key: -(write[key] + read[key]))
    ]
    rows.append(("выход модели", 0, sum(cost.raw["выход"] for cost in agents), 0.0, 0.0, output))
    header = ["статья", "картинок", "токенов", "запись_usd", "чтение_usd", "всего_usd"]
    frames = sum(cost.frames for cost in agents)
    turns = sum(cost.turns for cost in agents)
    print()
    print(f"субагентов {len(agents)}, кадров {frames}, ходов {turns}, всего ${total:.3f}", end="")
    print(f", на кадр ${total / max(frames, 1):.3f}")
    for row in rows:
        share = row[5] / total if total else 0.0
        print(f"{row[0]:32} {row[1]:4} {row[2]:8}  {row[3]:.3f}  {row[4]:.3f}  {row[5]:.3f}  {share:5.1%}")
    if args.out:
        with args.out.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)


if __name__ == "__main__":
    main()
