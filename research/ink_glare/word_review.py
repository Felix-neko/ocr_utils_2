"""Два независимых отсмотра и третейский просмотр разногласий."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import subprocess
import tempfile
import time
from typing import Any

from chopped_glyphs.common import safe_output
import cv2
from jinja2 import Template
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ink_glare.review_data import key, load, save
from ocr_utils_2.baseline_exclusions.quota import QuotaError, codex_program, read_quota

MARKS = " lmh"
LOC = re.compile(r"([^\s@])@(\d{1,3}):([^\s|]+)")
SEED = 281226


@dataclass(frozen=True)
class ReviewLimit:
    """Дата сброса и минимальный остаток недельной квоты для одного запуска."""

    week: str
    floor: int = 78

    def __post_init__(self) -> None:
        if not 50 <= self.floor <= 100:
            raise ValueError("Остаток недельной квоты должен быть от 50 до 100%")


def queue(marks: list[str]) -> list[int]:
    """Длина списка не ограничивает число перепроверок."""
    return [i for i, v in enumerate(marks) if v]


def resolve(labels: list[str]) -> str:
    """Два уверенных голоса. При разной силе двух подтверждений оставить более слабое."""
    positive = sorted(MARKS.index(v) for v in labels if v in ("l", "m", "h"))
    if len(positive) >= 2:
        return MARKS[positive[-2]]
    return "" if labels.count("") >= 2 else "?"


def parse(answer: str, detail: bool) -> str:
    """Структурная проверка локализации без проверки правописания слова."""
    answer = answer.strip()
    if answer in {"", "?"}:
        return answer
    levels = []
    for part in answer.split("|"):
        if not part.strip():
            raise ValueError(answer)
        label, *details = part.split()
        if label not in ("l", "m", "h"):
            raise ValueError(answer)
        if detail:
            pos = set()
            for item in details:
                match = LOC.fullmatch(item)
                if not match or int(match[2]) > 100:
                    raise ValueError(answer)
                pos.add(int(match[2]))
            if not pos or len(pos) != len(details) or (label != "h" and len(pos) != MARKS.index(label)):
                raise ValueError(answer)
        levels.append(MARKS.index(label))
    return MARKS[max(levels)]


def quota(limit: ReviewLimit) -> float:
    values = {v.window: v for v in read_quota("codex") if v.group == "codex"}
    w = values.get("weekly")
    if (
        w is None
        or w.resets[:10] != limit.week
        or w.left <= limit.floor
        or ("5h" in values and values["5h"].left <= 15)
    ):
        raise QuotaError(f"Остановка по лимиту {values}")
    return w.left


def connectivity(after: Image.Image) -> Image.Image:
    """Три порога, маленькие островки выделены лишь для навигации."""
    gray = np.asarray(after.convert("L"))
    _, labels, stats, _ = cv2.connectedComponentsWithStats((gray <= 125).astype("uint8"), connectivity=4)
    h, w = gray.shape
    area = stats[:, 4]
    small = (
        (area >= 4) & (area <= max(12, min(90, h * h * 0.022))) & (stats[:, 1] > 0) & (stats[:, 1] + stats[:, 3] < h)
    )
    small[0] = False
    guide = np.full((h, w, 3), 255, np.uint8)
    guide[gray <= 179] = (164, 218, 237)
    guide[gray <= 125] = (69, 92, 104)
    guide[gray <= 48] = (12, 27, 34)
    guide[small[labels]] = (250, 103, 10)
    return Image.fromarray(guide)


def render(root: Path, group: list[list[str]], detail: bool) -> Image.Image:
    """Метки вынесены за вырезку, нижний ряд сохраняет форму каждого пикселя."""
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 19)
    cards = []
    for i, identifiers in enumerate(group, 1):
        pictures = []
        for ident in identifiers:
            with Image.open(root / "raw" / (ident + ".png")) as source:
                im = source.convert("RGB")
            w, h = im.width, im.height // 2
            if h > 2 * w:
                im = Image.fromarray(np.vstack([np.rot90(a, 3) for a in np.split(np.asarray(im), 2)]))
                w, h = h, w
            after = im.crop((0, h, w, 2 * h))
            if detail:
                guide = connectivity(after)
                extra = 0
                orange = np.asarray(guide)[:, :, 0] == 250
                yy, xx = np.nonzero(orange)
                core = xx[(yy > 0.19 * h) & (yy < 0.79 * h)]
                if 0 < len(core) < 0.07 * h * w:
                    extra = min(h * 3, 170)
                card = Image.new("RGB", (48 + w * 3, h * 6 + 14 + extra), "#f3f5f6")
                if extra:
                    middle = int(np.median(core))
                    sx = max(0, middle - extra // 7)
                    ex = min(w, middle + extra // 7)
                    region = after.crop((sx, 0, ex, h))
                    z = min((3 * w) // region.width, 6)
                    inset = region.resize((region.width * z, h * z), Image.Resampling.NEAREST)
                    top = max(0, int(np.median(yy) * z) - extra // 2)
                    inset = inset.crop((0, top, inset.width, min(inset.height, top + extra)))
                    card.paste(inset, (48 + (3 * w - inset.width) // 2, h * 6 + 14))

                card.paste(im.crop((0, 0, w, h)), (48 + w, 0))
                card.paste(guide.resize((2 * w, 2 * h), Image.Resampling.NEAREST), (48 + w // 2, h + 2))
                card.paste(after.resize((3 * w, 3 * h), Image.Resampling.NEAREST), (48, 3 * h + 4))
                draw = ImageDraw.Draw(card)
                for x in range(11):
                    a = min(card.width - 1, 48 + round(x * w * 0.3))
                    draw.line((a, 6 * h + 5, a, 6 * h + 12), fill="#43647b", width=2)
            else:
                after.thumbnail((253, 58), Image.Resampling.LANCZOS)
                pictures.append(after)
        if not detail:
            card = Image.new("RGB", (279, 26 + 61 * len(pictures)), "white")
            draw = ImageDraw.Draw(card)
            for n, pic in enumerate(pictures):
                y = 26 + 61 * n
                card.paste(pic, (26 + (253 - pic.width) // 2, y + (58 - pic.height) // 2))
                draw.text((12, y + 30), str(n + 1), font=font, anchor="mm", fill="#233c4d")
        x1, y1 = (45, card.height) if detail else (card.width, 25)
        draw.rectangle((0, 0, x1, y1), fill="#194a69")
        draw.text((x1 // 2, y1 // 2), f"{i:02}", font=font, anchor="mm", fill="white")
        cards.append(card)
    width = max(1450 if detail else 2264, max(c.width for c in cards))
    x = y = bottom = 0
    positions = []
    for c in cards:
        if x + c.width > width:
            x, y = 0, bottom + 5
        positions.append((x, y))
        x += c.width + 4
        bottom = max(bottom, y + c.height)
    grid = Image.new("RGB", (width, bottom), "#8694a0")
    for c, xy in zip(cards, positions, strict=True):
        grid.paste(c, xy)
    return grid


def ask(images: list[Path], sizes: list[int], prompt: str, dest: Path, limit: ReviewLimit) -> list[list[str]]:
    """У независимого процесса нет инструментов, имён страниц и прошлых ответов."""

    def schema(fields: dict[str, Any]) -> dict[str, Any]:
        return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)

    spec = schema(
        {
            f"grid{n}": schema({f"{j:02}": {"type": "string"} for j in range(1, size + 1)})
            for n, size in enumerate(sizes, 1)
        }
    )
    token = sha256(prompt.encode() + b"".join(p.read_bytes() for p in images)).hexdigest()
    if dest.exists():
        record = load(dest)
        if record["hash"] != token:
            raise ValueError(f"Изменилась карточка {dest}")
        return record["answers"]
    left = quota(limit)
    program, env = codex_program()
    env.pop("OPENAI_API_KEY", None)
    with tempfile.TemporaryDirectory() as temp:
        fmt, reply = Path(temp) / "format.json", Path(temp) / "reply.json"
        save(fmt, spec)
        cmd = [
            program,
            "exec",
            "--ephemeral",
            "--skip-git-repo-check",
            "--ignore-user-config",
            "--ignore-rules",
            "--no-read-memories",
            "--no-subagents",
            "-s",
            "read-only",
            "-C",
            temp,
            "--web-search",
            "disabled",
            "--disable",
            "shell_tool",
            "--disable",
            "unified_exec",
            "--effort",
            "low",
        ]
        for image in images:
            cmd.extend(["-i", str(image.resolve())])
        cmd.extend(["--output-schema", str(fmt), "-o", str(reply), "--json", "--", prompt])
        t = time.monotonic()
        result = subprocess.run(
            cmd,
            cwd=temp,
            env=env,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=420,
        )
        if result.returncode or not reply.exists():
            raise RuntimeError([result.returncode, result.stderr[-450:], result.stdout[-350:]])
        data = load(reply)
        usage = [
            json.loads(line)["usage"]
            for line in result.stdout.splitlines()
            if line.startswith("{") and "usage" in json.loads(line)
        ]
    answers = [[data[f"grid{n}"][f"{j:02}"] for j in range(1, size + 1)] for n, size in enumerate(sizes, 1)]
    save(dest, dict(hash=token, answers=answers, seconds=round(time.monotonic() - t, 1), usage=usage, left=left))
    print(dest.parent.name, dest.name, round(time.monotonic() - t), left, flush=True)
    return answers


def batch(job: tuple[Path, Path, int, list[list[list[str]]], str, bool, ReviewLimit]) -> dict[str, str]:
    root, out, start, grids, prompt, detail, limit = job
    images = []
    for n, group in enumerate(grids):
        image = out / f"{start:04}_{n}.png"
        render(root, group, detail).save(image, compress_level=2)
        images.append(image)
    answers = ask(images, list(map(len, grids)), prompt, out / f"{start:04}.json", limit)
    results = {}
    for group, values in zip(grids, answers, strict=True):
        for identifiers, answer in zip(group, values, strict=True):
            if detail:
                results[identifiers[0]] = answer.strip()
                continue
            marks = [""] * len(identifiers)
            for item in answer.split():
                match = re.fullmatch(r"(\d+)([lmh?])", item)
                if not match or not 1 <= int(match[1]) <= len(marks):
                    # На неясной карточке направляем на повторный осмотр все слова.
                    marks = ["?"] * len(identifiers)
                    break
                marks[int(match[1]) - 1] = match[2]
            results.update(zip(identifiers, marks, strict=True))
    return results


def grade(v: str) -> str:
    try:
        return parse(v, True)
    except ValueError:
        return "?"


def run(root: Path, mode: str, workers: int, limit: ReviewLimit, selected: set[str] | None = None) -> dict[str, str]:
    rows = load(root / "rows.json")
    if load(root / "ready.json") != len(rows):
        raise ValueError("Подготовка вырезок ещё не закончена")
    if not re.fullmatch(r"[a-z0-9_]+", mode):
        raise ValueError(mode)
    out = safe_output(root / mode)
    detail = mode not in {"old", "new"}
    groups: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        k = key(r)
        if selected is None or k in selected:
            groups[k if detail else r["id"]].append(k)
    cards = list(groups.values())
    random.Random(SEED + (sum(map(ord, mode)) if detail else 0)).shuffle(cards)
    size = 6 if detail else 16
    grids = [cards[i : i + size] for i in range(0, len(cards), size)]
    save(out / "index.json", grids)
    name = "review" if mode == "old" else "check_strokes"
    prompt = Template((Path(__file__).parent / "prompts" / f"{name}.ru.md.j2").read_text()).render(detail=detail)
    count = 1 if mode.startswith("focus") else 4 if detail else 1
    jobs = [(root, out, i, grids[i : i + count], prompt, detail, limit) for i in range(0, len(grids), count)]
    results = {}
    print(mode, len(cards), len(jobs), flush=True)
    with ThreadPoolExecutor(workers) as pool:
        # Не запускать сотню новых проверок квоты после сигнала остановки.
        for start in range(0, len(jobs), workers):
            for response in pool.map(batch, jobs[start : start + workers]):
                results.update(response)
    save(out / "results.json", results)
    print(mode, Counter((grade(v) if detail else v) for v in results.values()), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("modes", nargs="+")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--week", required=True)
    args = parser.parse_args()
    for mode in args.modes:
        run(args.root, mode, args.workers, ReviewLimit(args.week))
