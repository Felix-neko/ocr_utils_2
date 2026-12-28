"""Новая версия выдачи для проверенных high. Первичные листы и симлинки остаются на месте."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from html import escape
import json
from pathlib import Path
from typing import Any

from chopped_glyphs.common import safe_output
from PIL import Image, ImageDraw, ImageFont

from ink_glare.review_compare import page_level
from ink_glare.review_data import Row, key, load, read_csv, save
from ink_glare.review_guard import GUARD_VERSION

LEVELS = ("clean", "uncertain", "low", "medium", "high")
CONFIRMED = "только_подтверждённые"
NOTES = {
    "unchanged": "без отметки",
    "retained": "оставлено для проверки",
    "verified": "подтверждено",
    "extra": "дополнительная проверка",
    "cleared": "снято",
}


def table(path: Path, rows: list[Row]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def board(path: Path, raw: Path, level: str, items: list[Row], *, verified_only: bool = False) -> None:
    """Сохранить увеличенные примеры и отличить прежний сигнал от подтверждения."""
    face = "/usr/share/fonts/truetype/dejavu/DejaVuSans"
    small = ImageFont.truetype(face + ".ttf", 17)
    large = ImageFont.truetype(face + "-Bold.ttf", 22)
    image = Image.new("RGB", (1620, 96 + 140 * len(items)), "#f2f5f7")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 51), fill="#173c53")
    title = f"по подтверждённым разрывам · {level}" if verified_only else f"high → {level}"
    draw.text((20, 11), f"{items[0]['id']}     {title}", font=large, fill="white")
    for x, label in [(24, "№"), (135, "Исходник"), (660, "После zones5"), (1300, "Повторная проверка")]:
        draw.text((x, 59), label, font=large, fill="#21394b")
    for index, item in enumerate(items):
        top = 96 + 140 * index
        draw.rectangle((0, top, image.width, top + 134), fill="white")
        draw.text((14, top + 48), str(item["rank"]), font=large, fill="#21394b")
        with Image.open(raw / (key(item) + ".png")) as img:
            width, height = img.width, img.height // 2
            for j, (x, space) in enumerate([(62, 455), (535, 720)]):
                patch = img.crop((0, j * height, width, (j + 1) * height))
                if height > width * 2:
                    patch = patch.transpose(Image.Transpose.ROTATE_270)
                scale = min(space / patch.width, 128 / patch.height, 3 if j else 1.6)
                enlarged = patch.resize(
                    (max(1, int(scale * patch.width)), max(1, int(scale * patch.height))),
                    Image.Resampling.NEAREST if j else Image.Resampling.BICUBIC,
                )
                image.paste(enlarged, (x + (space - enlarged.width) // 2, top + (134 - enlarged.height) // 2))
        note = NOTES[item["action"]]
        if item["action"] == "unchanged" and item["label"] == "?":
            note = "сомнение"
        draw.text(
            (1270, top + 14), f"{item['old'] or '—'} → {item['label'] or '—'}   {note}", font=small, fill="#184b57"
        )
        evidence = item["reason"] or item["evidence"] or item["components"]
        if item["action"] == "extra":
            evidence = item["suggestion"]
        for n in range(3):
            draw.text((1270, top + 41 + n * 24), evidence[n * 29 : n * 29 + 29], font=small, fill="#37414e")
    draft = path.with_suffix(".part")
    image.save(draft, format="PNG", compress_level=2)
    draft.replace(path)


def link_frames(dest: Path, rows: list[Row], field: str) -> Counter[str]:
    """Выбрать худшую из сторон кадра в конкретной выдаче."""
    by_src: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        if row[field] != "none":
            by_src[row["src"]].append(row)
    frames: Counter[str] = Counter()
    for src, sides in by_src.items():
        level = max((side[field] for side in sides), key=LEVELS.index)
        link = dest / level / "симлинки" / (sides[0]["id"].split("__")[0] + "__" + Path(src).name)
        link.symlink_to(Path(src).resolve(strict=True))
        frames[level] += 1
    return frames


def reserve_context(path: Path, pages: dict[str, list[Row]], marks: dict[str, Row]) -> None:
    """По результатам просмотра контекста убрать спорные подтверждения только из чистовой подборки."""
    boxes = {key(item): item["box"] for items in pages.values() for item in items}
    for row in read_csv(path):
        ident = row["key"]
        reason = row["reason"].strip()
        if ident not in marks or marks[ident]["action"] != "verified":
            raise ValueError(f"Нет подтверждения или повтор в резерве {ident}")
        if not reason or json.loads(row["box"]) != boxes[ident]:
            raise ValueError(f"Нет причины или изменилась рамка {ident}")
        # Консервативный уровень хранит прежний сигнал. Сырые ответы остаются в evidence.
        marks[ident] = {**marks[ident], "action": "retained", "reason": reason}


def export(high: Path, dest: Path, *, confirmed: bool = False, context_reserve: Path | None = None) -> dict[str, Any]:
    """По одному симлинку на кадр и листу на сторону. Непроверенные стороны идут отдельной таблицей."""
    safe_output(dest)
    pages: dict[str, list[Row]] = defaultdict(list)
    for row in load(high / "rows.json"):
        pages[row["id"]].append(row)
    marks = {}
    levels = {}
    for path in sorted(high.glob("batch*/guard.json")):
        folder = path.parent
        if load(path).get("version") != GUARD_VERSION:
            raise ValueError(f"Пересчитайте review_guard для {folder}")
        suggested = {row["key"]: row["evidence"] for row in read_csv(folder / "words.csv")}
        for line in read_csv(folder / "protected.csv"):
            if line["key"] in marks:
                raise ValueError(f"Дублированная вырезка {line['key']}")
            marks[line["key"]] = {**line, "suggestion": suggested[line["key"]]}
        levels.update(load(folder / "protected_levels.json"))
    if not levels or not levels.keys() <= pages.keys():
        raise ValueError("Нет готовых пакетов или неизвестная сторона")
    if context_reserve is not None:
        reserve_context(context_reserve, pages, marks)
    if any(dest.iterdir()):
        raise ValueError("Папка выдачи должна быть пустой")
    for level in LEVELS:
        for name in ("симлинки", "вырезки"):
            (dest / level / name).mkdir(parents=True)
    if confirmed:
        for level in ("low", "medium", "high"):
            for name in ("симлинки", "вырезки"):
                (dest / CONFIRMED / level / name).mkdir(parents=True)
    rows = []
    words = []
    pending = []
    for ident, entries in sorted(pages.items()):
        src = entries[0]["src"]
        if ident not in levels:
            pending.append(dict(id=ident, src=src))
            continue
        level = levels[ident]
        rel = Path(level) / "вырезки" / (ident + ".png")
        items = [{**entry, **marks[key(entry)]} for entry in entries]
        board(dest / rel, high / "raw", level, items)
        for word in items:
            words.append({**word, "crop": str(rel)})
        counts = Counter(item["action"] for item in items)
        verified = [item for item in items if item["action"] == "verified"]
        verified_level = page_level([(item, item["label"], item["evidence"]) for item in verified])
        confirmed_crop = ""
        if confirmed and verified:
            relative = Path(CONFIRMED) / verified_level / "вырезки" / (ident + ".png")
            board(dest / relative, high / "raw", verified_level, verified, verified_only=True)
            confirmed_crop = str(relative)
        rows.append(
            dict(
                id=ident,
                src=src,
                previous="high",
                level=level,
                verified_only=verified_level if counts["verified"] else "none",
                verified=counts["verified"],
                retained=counts["retained"],
                cleared=counts["cleared"],
                extra=counts["extra"],
                crop=str(rel),
            )
        )
        if confirmed:
            rows[-1]["confirmed_crop"] = confirmed_crop
    frames = link_frames(dest, rows, "level")
    table(dest / "стороны.csv", rows)
    table(dest / "слова.csv", words)
    if pending:
        table(dest / "осталось.csv", pending)
    summary = dict(
        sides=Counter(levels.values()),
        frames=frames,
        words=Counter(row["action"] for row in words),
        verified_only=Counter(row["verified_only"] for row in rows),
        reviewed=len(levels),
        pending=len(pending),
        total=len(pages),
    )
    if confirmed:
        summary["verified_frames"] = link_frames(dest / CONFIRMED, rows, "verified_only")
    if context_reserve is not None:
        context = read_csv(context_reserve)
        if context:
            table(dest / "контекст.csv", context)
            summary["context_reserve"] = len(context)
    save(dest / "сводка.json", summary)
    page = [
        '<!doctype html><html lang="ru"><meta charset="utf-8"><title>ЭКО · повторный отсмотр</title>',
        "<style>body{font:18px system-ui;max-width:1550px;margin:2em auto;padding:0 2em;color:#173c53}"
        "img{max-width:100%}summary{cursor:pointer;padding:9px}a{color:#085978}</style>",
        "<h1>ЭКО · повторная проверка прежних high</h1>",
        f"<p>Проверено {len(levels)} из {len(pages)} сторон. Для кадра взят худший класс среди проверенных сторон.</p>",
        "<p>«Оставлено для проверки» означает, что прежнюю отметку снять небезопасно. Дополнительные находки "
        'показаны отдельно и не меняют класс. <a href="слова.csv">Решения по словам</a> · '
        '<a href="стороны.csv">Сводка по сторонам</a></p>',
        "<p>Класс включает старые отметки, сохранённые для проверки. Графа verified_only учитывает только "
        "подтверждённые разрывы. Значение none означает отсутствие таких подтверждений.</p>",
    ]
    if pending:
        page.append(f'<p>Ещё в очереди · <a href="осталось.csv">{len(pending)} сторон</a></p>')
    if summary.get("context_reserve"):
        page.append(f'<p>Резерв после <a href="контекст.csv">проверки контекста</a> · {summary["context_reserve"]}</p>')
    if confirmed:
        page.append("<h2>Только подтверждённые разрывы</h2>")
        for level in ("high", "medium", "low"):
            page.append(
                f'<p><a href="{CONFIRMED}/{level}/вырезки/">{level} · {summary["verified_only"][level]} сторон</a> · '
                f'<a href="{CONFIRMED}/{level}/симлинки/">снимков {summary["verified_frames"][level]}</a></p>'
            )
        page.append("<h2>Полные листы, включая сохранённые отметки</h2>")
    for level in reversed(LEVELS):
        page.append(f'<h2>{level} · {summary["sides"][level]} сторон · <a href="{level}/симлинки/">снимки</a></h2>')
        for row in rows:
            if row["level"] == level:
                crop = row.get("confirmed_crop")
                verified_link = f'<p><a href="{escape(crop)}">Только подтверждённые разрывы</a></p>' if crop else ""
                page.append(
                    f"<details><summary>{escape(row['id'])} · по подтверждённым {row['verified_only']} · "
                    f"подтверждено {row['verified']}, "
                    f"оставлено {row['retained']}, снято {row['cleared']}, дополнительно {row['extra']}</summary>"
                    f"{verified_link}"
                    f'<img alt="Вырезки" loading="lazy" src="{escape(row["crop"])}"></details>'
                )
    (dest / "просмотр.html").write_text("\n".join(page) + "</html>")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("high", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--confirmed", action="store_true", help="Отдельные листы и ссылки только по подтверждениям")
    parser.add_argument("--context-reserve", type=Path, help="Снятые по контексту подтверждения, CSV key,box,reason")
    args = parser.parse_args()
    print(export(args.high, args.dest, confirmed=args.confirmed, context_reserve=args.context_reserve))
