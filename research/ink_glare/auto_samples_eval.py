"""Воспроизведение исследования на сохранённых вырезках и контрольных оттисках."""

from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import sys

from chopped_glyphs.glyphs import page_words, split_word
import cv2
import numpy as np
from PIL import Image as Picture
from PIL import ImageDraw, ImageFont

from ink_glare.auto_samples import Sample, ink_chroma, propose
from ink_glare.letter_samples import Image, Mask, _parts

LEFT = {"0531", "0519", "0663", "0678"}


def build_bank(page: Image, offset: int, cache: Path, limit: int) -> list[Sample]:
    """Связные компоненты внутри уверенно прочитанных локальным OCR слов."""
    words = page_words(page, cache)
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)

    _, labels, stats, _ = cv2.connectedComponentsWithStats((gray < limit).astype(np.uint8))
    bank = []
    for word, conf, x, y, w, h in words:
        if conf < 80 or len(word) < 2:
            continue
        spots = []
        for i in np.unique(labels[y : y + h, x : x + w]):
            u, v, a, b, n = map(int, stats[i])
            if i and n >= 10 and x - 2 <= u + a / 2 < x + w + 2 and y - 2 <= v + b / 2 < y + h + 2:
                spots.append((u, v, u + a, v + b))
        frames = split_word(word, spots)
        if frames is None:
            continue
        for char, (u, v, right, bottom) in zip(word, frames, strict=True):
            crop = gray[v:bottom, u:right] < limit
            a, b = right - u, bottom - v
            if char.isalpha() and min(a, b) >= 7 and _parts(crop)[0] == 1:
                color = ink_chroma(page[v:bottom, u:right][crop])
                bank.append(Sample(char, word, (u + offset, v, a, b), crop, color))
    return bank


def read(old: Path, k: str) -> Image:
    """Ранее сохранённые результаты zones5."""
    path = old / (k + ".png")
    if k in ("0663", "0678"):
        path = old.parent / "restored/ЭКО_1971_06_обрывки/результат" / f"IMG_{k}.jpg"
    im = cv2.imread(str(path))
    if im is None:
        raise ValueError(f"Нет кадра {path}")
    return im


def bank_for(im: Image, k: str, folder: Path) -> list[Sample]:
    """С индексом, относящимся только к одной странице."""
    edge = im.shape[1] // 2
    return build_bank(
        im[:, :edge] if k in LEFT else im[:, edge:],
        0 if k in LEFT else edge,
        folder / (k + "_words.json"),
        189 if k == "0531" else 140,
    )


def headings(im: Image, k: str, words: list[list[str]], folder: Path) -> list[Sample]:
    """Дополнить OCR заголовков цельными оттисками в прочитанных агентом словах."""
    bank = []
    for line, x, y, w, h in json.loads((folder / "heading.json").read_text()):
        key, word, damaged, _ = words[line - 1]
        if k != key or not word.isalpha():
            continue
        gray = cv2.cvtColor(im[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
        _, labels, stats, _ = cv2.connectedComponentsWithStats((gray < 155).astype(np.uint8))
        # Почти равный шаг прописных в двух заголовках. Не распространять на основной текст.
        pitch = w / len(word)
        for i, (u, v, a, b, _) in enumerate(stats[1:].tolist(), 1):
            pos = int((u + a / 2) / pitch)
            if str(pos + 1) in damaged.split(",") or not (pitch * 0.55 < a < pitch * 1.1 and b > h * 0.55):
                continue
            if abs((u + a / 2) / pitch - pos - 0.5) > 0.27:
                continue
            mask = labels[v : v + b, u : u + a] == i
            color = ink_chroma(im[y + v : y + v + b, x + u : x + u + a][mask])
            bank.append(Sample(word[pos], word, (x + u, y + v, a, b), mask, color))
    return bank


def control(old: Path, folder: Path, k: str, bank: list[Sample]) -> list[dict[str, object]]:
    """Разрывы и маски точно как в letter_samples, оттиски без ручного выбора."""
    rows = []

    def near(mask: Mask) -> Mask:
        return cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0

    with (old / "control.csv").open() as stream:
        for record in csv.DictReader(stream):
            if record["mode"] != "vote" or record["key"] != k:
                continue
            tag = record["sample"]
            family, idx = tag.split(":")
            _, x, y, w, h, _ = json.loads((old / (family + ".json")).read_text())[int(idx)]
            with np.load(folder / (tag + ".npz")) as file:
                truth, lost = file["truth"], file["lost"]
            pigment = {"0531": [89, 89, 117], "1684": [31, 22, 47], "0660": [5, 5, 5]}[k]
            rgb = np.full((*truth.shape, 3), 245, np.uint8)
            rgb[truth] = pigment
            broken = rgb.copy()
            broken[lost] = 245
            clean = propose(rgb, (x, y, w, h), record["ch"], bank, thin=k == "0531")
            repair = propose(broken, (x, y, w, h), record["ch"], bank, thin=k == "0531")
            new = (repair.output.result[:, :, 1] < ((245 + pigment[1]) / 2)) & ~(truth & ~lost)
            rows.append(
                dict(
                    key=k,
                    tag=tag,
                    reason=repair.reason,
                    refs=[s.box for s in repair.samples],
                    ch=record["ch"],
                    lost=int(lost.sum()),
                    hit=int((lost & near(new)).sum()),
                    added=int(new.sum()),
                    correct=int((new & near(lost)).sum()),
                    exact=int((new & lost).sum()),
                    clean=int(clean.output.changed.any()),
                    restored=int(_parts((truth & ~lost) | new) == _parts(truth)),
                )
            )
    return rows


def tiles(text: str, original: Image, result: Image, refs: list[Sample]) -> Image:
    """Рамка до и после, добавка и все оттиски."""
    canvas = np.full((99, 509, 3), 250, np.uint8)
    picture = Picture.fromarray(canvas)
    ImageDraw.Draw(picture).text((8, 2), text, fill=(32, 32, 32), font=ImageFont.truetype("DejaVuSans.ttf", 15))
    canvas[:] = np.asarray(picture)
    overlay = original.copy()
    overlay[np.max(cv2.absdiff(result, original), axis=2) > 18] = (236, 128, 0)
    for i, img in enumerate(
        [
            original,
            result,
            overlay,
            *[cv2.cvtColor(255 - s.mask.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR) for s in refs],
        ]
    ):
        h, w = img.shape[:2]
        zoom = min(71 / h, 74 / w)
        big = cv2.resize(img, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
        h, w = big.shape[:2]
        x = 42 + i * 84 - w // 2
        y = 60 - h // 2
        canvas[y : y + h, x : x + w] = big
    return canvas


def experiment(old: Path, folder: Path, out: Path) -> None:
    """Сохранить отказы, источники, вырезки и контроль."""
    cv2.setNumThreads(1)
    out.mkdir(exist_ok=True, parents=True)
    words = list(csv.reader((folder / "blind.tsv").read_text().splitlines(), delimiter="\t"))
    frames = json.loads((folder / "frames.json").read_text())
    rows = []
    controls = []
    for k in ("0531", "0709", "1684", "0660", "0519", "0661", "0767", "0663", "0678"):
        im = read(old, k)
        bank = bank_for(im, k, folder) + headings(im, k, words, folder)
        controls.extend(control(old, folder, k, bank))
        images = []
        fixed = im.copy()
        for line, pos, x, y, w, h, truth, mode in frames:
            key, word, damaged, confidence = words[line - 1]
            if key != k:
                continue
            char = word[pos - 1].replace("Й", "И").replace("й", "и")
            detected = str(pos) in damaged.split(",")
            target = im[y : y + h, x : x + w]
            choice = propose(target, (x, y, w, h), char, bank, thin=k == "0531", confident=confidence == "1")
            result = choice.output.result
            if detected:
                fixed[y : y + h, x : x + w] = result
            n = len(rows) + 1
            label = f"{n}  {word}  {pos}  {char}    {choice.reason}" + ("" if detected else "  (тест вне отбора)")
            images.append(tiles(label, target, result, choice.samples))
            rows.append(
                dict(
                    n=n,
                    key=k,
                    mode=mode,
                    line=line,
                    word=word,
                    char=char,
                    pos=pos,
                    truth=truth,
                    box=[x, y, w, h],
                    reason=choice.reason,
                    detected=detected,
                    refs=[(s.word, s.box) for s in choice.samples],
                    coverage=choice.output.coverage,
                    black=int(((result.max(2) < 10) & (target.max(2) >= 10)).sum()),
                )
            )
        if len(images) % 2:
            images.append(np.full_like(images[0], 250))
        cv2.imwrite(
            str(out / (k + "_atlas.png")), np.vstack([np.hstack(images[j : j + 2]) for j in range(0, len(images), 2)])
        )
        x, y, u, v = json.loads((folder / "regions.json").read_text())[k]
        crop = im[y:v, x:u]
        after = fixed[y:v, x:u]
        diff = crop.copy()
        diff[np.max(cv2.absdiff(crop, after), axis=2) > 18] = (236, 128, 0)
        cv2.imwrite(str(out / (k + "_compare.png")), np.vstack([crop, after, diff]))
        print(k, len(bank), Counter((r["reason"], r["detected"]) for r in rows if r["key"] == k), flush=True)
    for name, data in [("real", rows), ("control", controls)]:
        (out / (name + ".json")).write_text(json.dumps(data, ensure_ascii=False, indent=1))
    print(
        {
            col: sum(r[col] for r in controls)
            for col in ("lost", "hit", "added", "correct", "exact", "clean", "restored")
        }
    )


if __name__ == "__main__":
    experiment(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
