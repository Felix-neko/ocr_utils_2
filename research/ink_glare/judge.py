"""Второй судья: вырезки для DeepSeek-OCR-2 и счёт её чтения.

python judge.py cut dev|holdout ПАПКА ВАРИАНТ...   — полоса страницы с самым сильным бликом во всех вариантах
python judge.py pages dev|holdout ПАПКА ВАРИАНТ... — то же, страницы целиком
python judge.py count ЧТЕНИЕ.json                  — слова чистой копии, найденные в чтении варианта
python judge.py compare ЧТЕНИЕ.json ЭТАЛОН.json    — сверка с чтением чистых копий другой моделью
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
import json
import multiprocessing as mp
from pathlib import Path
import re
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ink_glare.detect import TILE, glare_tiles, ink_depth, picture_mask, sheet_mask
from ink_glare.score import PAIRS, make, pair_keys
from ocr_utils_2._review import init_worker

BAND = 9  # высота полосы, плиток
SCHEME = PAIRS.parent / "src/ЭКО/1972/05/IMG_0554.jpg"
# Левый и правый столбцы схемы у сгиба, px кадра.
SCHEME_BOXES = {"L": (2370, 1270, 2740, 2020), "R": (3000, 1270, 3380, 2020)}
# Переписано с кадра глазами.
SCHEME_TEXT = {
    "L": "16 нормативы работ подразделений гто 005 633 030 42 соцобязательства нии 030",
    "R": "17 расчет штатного расписания гто 005 633 030 34 корректировка квартального плана гто 005 084 020",
}


def cut_pages(job: tuple[str, list[str], Path]) -> None:
    """Пишет страницу целиком: чистую, её же после пересжатия, с бликом и во всех вариантах."""
    key, variants, out = job
    glare, clean = (cv2.imread(str(PAIRS / f"{key}_{kind}.png")) for kind in ("glare", "clean"))
    pictures = {"clean": clean, "clean2": make(key, "noise", clean), "glare": glare}
    pictures |= {variant: make(key, variant, glare) for variant in variants}
    for name, picture in pictures.items():
        if not cv2.imwrite(str(out / f"{key}__{name}.png"), picture):
            raise OSError(f"не записалась страница {key} {name}")


def cut(job: tuple[str, list[str], Path]) -> None:
    """Пишет полосу страницы во всех вариантах и в чистом виде."""
    key, variants, out = job
    glare = cv2.imread(str(PAIRS / f"{key}_glare.png"))
    depth, paper = ink_depth(glare)
    pale = np.nan_to_num(glare_tiles(depth, sheet_mask(glare, paper) & ~picture_mask(glare, depth)).pale)
    rows = np.convolve(pale.sum(1), np.ones(BAND), "valid")
    top = int(rows.argmax()) * TILE
    band = np.s_[top : top + BAND * TILE]
    cv2.imwrite(str(out / f"{key}__clean.png"), cv2.imread(str(PAIRS / f"{key}_clean.png"))[band])
    cv2.imwrite(str(out / f"{key}__glare.png"), glare[band])
    for variant in variants:
        cv2.imwrite(str(out / f"{key}__{variant}.png"), make(key, variant, glare)[band])


def tokens(text: str) -> list[str]:
    """Слова без регистра, знаков, переносов и разметки markdown."""
    text = re.sub(r"<\|(ref|det)\|>.*?<\|/\1\|>|<[^<>]*>", " ", text, flags=re.DOTALL)
    joined = re.sub(r"-\s*\n\s*", "", text.lower().replace("ё", "е"))  # noqa: RUF001
    return re.findall(r"[а-яa-z0-9]+", joined)  # noqa: RUF001


def _found(truth: list[str], text: str) -> set[int]:
    """Номера слов эталона, найденных в чтении на своём месте."""
    blocks = SequenceMatcher(None, truth, tokens(text), autojunk=False).get_matching_blocks()
    return {b.a + k for b in blocks for k in range(b.size)}


def count(reading: Path) -> None:
    """Сводка: сколько слов эталона не нашлось и сколько прочитанных до правки испорчено.

    Слово идёт в счёт, если чистая копия и она же после пересжатия (``clean2``) прочитаны одинаково.
    """
    texts = json.loads(reading.read_text())
    keys = sorted({n.split("__")[0] for n in texts})
    variants = sorted({n.split("__")[1][:-4] for n in texts} - {"clean", "clean2"})
    for scheme in (False, True):
        for variant in variants:
            total = lost = broken = seen = 0
            for key in keys:
                if key.startswith("0554") != scheme or f"{key}__{variant}.png" not in texts:
                    continue
                truth = tokens(SCHEME_TEXT[key[-1]] if scheme else texts[f"{key}__clean.png"])
                stable = set(range(len(truth)))
                if f"{key}__clean2.png" in texts:
                    stable &= _found(truth, texts[f"{key}__clean2.png"])
                before = _found(truth, texts[f"{key}__glare.png"]) & stable
                after = _found(truth, texts[f"{key}__{variant}.png"]) & stable
                total, lost = total + len(stable), lost + len(stable - after)
                seen, broken = seen + len(before), broken + len(before - after)
            print(
                f"{'схема' if scheme else 'страницы':8} {variant:8} слов {total}, не прочитано {lost} "
                f"({lost / max(total, 1):.1%}), испорчено верных {broken} ({broken / max(seen, 1):.1%})"
            )


def compare(reading: Path, reference: Path) -> None:
    """Сверка с чтением чистых копий другой моделью: прочитано, выдумано, испорчено.

    В счёт идут слова, которые другая модель прочла одинаково на чистой копии и на ней же после пересжатия.
    """
    texts, sure = json.loads(reading.read_text()), json.loads(reference.read_text())
    keys = sorted({n.split("__")[0] for n in texts})
    for variant in sorted({n.split("__")[1][:-4] for n in texts}):
        total = got = extra = seen = broken = 0
        for key in keys:
            truth = tokens(sure[f"{key}__clean.png"])
            stable = _found(truth, sure[f"{key}__clean2.png"])
            found = _found(truth, texts[f"{key}__{variant}.png"])
            before = _found(truth, texts[f"{key}__glare.png"]) & stable
            total, got = total + len(stable), got + len(found & stable)
            extra += len(tokens(texts[f"{key}__{variant}.png"])) - len(found)
            seen, broken = seen + len(before), broken + len(before - found)
        print(
            f"{variant:8} страниц {len(keys)}, слов {total}, прочитано {got / total:.1%}, "
            f"лишних {extra / total:.1%}, испорчено верных {broken / max(seen, 1):.1%}"
        )


def main(args: list[str]) -> None:
    """Разбор командной строки."""
    if args[0] == "count":
        count(Path(args[1]))
        return
    if args[0] == "compare":
        compare(Path(args[1]), Path(args[2]))
        return
    out = Path(args[2])
    out.mkdir(parents=True, exist_ok=True)
    context = mp.get_context("forkserver")
    with ProcessPoolExecutor(6, mp_context=context, initializer=init_worker) as pool:
        list(pool.map(cut_pages if args[0] == "pages" else cut, [(k, args[3:], out) for k in pair_keys(args[1])]))


if __name__ == "__main__":
    main(sys.argv[1:])
