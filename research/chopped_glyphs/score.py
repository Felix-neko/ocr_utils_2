"""Счёт этапов по истине: python research/chopped_glyphs/score.py ЧАСТЬ detect|read ОТВЕТЫ..."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chopped_glyphs.study import LOST, agreed, answers_of, judge, load, plain
from chopped_glyphs.truth import GAP, Case
from ocr_utils_2._review import init_worker


def positions(text: str, truth: str) -> dict[int, int]:
    """Номер буквы прочитанного слова → номер в истинном: по совпадению букв, при подмене — по месту."""
    import difflib

    out = {}
    for tag, a0, a1, b0, b1 in difflib.SequenceMatcher(None, text, truth, autojunk=False).get_opcodes():
        if tag == "equal" or (tag == "replace" and a1 - a0 == b1 - b0):
            out |= dict(zip(range(a0, a1), range(b0, b1), strict=True))
    return out


def detect_score(part: str, name: str, keys: set[int] | None = None) -> dict[str, float]:
    """Полнота и доля ложных по буквам и по словам; ``near`` — ложные, где разрыв всё же есть, но короче порога."""
    answers = answers_of(part, name)
    hit = named = near = total = words = words_hit = words_named = words_false = 0
    for item in load(part):
        if keys is not None and item.key not in keys:
            continue
        row = answers.get(item.key, {})
        case = item.case
        place = positions(str(row.get("text", "")).replace(" ", ""), case.text)
        said = {place[k - 1] for k in row.get("damaged", []) if isinstance(k, int) and k - 1 in place}
        real = set(case.chopped)
        hit += len(said & real)
        named += len(said)
        near += sum(0 < case.gaps[k] < GAP for k in said - real)
        total += len(real)
        words += bool(real)
        words_hit += bool(real) and bool(said)
        words_named += bool(said)
        words_false += bool(said) and not real
    return {
        "букв": total,
        "найдено": hit / max(total, 1),
        "ложных": 1 - hit / max(named, 1),
        "ложных_без_разрыва": (named - hit - near) / max(named, 1),
        "слов_найдено": words_hit / max(words, 1),
        "слов_ложных": words_false / max(words_named, 1),
    }


def accepted_word(row: dict[str, Any]) -> tuple[str, set[int]] | None:
    """Чтение, на котором сошлись два прохода, и номера спорных букв."""
    first, second = row.get("read_line", {}), row.get("read_letters", {})
    if not first or not second:
        return None
    letters = [str(c) for c in second.get("letters", [])]
    return agreed(str(first.get("text", "")), letters)


def wrong(text: str, case: Case, index: int) -> bool:
    """Подменена ли буква ``index`` прочитанного слова."""
    place = positions(text, case.text)
    return index not in place or case.text[place[index]] != text[index]


def read_score(part: str, name: str, keys: set[int] | None = None, show: bool = False) -> dict[str, float]:
    """Чтение по изрубленным буквам: ошибки проходов, согласие, проверка краской."""
    answers = answers_of(part, name)
    total = line_bad = letters_bad = both = both_bad = taken = taken_bad = drawn = drawn_bad = 0
    marked = marked_hit = marked_near = marked_taken = 0
    for item in load(part):
        if keys is not None and item.key not in keys:
            continue
        case, row = item.case, answers.get(item.key, {})
        first = str(row.get("read_line", {}).get("text", "")).replace(" ", "")
        second = "".join(str(c) for c in row.get("read_letters", {}).get("letters", []))
        real = case.chopped
        total += len(real)
        for text, kind in ((first, 0), (second, 1)):
            good = {t for r, t in positions(text, case.text).items() if text[r] == case.text[t]}
            bad = sum(k not in good for k in real)
            line_bad += bad * (kind == 0)
            letters_bad += bad * (kind == 1)
        common = accepted_word(row)
        if common is None and show and real:
            print("нет согласия:", case.text, "|", first, "|", second, row.get("read_line", {}).get("sure"))
        # Без согласия двух чтений слово не дорисовывается, но искать в нём изрубленное можно и по одному.
        text, disputed = common or (plain(first), set())
        place = positions(text, case.text)
        inside = [k for k, t in place.items() if common and t in real and k not in disputed]
        both += len(inside)
        both_bad += sum(wrong(text, case, k) for k in inside)
        judged = judge(item, text, disputed)
        if judged is None:
            if show:
                print("нет образца:", case.text)
            continue
        for letter in judged[1]:
            bad = wrong(text, case, letter.index)
            if letter.gap >= LOST:
                spot = place.get(letter.index)
                marked += 1
                marked_hit += spot in real
                marked_taken += spot in real and letter.accepted and common is not None
                marked_near += spot is not None and 0 < case.gaps[spot] < GAP
            if common is None:
                continue
            if letter.accepted and place.get(letter.index) in real:
                taken += 1
                taken_bad += bad
            if letter.accepted and letter.gap >= LOST:
                drawn += 1
                drawn_bad += bad
                if bad and show:
                    print("ПОДМЕНА:", case.text, "→", text, letter)
            if not letter.accepted and show and place.get(letter.index) in real:
                print("краска против:", case.text, letter)
    return {
        "букв": total,
        "ошибок_строка": line_bad / max(total, 1),
        "ошибок_по_буквам": letters_bad / max(total, 1),
        "согласие": both / max(total, 1),
        "ошибок_согласия": both_bad / max(both, 1),
        "принято": taken / max(total, 1),
        "принято_от_найденных": marked_taken / max(marked_hit, 1),
        "неверных_среди_принятых": taken_bad / max(taken, 1),
        "изрублено_найдено": marked_hit / max(total, 1),
        "изрублено_ложных": 1 - marked_hit / max(marked, 1),
        "ложных_без_разрыва": (marked - marked_hit - marked_near) / max(marked, 1),
        "дорисовать": drawn,
        "из_них_неверных": drawn_bad,
    }


def main(part: str, stage: str, *names: str) -> None:
    """Печатает счёт."""
    for name in names:
        result = detect_score(part, name) if stage == "detect" else read_score(part, name, show=len(names) == 1)
        print(name, " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in result.items()))


if __name__ == "__main__":
    init_worker()
    main(*sys.argv[1:])
