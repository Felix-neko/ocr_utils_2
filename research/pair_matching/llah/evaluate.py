"""Сравнить LLAH с сохранёнными оценками AKAZE + MAGSAC++ на всех парах within."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from research.pair_matching.llah.matcher import Index, Points, build_index, quantile_bins, support, word_centers

Row = dict[str, str]
Pair = tuple[str, str]


@dataclass(frozen=True)
class Features:
    """Общие центры слов и варианты индекса кадра."""

    centers: int
    seven: Index
    eight: Index
    das7: Index
    das8: Index


@dataclass(frozen=True)
class Measure:
    """Оценки одной неупорядоченной пары двух кадров одного выпуска."""

    issue: str
    key_a: str
    key_b: str
    actual: str
    covp: float
    cov: float
    akaze: bool
    n7: int
    n8: int
    das7: int
    das8: int
    supported: int


def _read(path: Path) -> list[Row]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _key(a: str, b: str) -> Pair:
    return min(a, b), max(a, b)


def _pairs(rows: list[Row]) -> dict[Pair, Row]:
    result = {_key(row["key_a"], row["key_b"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Повтор пары кадров в таблице")
    return result


def load_truth(run: Path, frames: dict[str, Row]) -> dict[Pair, str]:
    """Проверить взаимные ссылки разметки и разделить карточки и поднятые страницы."""
    by_path = {row["path"]: key for key, row in frames.items()}
    sides: dict[Pair, dict[str, str]] = defaultdict(dict)
    for path in sorted((run / "parts").glob("*.decisions.csv")):
        for row in _read(path):
            if not row["pair"]:
                continue
            key = by_path[row["path"]]
            if frames[key]["sha256"] != row["sha256"]:
                raise ValueError(f"{key} в разметке и frames.csv имеет разные SHA-256")
            partner = str(Path(key).with_name(row["pair"]))
            sides[_key(key, partner)][key] = row["reason"]
    if not sides:
        raise ValueError("Нет эталонных пар")
    truth = {}
    for pair, reasons in sides.items():
        labels = sorted(reasons.values())
        if labels == ["lifted_page", "lifted_page"]:
            truth[pair] = "lifted_page"
        elif labels == ["binding_endpaper", "redundant_card_shot"]:
            truth[pair] = "card"
        else:
            raise ValueError(f"Несогласованная разметка {pair} — {reasons}")
    return truth


def _points(row: Row) -> Points:
    path = Path(row["path"])
    if not path.exists():
        path = path.parent / ".removed" / path.name
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"Изменён файл {path}")
    gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    if gray is None:
        raise ValueError(f"Ошибка декодирования {path}")
    return word_centers(np.asarray(gray, dtype=np.uint8))


def summarize(rows: list[Measure]) -> list[dict[str, object]]:
    """Подобрать общие для всех выпусков граничные пороги и посчитать ошибки в каждом выпуске."""
    rules = [("akaze", "v3", 1)]
    for name in ("n7", "n8", "das7", "das8", "supported"):
        lifted = [int(getattr(r, name)) for r in rows if r.actual == "lifted_page"]
        positive = [int(getattr(r, name)) for r in rows if r.actual != "negative"]
        negative = [int(getattr(r, name)) for r in rows if r.actual == "negative"]
        rules.extend(
            [
                (name, "fixed", 8),
                (name, "all_lifted", min(lifted)),
                (name, "all_pairs", min(positive)),
                (name, "zero_fp", max(negative) + 1),
            ]
        )
    results = []
    for issue in ["all", *sorted({r.issue for r in rows})]:
        group = [r for r in rows if issue == "all" or r.issue == issue]
        for name, mode, threshold in rules:
            misses = [r for r in group if getattr(r, name) < threshold]
            results.append(
                {
                    "issue": issue,
                    "method": name,
                    "mode": mode,
                    "threshold": threshold,
                    "pairs": len(group),
                    "lifted": sum(r.actual == "lifted_page" for r in group),
                    "missed_lifted": sum(r.actual == "lifted_page" for r in misses),
                    "cards": sum(r.actual == "card" for r in group),
                    "missed_cards": sum(r.actual == "card" for r in misses),
                    "negative": sum(r.actual == "negative" for r in group),
                    "false_positives": sum(r.actual == "negative" and getattr(r, name) >= threshold for r in group),
                }
            )
    return results


def load_inputs(run: Path, baseline: Path) -> tuple[dict[str, Row], dict[Pair, Row], dict[Pair, str]]:
    """Сверить состав выборки и вернуть кадры, базовые оценки в порядке пар и разметку."""
    frames = {row["key"]: row for row in _read(run / "frames.csv")}
    pairs = _pairs([r for r in _read(run / "pairs.csv") if r["kind"] == "within"])
    reference = _pairs(_read(baseline))
    truth = load_truth(run, frames)
    if pairs.keys() != reference.keys() or not truth.keys() <= pairs.keys():
        raise ValueError("Наборы пар в исходном прогоне, базе и эталоне не согласованы")
    if frames.keys() != {key for pair in pairs for key in pair}:
        raise ValueError("Списки кадров в frames.csv и pairs.csv различаются")
    return frames, {pair: reference[pair] for pair in pairs}, truth


def baseline_score(row: Row) -> tuple[float, float, bool]:
    """Применить правило AKAZE + MAGSAC++ v3 по лучшим покрытиям страниц."""
    covp = max(float(row["covp_l"]), float(row["covp_r"]))
    cov = max(float(row["cov_l"]), float(row["cov_r"]))
    return covp, cov, covp >= 0.2 or cov >= 0.5


def supported_score(left: Index, right: Index) -> tuple[int, int]:
    """Подсчитать все соответствия и те, у которых есть хотя бы семь общих ключей."""
    matches = support(left, right)
    return len(matches), int(np.count_nonzero(matches >= 7))


def evaluate(run: Path, baseline: Path, out: Path, jobs: int) -> None:
    """Построить индексы LLAH один раз на кадр и сохранить все оценки, включая нулевые."""
    start = perf_counter()
    frames, reference, truth = load_inputs(run, baseline)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        centers = list(pool.map(_points, frames.values()))
        sample = centers[::20]
        bins25 = quantile_bins(sample, 7, 6, 25)
        bins7 = quantile_bins(sample, 8, 7, 7)

        def index(points: Points) -> Features:
            return Features(
                len(points),
                build_index(points, 7),
                build_index(points, 8),
                build_index(points, 7, 6, bins25),
                build_index(points, 8, 7, bins7),
            )

        features = dict(zip(frames, pool.map(index, centers), strict=True))
        indexed = perf_counter()
        print(
            f"Проверены SHA-256 и построены индексы для {len(features)} кадров за {indexed - start:.2f} сек.",
            flush=True,
        )

        def measure(pair: Pair) -> Measure:
            a, b = pair
            left, right = features[a], features[b]
            covp, cov, akaze = baseline_score(reference[pair])
            matches, supported = supported_score(left.seven, right.seven)
            return Measure(
                frames[a]["issue"],
                a,
                b,
                truth.get(pair, "negative"),
                covp,
                cov,
                akaze,
                matches,
                len(support(left.eight, right.eight)),
                len(support(left.das7, right.das7)),
                len(support(left.das8, right.das8)),
                supported,
            )

        rows = list(pool.map(measure, reference))
    measured = perf_counter()
    results = summarize(rows)
    out.mkdir(parents=True, exist_ok=True)
    quantizers = {"das7": bins25.tolist(), "das8": bins7.tolist()}
    (out / "bins.json").write_text(json.dumps(quantizers, indent=2) + "\n", encoding="utf-8")
    _write(out / "scores.csv", [asdict(r) for r in rows])
    _write(
        out / "frames.csv",
        [
            {
                "key": key,
                "sha256": frames[key]["sha256"],
                "centers": f.centers,
                "codes7": len(f.seven.codes),
                "codes8": len(f.eight.codes),
                "codes_das7": len(f.das7.codes),
                "codes_das8": len(f.das8.codes),
            }
            for key, f in features.items()
        ],
    )
    _write(out / "summary.csv", results)
    _write(
        out / "timing.csv",
        [
            {
                "jobs": jobs,
                "index_s": indexed - start,
                "match_s": measured - indexed,
                "opencv": cv2.__version__,
                "numpy": np.__version__,
            }
        ],
    )
    print(f"Сопоставление {len(rows)} пар за {measured - indexed:.2f} сек.")
    for result in results:
        if result["issue"] == "all":
            print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--jobs", default=8, type=int)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    evaluate(args.run, args.baseline, args.out, args.jobs)
