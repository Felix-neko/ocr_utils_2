"""Проверка двух фиксированных правил на новой выборке без обучения и подбора порогов."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import cv2
from research.pair_matching.llah.evaluate import (
    Pair,
    Row,
    _pairs,
    _points,
    _read,
    _write,
    baseline_score,
    load_inputs,
    supported_score,
)
from research.pair_matching.llah.matcher import Index, build_index


@dataclass(frozen=True)
class Result:
    """Решения для одной пары, включая случаи, когда оба метода промолчали."""

    issue: str
    key_a: str
    key_b: str
    actual: str
    covp: float
    cov: float
    supported: int
    akaze: bool

    @property
    def llah(self) -> bool:
        """Результат проверки количества подтверждённых соответствий."""
        return self.supported >= 8


def fixed_summary(rows: list[Result]) -> list[dict[str, object]]:
    """Разделить пропуски по типам эталонных пар и посчитать ложные срабатывания."""
    results = []
    for issue in ["all", *sorted({r.issue for r in rows})]:
        group = [r for r in rows if issue == "all" or r.issue == issue]
        for method in ("akaze", "llah"):
            record: dict[str, object] = {"issue": issue, "method": method, "pairs": len(group)}
            for label in ("lifted_page", "card", "other", "negative"):
                subset = [r for r in group if r.actual == label]
                found = sum(1 for r in subset if getattr(r, method))
                record[label] = len(subset)
                if label == "negative":
                    record["false_positives"] = found
                else:
                    record[f"missed_{label}"] = len(subset) - found
            results.append(record)
    return results


def _index(row: Row) -> tuple[int, Index]:
    points = _points(row)
    return len(points), build_index(points, 7)


def compare(run: Path, baseline: Path, out: Path, jobs: int) -> None:
    """Сравнить методы на всех парах within, учитывая дополнительные связи при тройной съёмке."""
    start = perf_counter()
    frames, reference, truth = load_inputs(run, baseline)
    # Таблица решений допускает одного партнёра на кадр. Остальные связи тройки заданы отдельно.
    other = run / "other.csv"
    if other.is_file():
        for pair in _pairs(_read(other)):
            if pair not in reference or pair in truth:
                raise ValueError(f"Недопустимая дополнительная пара {pair}")
            truth[pair] = "other"

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        indices = dict(zip(frames, pool.map(_index, frames.values()), strict=True))
        indexed = perf_counter()

        def score(pair: Pair) -> Result:
            a, b = pair
            covp, cov, akaze = baseline_score(reference[pair])
            _, matched = supported_score(indices[a][1], indices[b][1])
            return Result(frames[a]["issue"], a, b, truth.get(pair, "negative"), covp, cov, matched, akaze)

        rows = list(pool.map(score, reference))
    matched_at = perf_counter()
    summary = fixed_summary(rows)
    out.mkdir(parents=True, exist_ok=True)
    _write(
        out / "frames.csv",
        [
            {"key": key, "sha256": frames[key]["sha256"], "centers": n, "codes": len(index.codes)}
            for key, (n, index) in indices.items()
        ],
    )
    _write(out / "scores.csv", [dict(asdict(r), llah=r.llah) for r in rows])
    _write(out / "summary.csv", summary)
    _write(out / "timing.csv", [{"jobs": jobs, "index_s": indexed - start, "match_s": matched_at - indexed}])
    for result in summary[:2]:
        print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--jobs", default=10, type=int)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    compare(args.run, args.baseline, args.out, args.jobs)
