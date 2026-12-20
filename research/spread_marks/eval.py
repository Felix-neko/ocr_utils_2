"""Оценка отбора кандидатов spread_marks по эталону.

Эталон — CSV ``path,decision``: путь кадра относительно корня Я.Диска и решение (``remove/<reason>``,
``ignore-left|right/<reason>``, ``whole/<reason>``; пустое — кадр без решения, отрицательный пример).
Кадры эталона, которых нет ни в одном ``frames.csv``, в счёт не идут и перечисляются отдельно.

    uv run --extra research python research/spread_marks/eval.py --out <OUT> [--out <OUT2>] \\
        --reference research/spread_marks/reference.csv --reference research/spread_marks/examples.csv
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path

DISK_ROOT = Path("/mnt/dump3/yandex_disk_linux_baby_zergling")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def evaluate(outs: list[Path], references: list[Path], disk_root: Path) -> int:
    """Напечатать полноту по классам и объём отсмотра; вернуть код выхода (1 — есть пропуски)."""
    frames: dict[str, str] = {}
    candidate_kinds: dict[str, str] = {}
    for out in outs:
        run_frames = _read_csv(out / "frames.csv")
        run_candidates = _read_csv(out / "candidates.csv")
        frames.update({row["path"]: out.name for row in run_frames})
        candidate_kinds.update({row["path"]: row["kinds"] for row in run_candidates})
        no_split = sum("no_split" in row["kinds"] for row in run_candidates)
        share = len(run_candidates) / max(1, len(run_frames))
        print(
            f"{out.name}: кадров {len(run_frames)}, кандидатов {len(run_candidates)} ({share:.1%}), "
            f"no_split {no_split} ({no_split / max(1, len(run_frames)):.1%})"
        )
    totals: Counter[str] = Counter()
    found: Counter[str] = Counter()
    missed: list[str] = []
    outside: list[str] = []
    for ref in references:
        for row in _read_csv(ref):
            decision = row["decision"].strip()
            path = str(disk_root / row["path"])
            if path not in frames:
                outside.append(row["path"])
                continue
            if not decision:
                continue
            klass = decision.split("/", 1)[0].split("-", 1)[0]
            totals[klass] += 1
            kinds = candidate_kinds.get(path)
            if kinds is None:
                missed.append(f"{row['path']}  ожидалось {decision}")
                continue
            found[klass] += 1
            if klass == "whole" and "no_split" not in kinds:
                missed.append(f"{row['path']}  кандидат ({kinds}), но без no_split")
    for klass in sorted(totals):
        print(f"полнота {klass}: {found[klass]}/{totals[klass]}")
    for line in missed:
        print(f"ПРОПУСК {line}")
    if outside:
        print(f"вне прогонов: {len(outside)} кадров эталона")
    return 1 if missed else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, action="append", required=True, help="Каталог прогона detect.")
    parser.add_argument("--reference", type=Path, action="append", required=True, help="CSV эталона.")
    parser.add_argument("--disk-root", type=Path, default=DISK_ROOT, help="Корень, от которого пути эталона.")
    args = parser.parse_args()
    raise SystemExit(evaluate(args.out, args.reference, args.disk_root))


if __name__ == "__main__":
    main()
