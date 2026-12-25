"""Опыт с проверкой: разметка с нарочно внесёнными ошибками, сколько из них найдёт модель и сколько ложных тревог."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from typing import Final

import click
from research.deepseek_exclusions.messages import ActualBudget, Effort, MessagesClient
from research.deepseek_exclusions.run import MAX_USD, ROOT
from research.deepseek_exclusions.score import frame_name
from research.deepseek_exclusions.verify import Case, Problem, Verdict, is_caught, make_cases, verify_case
from research.deepseek_layout.client import load_api_key

from ocr_utils_2.baseline_exclusions.tables import load_regions

_EFFORTS: Final = [e.value for e in Effort]


@click.command()
@click.option("--set", "set_name", required=True, help="Имя набора: папка в ROOT/sets.")
@click.option("--effort", type=click.Choice(_EFFORTS), default="low", show_default=True)
@click.option("--per-problem", default=10, show_default=True, help="Случаев на каждый вид ошибки.")
@click.option("--clean", default=15, show_default=True, help="Случаев без ошибок.")
@click.option("--seed", default=0, show_default=True)
@click.option("--jobs", default=10, show_default=True)
def main(set_name: str, effort: str, per_problem: int, clean: int, seed: int, jobs: int) -> None:
    """Готовит случаи из эталона набора, спрашивает модель и пишет итог в ROOT/verify."""
    folder = ROOT / "sets" / set_name
    reference = {p: f.regions for p, f in load_regions([folder / "reference.csv"]).items()}
    cases = make_cases(reference, per_problem, clean, seed)
    out = ROOT / "verify" / f"{set_name}__{effort}__s{seed}"
    client = MessagesClient(load_api_key(), ActualBudget(ROOT / "spend.jsonl", MAX_USD), ROOT / "cache")

    def one(case: Case) -> Verdict:
        return verify_case(client, case, out / case.name, Effort(effort), folder / "rules.md", seed)

    with ThreadPoolExecutor(jobs) as pool:
        verdicts = list(pool.map(one, cases))
    client.close()
    total, caught = Counter[str](), Counter[str]()
    rows = []
    for case, verdict in zip(cases, verdicts, strict=True):
        found = bool(verdict.findings) if case.problem is Problem.NONE else is_caught(case, verdict.findings)
        total[case.problem] += 1
        caught[case.problem] += found
        rows.append(
            {
                "case": case.name,
                "frame": frame_name(case.frame),
                "box": case.box,
                "caught": found,
                "valid": verdict.valid,
                "usd_peak": verdict.usd_peak,
                "findings": [asdict(f) for f in verdict.findings],
            }
        )
    usd = sum(v.usd_peak for v in verdicts) / len(verdicts)
    (out / "report.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    parts = [f"{p.value} {caught[p]}/{total[p]}" for p in (Problem.MISSED, Problem.SHIFTED, Problem.EXTRA)]
    valid = sum(v.valid for v in verdicts)
    click.echo(
        f"{set_name} {effort}: найдено {', '.join(parts)}; ложных тревог {caught[Problem.NONE]}/{total[Problem.NONE]}; "
        f"валидных {valid}/{len(verdicts)}; ${usd:.4f}/кадр"
    )


if __name__ == "__main__":
    main()
