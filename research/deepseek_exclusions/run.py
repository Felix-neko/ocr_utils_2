"""Прогон варианта на наборе кадров: ``python -m research.deepseek_exclusions.run --set tune --variant loop_low``."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Final

import click
from research.deepseek_exclusions.agent import Outcome, Variant, mark_frame
from research.deepseek_exclusions.messages import ActualBudget, Effort, MessagesClient
from research.deepseek_exclusions.refine import grow_region
from research.deepseek_exclusions.score import frame_name, score_frames
from research.deepseek_exclusions.staged import mark_staged
from research.deepseek_layout.client import load_api_key

from ocr_utils_2.baseline_exclusions.frames import display_size
from ocr_utils_2.baseline_exclusions.model import NONE_KIND, REGION_FIELDS, Region, format_points
from ocr_utils_2.baseline_exclusions.tables import FrameRegions, load_regions

ROOT: Final = Path("/mnt/hotstore/scan_processing/deepseek_exclusions")
MAX_USD: Final = 5.0
VARIANTS: Final = {
    v.name: v
    for v in (
        Variant("single", Effort.OFF, tools=False),
        Variant("loop_off", Effort.OFF),
        Variant("loop_low", Effort.LOW),
        Variant("loop_high", Effort.HIGH),
        Variant("quarters_off", Effort.OFF, quarters=True),
        Variant("quarters_low", Effort.LOW, quarters=True),
        Variant("quarters_high", Effort.HIGH, quarters=True),
    )
}

# Двухшаговые варианты: рассуждения при поиске объектов и при обводке каждого.
STAGED: Final = {
    "staged_off_off": (Effort.OFF, Effort.OFF),
    "staged_low_off": (Effort.LOW, Effort.OFF),
    "staged_low_low": (Effort.LOW, Effort.LOW),
    "staged_high_low": (Effort.HIGH, Effort.LOW),
}


def write_regions(path: Path, frames: dict[Path, FrameRegions], outcomes: dict[Path, Outcome]) -> None:
    """Пишет ``regions.csv`` того же вида, что у субагентов."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(REGION_FIELDS)
        for frame, outcome in outcomes.items():
            head = [frame, frames[frame].sha256]
            for region in outcome.regions:
                points = format_points(region.points, digits=3)
                writer.writerow([*head, region.kind.value, points, region.comment, "deepseek-flash-1214"])
            if not outcome.regions:
                writer.writerow([*head, NONE_KIND, "", f"зон нет ({outcome.stop})", "deepseek-flash-1214"])


@click.command()
@click.option("--set", "set_name", required=True, help="Имя набора: папка в ROOT/sets.")
@click.option("--variant", required=True, type=click.Choice(sorted([*VARIANTS, *STAGED])))
@click.option("--seed", default=0, show_default=True, help="Номер повтора.")
@click.option("--jobs", default=10, show_default=True)
def main(set_name: str, variant: str, seed: int, jobs: int) -> None:
    """Размечает набор, сличает с эталоном и пишет итог в ROOT/runs."""
    started = time.monotonic()
    frames = load_regions([ROOT / "sets" / set_name / "reference.csv"])
    out = ROOT / "runs" / f"{set_name}__{variant}__s{seed}"
    client = MessagesClient(load_api_key(), ActualBudget(ROOT / "spend.jsonl", MAX_USD), ROOT / "cache")
    rules = ROOT / "sets" / set_name / "rules.md"

    def one(frame: Path) -> Outcome:
        work = out / "work" / frame_name(frame)
        if variant in STAGED:
            find_effort, outline_effort = STAGED[variant]
            return mark_staged(client, frame, work, find_effort, outline_effort, seed, rules)
        return mark_frame(client, frame, work, VARIANTS[variant], seed, rules)

    with ThreadPoolExecutor(jobs) as pool:
        outcomes = dict(zip(frames, pool.map(one, frames), strict=True))
    client.close()
    for frame, outcome in outcomes.items():
        size = display_size(frame)
        outcome.regions = [grow_region(region, size) for region in outcome.regions]
    write_regions(out / "regions.csv", frames, outcomes)
    reference: dict[Path, list[Region]] = {p: f.regions for p, f in frames.items()}
    score, by_frame = score_frames(
        reference, {p: o.regions for p, o in outcomes.items()}, ("эталон", variant), out / "compare"
    )
    report = {
        "set": set_name,
        "variant": variant,
        "seed": seed,
        **asdict(score),
        "valid": sum(o.valid for o in outcomes.values()) / len(outcomes),
        "usd_peak_per_frame": sum(o.usd_peak for o in outcomes.values()) / len(outcomes),
        "seconds": round(time.monotonic() - started, 1),
        "by_frame": {
            frame_name(p): {
                **by_frame[frame_name(p)],
                "steps": o.steps,
                "images": o.images,
                "stop": o.stop,
                "usd_peak": round(o.usd_peak, 5),
                "log": o.log,
            }
            for p, o in outcomes.items()
        },
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    click.echo(
        f"{set_name} {variant} s{seed}: полнота {score.recall:.3f} ({score.zones} зон), лишних {score.extra:.3f}, "
        f"IoU {score.iou:.2f}, валидных {report['valid']:.2f}, ${report['usd_peak_per_frame']:.4f}/кадр, "
        f"{report['seconds']} сек"
    )


if __name__ == "__main__":
    main()
