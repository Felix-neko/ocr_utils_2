"""Команды стенда брака разворотов: ``features`` — общий проход по паку (смаз и корешок), ранги, листы для отсмотра."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import shutil
import time
from typing import Any, NamedTuple, cast

import click
import cv2
import numpy as np
import pandas as pd

from ocr_utils_2._review import Array, output_path
from ocr_utils_2._review import init_worker as _init_worker
from ocr_utils_2.spread_defects.frames import Frame, iter_pack, read_rgb
from ocr_utils_2.spread_defects.motion import MidtoneTiles, MotionTiles, motion_tiles


class _GlyphFrame(NamedTuple):
    """Поля кадра, используемые при построении карт."""

    key: str
    issue: str
    path: str
    fold_x: float


def _glyph_frames(data: pd.DataFrame) -> list[_GlyphFrame]:
    columns = ["key", "issue", "path", "fold_x"]
    return [_GlyphFrame(*row) for row in data[columns].itertuples(index=False, name=None)]


def _records(data: pd.DataFrame) -> list[dict[str, Any]]:
    # В CSV детекторов заголовки строковые, а сами значения могут быть разного типа.
    return cast(list[dict[str, Any]], data.to_dict("records"))


def tiles_path(out_dir: Path, frame: Frame) -> Path:
    """Путь npz с плиточной сеткой кадра: ``<out>/tiles/<выпуск>/<имя>.npz``.

    Args:
        out_dir: Папка прогона ``motion``.
        frame: Кадр.

    Returns:
        Путь файла (папка не создаётся).
    """
    return out_dir / "tiles" / frame.issue / (frame.path.stem + ".npz")


def _motion_one(frame: Frame, out_dir: Path, rgb: Array | None = None) -> dict[str, Any]:
    """Считает плиточные признаки смаза одного кадра и пишет их в npz (воркер пула).

    Args:
        frame: Кадр.
        out_dir: Папка прогона.
        rgb: Уже прочитанный кадр (общий проход ``features``); None — прочитать здесь.

    Returns:
        Строка сводки: ключ, выпуск, номер, размер кадра, число текстовых плиток, время; ``error`` при сбое.
    """
    started = time.time()
    row = {"key": frame.key, "issue": frame.issue, "index": frame.index, "path": str(frame.path)}
    try:
        rgb = read_rgb(frame.path) if rgb is None else rgb
        tiles = motion_tiles(rgb)
    except Exception as error:  # битый файл не должен ронять прогон по паку
        return {**row, "error": repr(error)}
    target = tiles_path(out_dir, frame)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **{name: getattr(tiles, name) for name in MotionTiles.__dataclass_fields__})
    return {
        **row,
        "height": rgb.shape[0],
        "width": rgb.shape[1],
        "text_tiles": int(tiles.text.sum()),
        "seconds": round(time.time() - started, 2),
        "error": "",
    }


@click.group()
def main() -> None:
    """Стенд брака разворотов фото-скана (смаз, корешок, пропуски и дубли)."""


def load_tiles(path: Path) -> MotionTiles:
    """Читает плиточную сетку кадра из npz.

    Args:
        path: Файл, записанный командой ``motion``.

    Returns:
        ``MotionTiles``.
    """
    with np.load(path) as data:
        return MotionTiles(**{name: data[name] for name in MotionTiles.__dataclass_fields__})


def gutter_path(out_dir: Path, frame: Frame) -> Path:
    """Путь npz с профилями шага штрихов кадра: ``<out>/profiles/<выпуск>/<имя>.npz``.

    Args:
        out_dir: Папка прогона ``gutter``.
        frame: Кадр.

    Returns:
        Путь файла (папка не создаётся).
    """
    return out_dir / "profiles" / frame.issue / (frame.path.stem + ".npz")


def _gutter_one(frame: Frame, out_dir: Path, rgb: Array | None = None) -> dict[str, Any]:
    """Профили шага штрихов обеих полос кадра у сгиба (воркер пула): npz и строка сводки.

    Args:
        frame: Кадр.
        out_dir: Папка прогона.
        rgb: Уже прочитанный кадр (общий проход ``features``); None — прочитать здесь.

    Returns:
        Строка сводки: ключ, выпуск, номер, x сгиба посередине высоты, по сторонам ``L``/``R`` —
        медиана и минимум по зонам сжатия у края текста и медианный отступ текста от сгиба; ``error`` при сбое.
    """
    from ocr_utils_2.spread_defects.gutter import LEFT, RIGHT, edge_compression, find_fold, side_profile

    started = time.time()
    row = {"key": frame.key, "issue": frame.issue, "index": frame.index, "path": str(frame.path)}
    try:
        rgb = read_rgb(frame.path) if rgb is None else rgb
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        fold, fold_ink = find_fold(gray)
        profiles = {side: side_profile(gray, fold, side) for side in (LEFT, RIGHT)}
    except Exception as error:  # битый файл не должен ронять прогон по паку
        return {**row, "error": repr(error)}
    arrays = {"fold": fold, "height": gray.shape[0], "width": gray.shape[1]}
    for side, profile in profiles.items():
        arrays.update({f"{side}_offsets": profile.offsets, f"{side}_pitch": profile.pitch})
        arrays.update({f"{side}_rows": profile.rows, f"{side}_base": profile.base})
        edge = edge_compression(profile)
        with np.errstate(all="ignore"):
            row[f"{side}_ratio_med"] = float(np.nanmedian(edge.edge_ratio))
            row[f"{side}_ratio_min"] = (
                float(np.nanmin(edge.edge_ratio)) if np.isfinite(edge.edge_ratio).any() else np.nan
            )
            row[f"{side}_margin"] = float(np.nanmedian(edge.margin))
            row[f"{side}_base"] = float(np.nanmedian(profile.base))
    target = gutter_path(out_dir, frame)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **arrays)
    row["fold_x"] = float(np.polyval(fold, gray.shape[0] / 2))
    row["fold_ink"] = round(fold_ink, 3)
    row["width"] = gray.shape[1]
    row["seconds"] = round(time.time() - started, 2)
    row["error"] = ""
    return row


def run_pool(
    frames: list[Frame],
    worker: Callable[[Frame, Path], dict[str, Any]],
    out_dir: Path,
    summary_csv: Path,
    jobs: int,
    force: bool,
    done: Callable[[Path, Frame], Path],
) -> None:
    """Обрабатывает кадры параллельно. Для возобновления нужны и строка сводки, и файл результата."""
    if not frames:
        raise click.ClickException(f"Нет подходящих фотографий для {summary_csv.name}")
    if len({(f.issue, f.path.stem) for f in frames}) != len(frames):
        raise click.ClickException("Совпадают имена без расширения. Присвойте уникальные имена рабочим ссылкам.")
    out_dir.mkdir(parents=True, exist_ok=True)
    records = _records(pd.read_csv(summary_csv, dtype={"issue": str})) if summary_csv.exists() and not force else []
    cached = {r["key"]: r for r in records if pd.isna(r.get("error")) and pd.isna(r.get("g_error"))}
    rows = {
        f.key: cached[f.key]
        for f in frames
        if f.key in cached and cached[f.key]["path"] == str(f.path) and done(out_dir, f).exists()
    }
    todo = [f for f in frames if f.key not in rows]
    click.echo(f"кадров {len(frames)}, считать {len(todo)}, воркеров {jobs}")

    def save() -> None:
        pd.DataFrame([rows[f.key] for f in frames if f.key in rows]).to_csv(summary_csv, index=False)

    with ProcessPoolExecutor(jobs, mp_context=get_context("forkserver"), initializer=_init_worker) as pool:
        futures = [pool.submit(worker, frame, out_dir) for frame in todo]
        for n, future in enumerate(as_completed(futures), 1):
            row = future.result()
            rows[row["key"]] = row
            if row.get("error"):
                click.echo(f"сбой {row['key']}: {row['error']}")
            if n % 200 == 0:
                save()
                click.echo(f"{n}/{len(todo)}")
    save()
    failed = [r["key"] for r in rows.values() if any(pd.notna(r.get(k)) and r.get(k) for k in ("error", "g_error"))]
    if failed:
        raise click.ClickException(f"Ошибок обработки {len(failed)}. Проверьте {summary_csv}, первый сбой {failed[0]}")


@main.command("motion-rank")
@click.option(
    "--run-dir", callback=output_path, type=click.Path(exists=True, file_okay=False, path_type=Path), required=True
)
def motion_rank(run_dir: Path) -> None:
    """Оценки смаза кадров из плиточных сеток прогона ``motion``: ``scores.csv`` по убыванию зональной оценки."""
    from ocr_utils_2.spread_defects.motion import frame_vs_issue, midtone_score, motion_score

    frames = pd.read_csv(run_dir / "frames.csv", dtype={"issue": str})
    midtone_dir = run_dir.parent / "midtone"
    stem_by_key = dict(zip(frames.key, frames.path.map(lambda p: Path(p).stem), strict=False))
    rows = []
    for issue_key, group in frames.groupby("issue"):
        issue = str(issue_key)
        tiles = {}
        for key, stem in zip(group.key, group.path.map(lambda p: Path(p).stem), strict=False):
            path = run_dir / "tiles" / issue / f"{stem}.npz"
            if not path.exists():
                raise click.ClickException(f"Нет карты смаза для {key}. Повторите features.")
            tiles[key] = load_tiles(path)
        refs = [t.ref for t in tiles.values() if t.text.sum() >= 4]
        issue_ref = np.median(np.stack(refs).astype(np.float32), axis=0) if len(refs) >= 3 else None
        for key, t in tiles.items():
            score = motion_score(t)
            row = {"key": key, "issue": issue, **score.__dict__}
            if issue_ref is not None and t.text.sum() >= 4:
                z, dx, dy, loss = frame_vs_issue(t.ref, issue_ref)
                row.update({"frame_z": z, "frame_dx": dx, "frame_dy": dy, "frame_hf_loss": loss})
            # Полутоновый ореол — из второго прохода (если он уже был).
            mid_path = midtone_dir / issue / f"{stem_by_key[key]}.npz"
            if mid_path.exists():
                with np.load(mid_path) as data:
                    mid = MidtoneTiles(**{n: data[n] for n in MidtoneTiles.__dataclass_fields__})
                row.update({f"mid_{k}": v for k, v in midtone_score(mid, score.row, score.col).__dict__.items()})
            rows.append(row)
        click.echo(f"{issue}: {len(tiles)}")
    if not rows:
        raise click.ClickException("Нет измерений смаза. Проверьте features.csv и каталог motion/tiles.")
    scores = pd.DataFrame(rows).merge(frames[["key", "path", "index"]], on="key")
    scores = scores.sort_values("agree_peak", ascending=False)
    scores.to_csv(run_dir / "scores.csv", index=False)
    click.echo(f"записано {len(scores)} → {run_dir / 'scores.csv'}")


def load_midtone(path: Path) -> MidtoneTiles:
    """Читает сетку полутонов кадра из npz второго прохода.

    Args:
        path: Файл ``midtone/<выпуск>/<кадр>.npz``.

    Returns:
        ``MidtoneTiles``.
    """

    with np.load(path) as data:
        return MidtoneTiles(**{name: data[name] for name in MidtoneTiles.__dataclass_fields__})


def _print_mask_one(path: str, mask: Array) -> tuple[Array, Array]:
    """Плитки полиграфии кадра (растр, цвет) и высота букв среди плиток маски — воркер пула ``motion-zones``.

    Args:
        path: Файл кадра.
        mask: bool-сетка плиток, которые проверять.

    Returns:
        Сетка плиток полиграфии и сетка высоты букв.
    """
    from ocr_utils_2.spread_defects.blur_zones import print_mask

    try:
        return print_mask(read_rgb(Path(path)), mask)
    except OSError as error:
        raise click.ClickException(f"Ошибка чтения {path} — {error}") from error


@main.command("motion-zones")
@click.option(
    "--out-root", callback=output_path, type=click.Path(exists=True, file_okay=False, path_type=Path), required=True
)
@click.option(
    "--jobs",
    type=click.IntRange(min=1),
    default=8,
    show_default=True,
    help="Число процессов для отсева полиграфии.",
)
def motion_zones(out_root: Path, jobs: int) -> None:
    """Карта смаза по всему кадру: зоны ореола и двоения — ``motion/zones.csv`` и ``motion/zone_frames.csv``.

    Читает сетки кепстра (``motion/tiles``), полутонов (``midtone/``) и x сгиба из ``glyphs.csv`` (второй проход).
    Кадры, где нашлись зоны, читаются целиком: плитки растра и цветных плашек убираются из карты, зоны
    пересчитываются; зоны-заголовки (кегль крупнее набора вокруг, ``heading_ratio``) отбрасываются.
    ``zones.csv`` — строка на зону; ``zone_frames.csv`` — строка на кадр (число зон, сильнейшая
    зона, ореол кадра к выпуску, убрано плиток полиграфии), по убыванию ``mid_peak``.
    """
    from ocr_utils_2.spread_defects.blur_zones import (
        blur_zones,
        heading_ratio,
        is_heading,
        issue_midtone_level,
        zone_maps,
        zone_mask,
    )

    glyphs = pd.read_csv(out_root / "glyphs.csv", dtype={"issue": str}, usecols=["key", "issue", "path", "fold_x"])
    # Проход 1: карты всех кадров без отсева; уровень полутонов — по выпуску.
    frames: list[tuple[_GlyphFrame, MotionTiles, MidtoneTiles, float]] = []
    for issue_key, group in glyphs.groupby("issue"):
        issue = str(issue_key)
        loaded = []
        for r in _glyph_frames(group):
            stem = Path(r.path).stem
            tiles_file = out_root / "motion" / "tiles" / issue / f"{stem}.npz"
            mid_file = out_root / "midtone" / issue / f"{stem}.npz"
            if not tiles_file.exists() or not mid_file.exists():
                raise click.ClickException(f"Неполные данные для {r.key}. Повторите features и pass2.")
            loaded.append((r, load_tiles(tiles_file), load_midtone(mid_file)))
        masks = [zone_mask(mid, r.fold_x) for r, _, mid in loaded]
        level = issue_midtone_level([mid for _, _, mid in loaded], masks)
        frames.extend((r, tiles, mid, level) for r, tiles, mid in loaded)
        click.echo(f"{issue}: кадров {len(loaded)}, уровень полутонов {level:.3f}")
    if not frames:
        raise click.ClickException("Нет карт смаза. Проверьте завершение features и pass2.")
    first = [zone_maps(tiles, mid, r.fold_x, level) for r, tiles, mid, level in frames]
    candidates = [n for n, maps in enumerate(first) if blur_zones(maps, frames[n][0].fold_x)]
    click.echo(f"До отсева полиграфии отмечено кадров — {len(candidates)}")

    # Проход 2: у кандидатов — плитки полиграфии из полного кадра.
    excluded, heights = {}, {}
    ctx = get_context("forkserver")
    with ProcessPoolExecutor(jobs, mp_context=ctx, initializer=_init_worker) as pool:
        futures = {pool.submit(_print_mask_one, frames[n][0].path, first[n].mask): n for n in candidates}
        for future in as_completed(futures):
            excluded[futures[future]], heights[futures[future]] = future.result()

    zone_rows, frame_rows = [], []
    for n, (r, tiles, mid, level) in enumerate(frames):
        maps = zone_maps(tiles, mid, r.fold_x, level, excluded.get(n))
        zones = blur_zones(maps, r.fold_x)
        # Заголовки: зона с кеглем заметно крупнее набора вокруг на той же полосе — ореол от кегля, не смаз.
        flags = [n in heights and is_heading(heading_ratio(z, heights[n], r.fold_x)) for z in zones]
        headings = sum(flags)
        zones = [z for z, flag in zip(zones, flags, strict=False) if not flag]
        base = {"key": r.key, "issue": r.issue, "path": r.path}
        for number, zone in enumerate(zones, start=1):
            x0, y0, x1, y1 = zone.box_px()
            fields = {k: v for k, v in zone.__dict__.items() if k not in ("side", "band")}
            zone_rows.append(
                {**base, "zone": number, **fields, "side": zone.side.value, "band": zone.band.value}
                | {"x0": x0, "y0": y0, "x1": x1, "y1": y1}
            )
        peak = np.nanmax(maps.mid_rel) if np.isfinite(maps.mid_rel).any() else np.nan
        frame_rows.append(
            {
                **base,
                "zones": len(zones),
                "mid_peak": float(peak),
                "zone_tiles": int(sum(z.tiles for z in zones)),
                "map_tiles": int(maps.mask.sum()),
                "print_tiles": int(excluded[n].sum()) if n in excluded else 0,
                "heading_zones": headings,
                "frame_rel": maps.frame_rel,
                "issue_level": level,
            }
        )
    zones_df = pd.DataFrame(zone_rows)
    frames_df = pd.DataFrame(frame_rows).sort_values("mid_peak", ascending=False)
    zones_df.to_csv(out_root / "motion" / "zones.csv", index=False)
    frames_df.to_csv(out_root / "motion" / "zone_frames.csv", index=False)
    click.echo(f"кадров {len(frames_df)}, зональный отбор {int((frames_df.zones > 0).sum())}, зон {len(zones_df)}")


@main.command("motion-zone-sheets")
@click.option(
    "--out-root", callback=output_path, type=click.Path(exists=True, file_okay=False, path_type=Path), required=True
)
@click.option(
    "--min-peak", default=0.0, show_default=True, help="Минимальный ореол для отбора по карте зон (если без --keys)."
)
@click.option(
    "--max-frame-rel",
    default=1.8,
    show_default=True,
    help="Предел ореола всего кадра для отбора по карте зон (если без --keys).",
)
@click.option(
    "--keys",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Ключи кадров из столбца key таблицы CSV. Подпись label выводится над кадром.",
)
@click.option(
    "--max-zones", type=click.IntRange(min=1), default=4, show_default=True, help="Лимит фрагментов одного кадра."
)
@click.option(
    "--jobs", type=click.IntRange(min=1), default=8, show_default=True, help="Число процессов для чтения JPEG."
)
@click.option(
    "--plain-names",
    is_flag=True,
    help="Имена файлов для папок симлинков (``1980_11_IMG_0847.jpg``), без места в рейтинге.",
)
@click.option("--out-dir", callback=output_path, type=click.Path(file_okay=False, path_type=Path), default=None)
def motion_zone_sheets(
    out_root: Path,
    min_peak: float,
    max_frame_rel: float,
    keys: Path | None,
    max_zones: int,
    jobs: int,
    plain_names: bool,
    out_dir: Path | None,
) -> None:
    """Список и листы отсмотра по карте зон и по двоению с ореолом в точке пика."""
    from ocr_utils_2.spread_defects.motion import FRAME_AGREE_MIN, FRAME_MID_AT_PEAK_REL_MIN
    from ocr_utils_2.spread_defects.zone_sheets import render_zone_sheet

    motion_dir = out_root / "motion"
    frames = pd.read_csv(motion_dir / "zone_frames.csv", dtype={"issue": str})
    try:
        zones = pd.read_csv(motion_dir / "zones.csv")
    except pd.errors.EmptyDataError:
        zones = pd.DataFrame(columns=["key", "zone"])

    score_columns = ["key", "agree_peak", "mid_at_peak_rel", "row", "col"]
    scores_path = motion_dir / "scores.csv"
    scores = (
        pd.read_csv(scores_path, usecols=lambda col: col in score_columns) if scores_path.exists() else pd.DataFrame()
    )
    if not keys and (not set(score_columns).issubset(scores.columns) or not frames.key.isin(scores.key).all()):
        raise click.ClickException("Нет полного набора оценок правила кадра. Выполните motion-rank после pass2.")
    if not keys and not scores.key.isin(frames.key).all():
        raise click.ClickException("Нет полного набора карт зон. Проверьте pass2 и motion-zones.")
    frames = frames.merge(scores.reindex(columns=score_columns), on="key", how="left", validate="one_to_one")
    frames["by_zone"] = (frames.mid_peak >= min_peak) & (frames.frame_rel <= max_frame_rel) & (frames.zones > 0)
    frames["by_frame_rule"] = (
        (frames.agree_peak >= FRAME_AGREE_MIN)
        & (frames.mid_at_peak_rel >= FRAME_MID_AT_PEAK_REL_MIN)
        & (frames.row >= 0)
        & (frames.col >= 0)
    )

    labels = {}
    if keys:
        wanted = pd.read_csv(keys)
        chosen = frames[frames.key.isin(wanted.key)]
        if not wanted.key.isin(frames.key).all():
            raise click.ClickException("Неизвестные кадры --keys. Проверьте имена папок и файлов.")
        if "label" in wanted.columns:
            labels = dict(zip(wanted.key, wanted.label, strict=False))
    else:
        chosen = frames[frames.by_zone | frames.by_frame_rule]
    chosen = chosen.sort_values("mid_peak", ascending=False).reset_index(drop=True)
    out_dir = out_dir or motion_dir / "zone_sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    glyphs = (
        pd.read_csv(out_root / "glyphs.csv", dtype={"issue": str}, usecols=["key", "fold_x"]).set_index("key").fold_x
    )
    tasks = []
    for rank, r in enumerate(_records(chosen), start=1):
        frame_zones = zones[zones.key == r["key"]].sort_values("zone").head(max_zones)
        if plain_names:
            # Год и номер выпуска без хвоста папки («оплачено…»), как в именах симлинков.
            name = f"{r['issue'][:7].replace('/', '_')}_{Path(r['path']).stem}.jpg"
        else:
            name = f"{rank:03d}_{r['issue'].replace('/', '_').replace(' ', '_')}_{Path(r['path']).stem}.jpg"
        tasks.append(
            (
                r,
                _records(frame_zones),
                float(glyphs.get(r["key"], np.nan)),
                out_dir / name,
                labels.get(r["key"]),
            )
        )
    ctx = get_context("forkserver")
    with ProcessPoolExecutor(jobs, mp_context=ctx, initializer=_init_worker) as pool:
        futures = [pool.submit(render_zone_sheet, *task) for task in tasks]
        for future in as_completed(futures):
            click.echo(future.result())
    manifest = chosen[
        ["key", "path", "zones", "by_zone", "by_frame_rule", "agree_peak", "mid_at_peak_rel", "row", "col"]
    ]
    manifest.assign(sheet=[task[3].name for task in tasks]).to_csv(out_dir / "candidates.csv", index=False)
    click.echo(f"листов {len(tasks)} → {out_dir}")


def features_done(out_root: Path, frame: Frame) -> Path:
    """Файл-признак «кадр посчитан общим проходом»: npz корешка (пишется вторым, после смаза).

    Args:
        out_root: Корень выхода стенда.
        frame: Кадр.

    Returns:
        Путь npz профилей корешка.
    """
    motion = tiles_path(out_root / "motion", frame)
    return gutter_path(out_root / "gutter", frame) if motion.exists() else motion


def _features_one(frame: Frame, out_root: Path) -> dict[str, Any]:
    """Общий проход по кадру: одно чтение с медленного диска, признаки смаза и корешка (воркер пула).

    Args:
        frame: Кадр.
        out_root: Корень выхода стенда (``motion/``, ``gutter/``).

    Returns:
        Сводка кадра: поля смаза и поля корешка (у вторых — префикс ``g_`` для служебных полей).
    """
    try:
        rgb = read_rgb(frame.path)
    except Exception as error:  # битый файл не должен ронять прогон по паку
        return {
            "key": frame.key,
            "issue": frame.issue,
            "index": frame.index,
            "path": str(frame.path),
            "error": repr(error),
        }
    motion_row = _motion_one(frame, out_root / "motion", rgb)
    gutter_row = _gutter_one(frame, out_root / "gutter", rgb)
    shared = {"key", "issue", "index", "path", "width"}
    merged = dict(motion_row)
    merged.update(
        {(k if k not in {"seconds", "error"} else f"g_{k}"): v for k, v in gutter_row.items() if k not in shared}
    )
    return merged


@main.command()
@click.option("--root", type=click.Path(exists=True, file_okay=False, path_type=Path), required=True)
@click.option("--only", multiple=True, help="Префикс ключа выпуска (``1985/02``, ``1979``); можно несколько.")
@click.option("--out-root", callback=output_path, type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option(
    "--jobs", type=click.IntRange(min=1), default=8, show_default=True, help="Воркеров (диск NTFS-3G — узкое место)."
)
@click.option("--force", is_flag=True, help="Пересчитать ранее сохранённые npz.")
def features(root: Path, only: tuple[str, ...], out_root: Path, jobs: int, force: bool) -> None:
    """Общий проход: признаки смаза и корешка за одно чтение кадра; сводки ``motion/frames.csv``,
    ``gutter/frames.csv``."""
    summary = out_root / "features.csv"
    run_pool(iter_pack(root, only), _features_one, out_root, summary, jobs, force, features_done)
    for sub in ("motion", "gutter"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(summary, out_root / sub / "frames.csv")


def pages_path(out_dir: Path, frame: Frame) -> Path:
    """Путь json с числовыми токенами колонтитула кадра: ``<out>/tokens/<выпуск>/<имя>.json``.

    Args:
        out_dir: Папка прогона ``pages``.
        frame: Кадр.

    Returns:
        Путь файла (папка не создаётся).
    """
    return out_dir / "tokens" / frame.issue / (frame.path.stem + ".json")


def _pages_one(frame: Frame, out_dir: Path, place: str = "header") -> dict[str, Any]:
    """Номера страниц обеих полос кадра из колонтитула (воркер пула): json токенов и строка сводки.

    Args:
        frame: Кадр.
        out_dir: Папка прогона.
        place: Где номер на полосе — значение ``NumberPlace`` (``header`` — верхний колонтитул, ``footer`` — нижний).

    Returns:
        Строка: ключ, выпуск, номер кадра, номера левой/правой полосы и их уверенность, x сгиба (полный масштаб).
    """
    import json

    from ocr_utils_2.spread_defects.sequence import NumberPlace, read_numbers

    row = {"key": frame.key, "issue": frame.issue, "index": frame.index, "path": str(frame.path)}
    try:
        left, right, tokens, fold_x = read_numbers(read_rgb(frame.path, reduce=2), place=NumberPlace(place))
    except Exception as error:  # битый файл не должен ронять прогон по паку
        return {**row, "error": repr(error)}
    target = pages_path(out_dir, frame)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps([t.__dict__ for t in tokens], ensure_ascii=False))
    return {
        **row,
        "left": left.value if left else None,
        "left_conf": left.confidence if left else None,
        "right": right.value if right else None,
        "right_conf": right.confidence if right else None,
        "fold_x": fold_x * 2,
        "error": "",
    }


@main.command()
@click.option("--root", type=click.Path(exists=True, file_okay=False, path_type=Path), required=True)
@click.option("--only", multiple=True, help="Префикс ключа выпуска (``1985/02``, ``1979``); можно несколько.")
@click.option("--out-dir", callback=output_path, type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option(
    "--jobs",
    type=click.IntRange(min=1),
    default=12,
    show_default=True,
    help="Воркеров (tesseract однопоточный, чтение — половина кадра).",
)
@click.option("--force", is_flag=True, help="Пересчитать ранее сохранённые JSON.")
@click.option(
    "--place",
    type=click.Choice(["header", "footer"]),
    default="header",
    show_default=True,
    help="Где номер страницы: в верхнем (header) или нижнем (footer) колонтитуле.",
)
def pages(root: Path, only: tuple[str, ...], out_dir: Path, jobs: int, force: bool, place: str) -> None:
    """Номера страниц из колонтитула по всем кадрам пака (tesseract, верхняя или нижняя полоса); сводка
    ``frames.csv``."""
    from functools import partial

    worker = partial(_pages_one, place=place)
    run_pool(iter_pack(root, only), worker, out_dir, out_dir / "frames.csv", jobs, force, pages_path)


@main.command()
@click.option(
    "--run-dir", callback=output_path, type=click.Path(exists=True, file_okay=False, path_type=Path), required=True
)
def sequence(run_dir: Path) -> None:
    """Разрывы ряда номеров по выпускам (пропуски, повторы): ``events.csv`` и ``issues.csv``."""
    from ocr_utils_2.spread_defects.sequence import chosen_offsets, offset_candidates, offset_runs, sequence_events

    frames = pd.read_csv(run_dir / "frames.csv", dtype={"issue": str}).sort_values(["issue", "index", "key"])
    events, issues = [], []
    for issue, group in frames.groupby("issue"):
        group = group.reset_index(drop=True)
        candidates = [
            offset_candidates(k, None if pd.isna(left) else int(left), None if pd.isna(right) else int(right))
            for k, (left, right) in enumerate(zip(group.left, group.right, strict=False))
        ]
        found = sequence_events(candidates)
        for event in found:
            events.append(
                {
                    "issue": issue,
                    "kind": event.kind.value,
                    "frame_before": group.key[event.before],
                    "frame_after": group.key[event.after],
                    "number_before": event.number_before,
                    "number_after": event.number_after,
                    "spreads": event.missing_spreads,
                }
            )
        # Номера только из участков (не одиночек): обложка и мусорные числа на краях выпуска не в счёт.
        runs = offset_runs(chosen_offsets(candidates))
        numbered = [run.offset + 2 * k for run in runs for k in run.frames]
        issues.append(
            {
                "issue": issue,
                "frames": len(group),
                "numbered": len(numbered),
                "first_page": min(numbered) if numbered else None,
                "last_page": max(numbered) + 1 if numbered else None,
                "events": len(found),
            }
        )
    pd.DataFrame(events).to_csv(run_dir / "events.csv", index=False)
    pd.DataFrame(issues).to_csv(run_dir / "issues.csv", index=False)
    click.echo(f"выпусков {len(issues)}, событий {len(events)} → {run_dir / 'events.csv'}")


def _pass2_one(frame: Frame, out_root: Path) -> dict[str, Any]:
    """Второй проход по кадру: буквы у сгиба (сжатие у корешка, мера по глифам) и номера страниц (воркер пула).

    Args:
        frame: Кадр.
        out_root: Корень выхода стенда (``pages/tokens/…json`` пишется здесь).

    Returns:
        Сводка: x сгиба и доля «сгиб режет текст»; по сторонам — сжатие у края, контроль, край текста, буквы;
        номера левой и правой полосы с уверенностью.
    """
    import json

    from ocr_utils_2.spread_defects.gutter import LEFT, RIGHT, ZONES, find_fold, glyph_components, glyph_edge
    from ocr_utils_2.spread_defects.motion import MidtoneTiles, midtone_tiles
    from ocr_utils_2.spread_defects.sequence import read_numbers

    row = {"key": frame.key, "issue": frame.issue, "index": frame.index, "path": str(frame.path)}
    try:
        rgb = read_rgb(frame.path)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        fold, cut = find_fold(gray)
        cx, cy, w, h, glyph_h = glyph_components(gray)
        fold_x = float(np.polyval(fold, gray.shape[0] / 2))
        half = cv2.resize(rgb, (rgb.shape[1] // 2, rgb.shape[0] // 2), interpolation=cv2.INTER_AREA)
        left, right, tokens, _ = read_numbers(half, fold_x / 2)
        midtones = midtone_tiles(rgb)
    except Exception as error:  # битый файл не должен ронять прогон по паку
        return {**row, "error": repr(error)}
    row.update({"height": gray.shape[0], "width": gray.shape[1], "fold_x": fold_x, "fold_ink": round(cut, 3)})
    row["glyph_h"] = glyph_h
    for side in (LEFT, RIGHT):
        edge = glyph_edge(cx, cy, w, h, glyph_h, fold, side, gray.shape[0])
        if edge is None:
            continue
        row.update(
            {
                f"{side}_near": edge.near_ratio,
                f"{side}_next": edge.next_ratio,
                f"{side}_edge": edge.edge,
                f"{side}_glyphs": edge.glyphs,
                f"{side}_near_glyphs": edge.near_glyphs,
            }
        )
        row.update({f"{side}_zone{z}": edge.zone_ratio[z] for z in range(ZONES)})
    target = pages_path(out_root / "pages", frame)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps([t.__dict__ for t in tokens], ensure_ascii=False))
    # Карта полутонов пишется последней — её наличие и есть «кадр прошёл второй проход».
    mid_target = pass2_done(out_root, frame)
    mid_target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(mid_target, **{n: getattr(midtones, n) for n in MidtoneTiles.__dataclass_fields__})
    row.update(
        {
            "left": left.value if left else None,
            "left_conf": left.confidence if left else None,
            "right": right.value if right else None,
            "right_conf": right.confidence if right else None,
            "error": "",
        }
    )
    return row


def pass2_done(out_root: Path, frame: Frame) -> Path:
    """Файл-признак «кадр прошёл второй проход»: npz карты полутонов (пишется последним).

    Args:
        out_root: Корень выхода стенда.
        frame: Кадр.

    Returns:
        Путь ``<out_root>/midtone/<выпуск>/<кадр>.npz``.
    """
    return out_root / "midtone" / frame.issue / (frame.path.stem + ".npz")


@main.command()
@click.option("--root", type=click.Path(exists=True, file_okay=False, path_type=Path), required=True)
@click.option("--only", multiple=True, help="Префикс ключа выпуска (``1985/02``, ``1979``); можно несколько.")
@click.option("--out-root", callback=output_path, type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option(
    "--jobs",
    type=click.IntRange(min=1),
    default=12,
    show_default=True,
    help="Воркеров (диск NTFS-3G и однопоточный tesseract).",
)
@click.option("--force", is_flag=True, help="Пересчитать кадры, уже прошедшие проход.")
def pass2(root: Path, only: tuple[str, ...], out_root: Path, jobs: int, force: bool) -> None:
    """Второй проход: буквы у сгиба (``glyphs.csv``) и номера страниц (``pages/frames.csv``) за одно чтение кадра."""
    summary = out_root / "glyphs.csv"
    run_pool(iter_pack(root, only), _pass2_one, out_root, summary, jobs, force, pass2_done)
    (out_root / "pages").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(summary, out_root / "pages" / "frames.csv")


def fold_midtone(mid_path: Path, fold_x: float) -> tuple[float, float]:
    """Расфокус у сгиба: доля полутонов в плитках основного набора у сгиба к медиане кадра, по сторонам.

    Args:
        mid_path: npz карты полутонов кадра (второй проход).
        fold_x: x сгиба посередине высоты, px полного кадра.

    Returns:
        (левая, правая) — отношение медианы доли полутонов плиток, центр которых не дальше ``FOLD_TILES`` плиток
        от сгиба, к медиане по кадру; NaN, если плиток мало.
    """
    from ocr_utils_2.spread_defects.motion import BODY_INK, BODY_LINES, TILE, MidtoneTiles

    with np.load(mid_path) as data:
        mid = MidtoneTiles(**{n: data[n] for n in MidtoneTiles.__dataclass_fields__})
    # У сгиба плитки часто не «внутренние» (сосед — тень корешка), поэтому здесь без interior_mask.
    body = mid.text & (mid.ink >= BODY_INK) & (mid.lines <= BODY_LINES)
    if body.sum() < 10:
        return np.nan, np.nan
    frame = float(np.median(mid.mid[body]))
    centers = (np.arange(body.shape[1]) + 0.5) * TILE - fold_x
    out = []
    for side in (-1, 1):
        near_cols = (np.sign(centers) == side) & (np.abs(centers) <= FOLD_TILES * TILE)
        values = mid.mid[:, near_cols][body[:, near_cols]]
        out.append(float(np.median(values)) / frame if len(values) >= 4 and frame > 0 else np.nan)
    return out[0], out[1]


# Полоса «у сгиба» для расфокуса, плиток по 256 px (≈ 2.2 см при 450 dpi).
FOLD_TILES = 1.5


@main.command("gutter-rank")
@click.option(
    "--out-root", callback=output_path, type=click.Path(exists=True, file_okay=False, path_type=Path), required=True
)
def gutter_rank(out_root: Path) -> None:
    """Сводка по корешку: сжатие букв у края текста (``glyphs.csv``) и расфокус у сгиба (полутона) —
    ``gutter/scores.csv``."""
    glyphs = pd.read_csv(out_root / "glyphs.csv", dtype={"issue": str})
    rows = []
    for r in _glyph_frames(glyphs):
        mid_path = out_root / "midtone" / r.issue / f"{Path(r.path).stem}.npz"
        left, right = (
            fold_midtone(mid_path, r.fold_x) if mid_path.exists() and np.isfinite(r.fold_x) else (np.nan, np.nan)
        )
        rows.append({"key": r.key, "L_blur": left, "R_blur": right})
    scores = glyphs.merge(pd.DataFrame(rows), on="key")
    # Сжатие засчитывается, если следующая полоса за краем — как середина (контроль: иначе это не край текста,
    # а обложка, таблица или иная вёрстка).
    for side in ("L", "R"):
        for suffix in ("near", "next"):
            if f"{side}_{suffix}" not in scores:
                scores[f"{side}_{suffix}"] = np.nan
        valid = scores[f"{side}_next"].between(0.9, 1.1)
        scores[f"{side}_squeeze"] = np.where(valid, scores[f"{side}_near"], np.nan)
    scores["squeeze"] = scores[["L_squeeze", "R_squeeze"]].min(axis=1)
    scores["blur"] = scores[["L_blur", "R_blur"]].max(axis=1)
    (out_root / "gutter").mkdir(parents=True, exist_ok=True)
    scores.to_csv(out_root / "gutter" / "scores.csv", index=False)
    click.echo(f"записано {len(scores)} → {out_root / 'gutter' / 'scores.csv'}")


def pass3_done(out_root: Path, frame: Frame) -> Path:
    """npz строк у сгиба кадра (третий проход): ``<out_root>/lines/<выпуск>/<кадр>.npz``.

    Args:
        out_root: Корень выхода стенда.
        frame: Кадр.

    Returns:
        Путь npz.
    """
    return out_root / "lines" / frame.issue / (frame.path.stem + ".npz")


def _pass3_one(frame: Frame, out_root: Path) -> dict[str, Any]:
    """Третий проход по кадру: строки у сгиба и признаки концевых букв против опорных (воркер пула).

    Args:
        frame: Кадр.
        out_root: Корень выхода стенда.

    Returns:
        Строка сводки: ключ, выпуск, номер, путь, число строк по сторонам, время; ``error`` при сбое.
    """
    from ocr_utils_2.defocus_detection.dom import gradient_threshold
    from ocr_utils_2.spread_defects.glyph_quality import lines_table, measure_line
    from ocr_utils_2.spread_defects.gutter import find_fold
    from ocr_utils_2.spread_defects.lines import LEFT, RIGHT, find_glyphs, side_lines

    started = time.time()
    row = {"key": frame.key, "issue": frame.issue, "index": frame.index, "path": str(frame.path)}
    try:
        gray = cv2.cvtColor(read_rgb(frame.path), cv2.COLOR_RGB2GRAY).astype(np.float32)
        fold, cut = find_fold(gray)
        glyphs = find_glyphs(gray)
        threshold = gradient_threshold(gray.astype(np.uint8))
        measures = []
        for side in (LEFT, RIGHT):
            if not np.isfinite(glyphs.glyph_h):
                break
            for line in side_lines(glyphs, fold, side):
                measure = measure_line(gray, glyphs, line, side, threshold)
                if measure is not None:
                    measures.append(measure)
    except Exception as error:  # битый файл не должен ронять прогон по паку
        return {**row, "error": repr(error)}
    target = pass3_done(out_root, frame)
    target.parent.mkdir(parents=True, exist_ok=True)
    table: dict[str, Any] = lines_table(measures) if measures else {}
    np.savez_compressed(
        target,
        fold=fold,
        fold_ink=cut,
        height=gray.shape[0],
        width=gray.shape[1],
        frame_glyph_h=glyphs.glyph_h,
        **table,
    )
    sides = [m.side for m in measures]
    return {
        **row,
        "L_lines": sides.count(LEFT),
        "R_lines": sides.count(RIGHT),
        "seconds": round(time.time() - started, 2),
        "error": "",
    }


@main.command()
@click.option("--root", type=click.Path(exists=True, file_okay=False, path_type=Path), required=True)
@click.option("--only", multiple=True, help="Префикс ключа выпуска (``1985/02``, ``1979``); можно несколько.")
@click.option("--out-root", callback=output_path, type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option(
    "--jobs", type=click.IntRange(min=1), default=12, show_default=True, help="Воркеров (диск NTFS-3G — узкое место)."
)
@click.option("--force", is_flag=True, help="Пересчитать кадры, уже прошедшие проход.")
def pass3(root: Path, only: tuple[str, ...], out_root: Path, jobs: int, force: bool) -> None:
    """Третий проход: строки у сгиба, признаки концевых букв против опорных той же строки (``lines/…npz``)."""
    run_pool(iter_pack(root, only), _pass3_one, out_root, out_root / "pass3.csv", jobs, force, pass3_done)


@main.command("pass3-rank")
@click.option(
    "--out-root", callback=output_path, type=click.Path(exists=True, file_okay=False, path_type=Path), required=True
)
def pass3_rank_cmd(out_root: Path) -> None:
    """Признаки кадров третьего прохода (``pass3_scores.csv``): худшие четверти, пересвет, буквы под переплётом."""
    from ocr_utils_2.spread_defects.pass3_rank import rank

    scores = rank(out_root)
    scores.to_csv(out_root / "pass3_scores.csv", index=False)
    click.echo(f"кадров {len(scores)} → {out_root / 'pass3_scores.csv'}")


def pass4_done(out_root: Path, frame: Frame) -> Path:
    """npz сетки пересвета кадра: ``<out_root>/exposure/<выпуск>/<кадр>.npz``.

    Args:
        out_root: Корень выхода стенда.
        frame: Кадр.

    Returns:
        Путь npz.
    """
    return out_root / "exposure" / frame.issue / (frame.path.stem + ".npz")


def _pass4_one(frame: Frame, out_root: Path) -> dict[str, Any]:
    """Пересвет по плиткам кадра (воркер пула): npz сетки и сводка по полосам.

    Args:
        frame: Кадр.
        out_root: Корень выхода стенда.

    Returns:
        Строка сводки (``exposure.side_summary``) с ключом, выпуском, путём и x сгиба; ``error`` при сбое.
    """
    from ocr_utils_2.spread_defects.exposure import ExposureTiles, exposure_tiles, side_summary
    from ocr_utils_2.spread_defects.gutter import find_fold

    row = {"key": frame.key, "issue": frame.issue, "index": frame.index, "path": str(frame.path)}
    try:
        rgb = read_rgb(frame.path)
        fold, _ = find_fold(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32))
        fold_x = float(np.polyval(fold, rgb.shape[0] / 2))
        tiles = exposure_tiles(rgb)
    except Exception as error:  # битый файл не должен ронять прогон по паку
        return {**row, "error": repr(error)}
    target = pass4_done(out_root, frame)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **{n: getattr(tiles, n) for n in ExposureTiles.__dataclass_fields__})
    return {**row, "fold_x": fold_x, **side_summary(tiles, fold_x), "error": ""}


@main.command()
@click.option("--root", type=click.Path(exists=True, file_okay=False, path_type=Path), required=True)
@click.option("--only", multiple=True, help="Префикс ключа выпуска.")
@click.option("--out-root", callback=output_path, type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option(
    "--jobs", type=click.IntRange(min=1), default=14, show_default=True, help="Воркеров (диск NTFS-3G — узкое место)."
)
@click.option("--force", is_flag=True, help="Пересчитать кадры, уже прошедшие проход.")
def pass4(root: Path, only: tuple[str, ...], out_root: Path, jobs: int, force: bool) -> None:
    """Четвёртый проход: пересвет по плиткам (толщина штриха, светлота и доля краски) — ``exposure.csv``."""
    run_pool(iter_pack(root, only), _pass4_one, out_root, out_root / "exposure.csv", jobs, force, pass4_done)


def copies_done(out_root: Path, frame: Frame) -> Path:
    """npz сетки признаков ксерокопии кадра: ``<out_root>/copies/<выпуск>/<кадр>.npz``.

    Args:
        out_root: Корень выхода стенда.
        frame: Кадр.

    Returns:
        Путь файла (папка не создаётся).
    """
    return out_root / "copies" / frame.issue / (frame.path.stem + ".npz")


def _copies_one(frame: Frame, out_root: Path) -> dict[str, Any]:
    """Признаки ксерокопии по плиткам кадра (воркер пула): npz сетки и сводка по полосам.

    Args:
        frame: Кадр.
        out_root: Корень выхода стенда.

    Returns:
        Строка сводки (``photocopy.side_summary``) с ключом, выпуском, путём и x сгиба; ``error`` при сбое.
    """
    from ocr_utils_2.spread_defects.gutter import find_fold
    from ocr_utils_2.spread_defects.photocopy import CopyTiles, copy_tiles, side_summary

    row = {"key": frame.key, "issue": frame.issue, "index": frame.index, "path": str(frame.path)}
    try:
        rgb = read_rgb(frame.path)
        fold, _ = find_fold(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32))
        fold_x = float(np.polyval(fold, rgb.shape[0] / 2))
        tiles = copy_tiles(rgb)
    except Exception as error:  # битый файл не должен ронять прогон по паку
        return {**row, "error": repr(error)}
    target = copies_done(out_root, frame)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **{n: getattr(tiles, n) for n in CopyTiles.__dataclass_fields__})
    return {**row, "fold_x": fold_x, **side_summary(tiles, fold_x), "error": ""}


@main.command()
@click.option("--root", type=click.Path(exists=True, file_okay=False, path_type=Path), required=True)
@click.option("--only", multiple=True, help="Префикс ключа выпуска.")
@click.option("--out-root", callback=output_path, type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option(
    "--jobs", type=click.IntRange(min=1), default=14, show_default=True, help="Воркеров (диск NTFS-3G — узкое место)."
)
@click.option("--force", is_flag=True, help="Пересчитать кадры, уже прошедшие проход.")
def copies(root: Path, only: tuple[str, ...], out_root: Path, jobs: int, force: bool) -> None:
    """Признаки ксерокопии по полосам (цвет и зерно бумаги, крап, краска, неровность фона) — ``copies.csv``."""
    from ocr_utils_2.spread_defects.photocopy import FEATURES, pages_table, relative_features

    summary = out_root / "copies.csv"
    run_pool(iter_pack(root, only), _copies_one, out_root, summary, jobs, force, copies_done)
    pages = pages_table(pd.read_csv(summary, dtype={"issue": str}))
    if not pages.empty and set(FEATURES).issubset(pages.columns):
        pages = relative_features(pages)
    pages.to_csv(out_root / "copies_pages.csv", index=False)
