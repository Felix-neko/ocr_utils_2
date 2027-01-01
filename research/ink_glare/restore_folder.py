"""Восстановить краску на всех кадрах папки: python research/ink_glare/restore_folder.py ПАПКА ВЫХОД [SITE_PACKAGES]

ВЫХОД/результат — все кадры под прежними именами (где правки нет — точная копия файла), ВЫХОД/было-стало — только
исправленные, в порядке убывания дефекта, ВЫХОД/список.csv — тяжесть до и после. Исходная папка только читается.
SITE_PACKAGES — где лежит torch: с ним считает видеокарта, без него процессор. Готовые кадры при повторе пропускаются.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import multiprocessing as mp
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ink_glare import bleed_guard, pale_ink, raster
from ink_glare.color_ink import METHODS
from ink_glare.color_ink import version as color_version
from ink_glare.detect import Array, find_glare
from ink_glare.restore_fast import keep_heap, restore_fast
from ocr_utils_2._review import init_worker
from ocr_utils_2._sidecar import file_sha256

LIVE = Path("/mnt/dump3/yandex_disk_linux_baby_zergling")
# Каждому нужно около 2 ГБ видеопамяти.
WORKERS = 3
Row = tuple[str, float, float, float]


def start(packages: str) -> None:
    """Готовит процесс пула."""
    init_worker()
    keep_heap()
    if packages and packages not in sys.path:
        sys.path.append(packages)


def fixed(
    bgr: Array,
    packages: str,
    color_ink: str | None = None,
    source: Path | None = None,
    guard: raster.Protection | None = None,
    blocked: tuple[bleed_guard.Box, ...] = (),
    decisions: list[pale_ink.Decision] | None = None,
) -> Array:
    """``zones5`` на видеокарте или на процессоре."""
    if not packages:
        result, _ = restore_fast(
            bgr, color_ink=color_ink, source=source, guard=guard, blocked=blocked, decisions=decisions
        )
        return result
    if color_ink:
        raise ValueError("Цветная печать поддерживается только CPU")
    from ink_glare.restore_cuda import restore_cuda

    return restore_cuda(bgr, guard)[0]


def write_jpeg(path: Path, bgr: Array, quality: int, source: Image.Image | None = None) -> None:
    """Пишет через временный файл; плотность, EXIF и профиль берёт у исходника."""
    keep = {k: source.info[k] for k in ("dpi", "exif", "icc_profile") if k in source.info} if source else {}
    draft = path.with_name(path.name + ".part")
    image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    image.save(draft, "JPEG", quality=quality, subsampling=0 if source else 2, **keep)
    draft.replace(path)


def one(job: tuple[Path, Path, str, str | None, tuple[bleed_guard.Box, ...]]) -> Row:
    """Один кадр: имя, тяжесть до и после, доля изменённых пикселей, %."""
    path, out, packages, color_ink, protected = job
    target, pair, note = (
        out / "результат" / path.name,
        out / ".работа" / path.name,
        out / ".работа" / f"{path.name}.txt",
    )
    log = note.with_suffix(".csv")
    if target.exists() and note.exists() and (not color_ink or log.exists()):
        before, after, share = map(float, note.read_text().split())
        return path.name, before, after, share
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError(f"Кадр не читается: {path}")
    table = out / "результат" / raster.TABLE
    guard = raster.from_source(bgr, path, table if table.exists() else None)
    decisions: list[pale_ink.Decision] = []
    done = fixed(bgr, packages, color_ink, path, guard, protected, decisions)
    if color_ink:
        with log.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            for entry in decisions:
                donor = entry.donor
                action = "усиление" if donor else "образец" if entry.line.dense else "защита"
                writer.writerow(
                    [path.name, *entry.line.box, *(donor.box if donor else ("",) * 4), entry.changed, action]
                )
    if protected:
        done = done.copy()
        bleed_guard.preserve(bgr, done, protected)
    share = 100 * float((done != bgr).any(2).mean())
    before = after = find_glare(bgr, guard).severity()
    if share > 0:
        after = find_glare(done, guard).severity()
        with Image.open(path) as source:
            write_jpeg(target, done, 98, source)
        gap = np.full((bgr.shape[0], 40, 3), (0, 0, 255), np.uint8)
        write_jpeg(pair, np.hstack([bgr, gap, done]), 90)
    else:
        shutil.copyfile(path, target)
    note.write_text(f"{before:.3f} {after:.3f} {share:.4f}")
    return path.name, before, after, share


def main(
    folder: Path,
    out: Path,
    packages: str = "",
    *,
    color_ink: str | None = None,
    reviewed: Path | None = None,
    raster_table: Path | None = None,
) -> None:
    """Обрабатывает папку и раскладывает пары по тяжести."""
    if out.resolve().is_relative_to(LIVE):
        raise ValueError("Выход нельзя класть на Яндекс.Диск")
    if packages and color_ink:
        raise ValueError("Цветная печать поддерживается только CPU")
    version = out / ".работа" / "режим.txt"
    method = color_version(color_ink)
    paths = sorted(folder.glob("*.jpg"))
    protected = {}
    if reviewed is not None:
        if packages:
            raise ValueError("Отсмотр просвечивания выполнен для CPU")
        protected = bleed_guard.load(reviewed, paths, method)
        method += "-" + file_sha256(reviewed)
    method += "-whole-art-v1-raster-v1"
    if raster_table is not None:
        method += "-" + file_sha256(raster_table)
    previous = version.read_text() if version.exists() else "zones5"
    if previous != method and out.exists() and any(out.iterdir()):
        raise ValueError("Выберите отдельную папку для другого варианта zones5")
    for name in ("результат", ".работа", "было-стало"):
        (out / name).mkdir(parents=True, exist_ok=True)
    version.write_text(method)
    if raster_table is not None:
        shutil.copyfile(raster_table, out / "результат" / raster.TABLE)
    if reviewed is not None:
        shutil.copyfile(reviewed, out / "результат" / bleed_guard.TABLE)
    pool = ProcessPoolExecutor(
        WORKERS, mp_context=mp.get_context("forkserver"), initializer=start, initargs=(packages,)
    )
    with pool:
        jobs = [(p, out, packages, color_ink, protected.get(p, ())) for p in paths]
        rows = sorted(pool.map(one, jobs), key=lambda r: -r[1])
    if color_ink:
        with (out / "бледная_краска.csv").open("w", encoding="utf-8-sig", newline="") as file:
            log = csv.writer(file)
            log.writerow(
                ["кадр", "x", "y", "w", "h", "образец_x", "образец_y", "образец_w", "образец_h", "изменено", "действие"]
            )
            for path in paths:
                with (out / ".работа" / f"{path.name}.csv").open(encoding="utf-8", newline="") as part:
                    log.writerows(csv.reader(part))
    with (out / "список.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["место", "кадр", "тяжесть_до", "тяжесть_после", "изменено_пикселей_%"])
        for k, (name, before, after, share) in enumerate(rows, 1):
            writer.writerow([k, name, f"{before:.2f}", f"{after:.2f}", f"{share:.2f}"])
            pair = out / ".работа" / name
            if pair.exists():
                pair.replace(out / "было-стало" / f"{k:03d}_{name}")
    changed = sum(r[3] > 0 for r in rows)
    print(f"{len(rows)} кадров, исправлено {changed}, без правки {len(rows) - changed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("packages", nargs="?", default="")
    parser.add_argument("--reviewed", type=Path, help="Проверенная таблица просвечивание.csv из residual --bleed")
    parser.add_argument(
        "--color-ink", nargs="?", const="edges", choices=METHODS, help="Цветная печать CPU, эксперимент"
    )
    parser.add_argument("--raster", type=Path, help="Таблица контуров растра")
    args = parser.parse_args()
    main(
        args.folder, args.out, args.packages, color_ink=args.color_ink, reviewed=args.reviewed, raster_table=args.raster
    )
