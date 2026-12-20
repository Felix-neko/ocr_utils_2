"""Подготовка кадрированного датасета (~50 изображений МТС и ЭГ) для research/deepseek_layout.

Умеет:
1. Извлекать встроенные JPEG-превью из Fujifilm .RAF через ``exiftool -b -PreviewImage`` с учётом EXIF-ориентации.
2. Строить контактные листы кандидатов с координатной сеткой 0..1000 (в scratch-каталоге) для визуального отбора
   и снятия рамок кадрирования (удаления области стола вокруг страниц/разворотов).
3. Применять ``dataset/crops.json`` -> ``dataset/images/<id>.jpg`` + ``dataset/manifest.json`` и строить
   контрольные контактные листы после кадрирования.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import subprocess
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

DATASET_DIR = Path(__file__).resolve().parent / "dataset"
IMAGES_DIR = DATASET_DIR / "images"
CROPS_FILE = DATASET_DIR / "crops.json"
MANIFEST_FILE = DATASET_DIR / "manifest.json"

MTS_PACK6 = Path(
    "/mnt/dump3/yandex_disk_linux_baby_zergling/Общее/Фотки/МТС/в работе/пак-6 от Лены (1989-1993) (450 DPI)/МТС"  # noqa: RUF001
)
EG_ROOT = Path("/mnt/dump3/yandex_disk_linux_baby_zergling/Общее/Фотки/ЭГ/в работе")

# 10 конкретных примеров из постановки задачи пользователя (МТС) + 1 пример ЭГ.
USER_MTS_EXAMPLES: list[tuple[str, str]] = [
    ("mts_01_img0970", "1990/02/IMG_0970.jpg"),
    ("mts_02_img0965", "1990/02/IMG_0965.jpg"),
    ("mts_03_img1099", "1990/03 есть фотографии по страницам/IMG_1099.jpg"),
    ("mts_04_img1101", "1990/03 есть фотографии по страницам/IMG_1101.jpg"),
    ("mts_05_img1104", "1990/03 есть фотографии по страницам/IMG_1104.jpg"),
    ("mts_06_img0537", "1991/01 есть фотографии по страницам/IMG_0537.jpg"),
    ("mts_07_img0547", "1991/01 есть фотографии по страницам/IMG_0547.jpg"),
    ("mts_08_img0620", "1991/01 есть фотографии по страницам/IMG_0620.jpg"),
    ("mts_09_img0677", "1991/02/IMG_0677.jpg"),
    ("mts_10_img0878", "1991/07 есть фотографии по страницам/IMG_0878.jpg"),
]


def load_source_image(path: Path) -> tuple[Image.Image, int | None]:
    """Загрузить JPEG или встроенное превью .RAF с учётом EXIF-ориентации; вернуть (RGB Image, dpi | None)."""
    suffix = path.suffix.lower()
    if suffix == ".raf":
        raw_bytes = subprocess.check_output(["exiftool", "-b", "-PreviewImage", str(path)])
        if not raw_bytes:
            raise RuntimeError(f"PreviewImage не найдено в {path}")
        img = Image.open(io.BytesIO(raw_bytes))
        img = ImageOps.exif_transpose(img)
        img.load()
        return img.convert("RGB"), None

    img = Image.open(path)
    dpi_tag = img.info.get("dpi")
    dpi: int | None = None
    if dpi_tag:
        try:
            val = round(float(dpi_tag[0]))
            if val >= 72:
                dpi = val
        except (TypeError, ValueError):
            dpi = None
    img = ImageOps.exif_transpose(img)
    img.load()
    return img.convert("RGB"), dpi


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def draw_grid_tile(
    img: Image.Image,
    label: str,
    cell_w: int,
    cell_h: int,
    with_grid: bool = True,
) -> Image.Image:
    """Уменьшить кадр в ячейку (cell_w x cell_h) с шапкой и (опционально) сеткой координат 0..1000."""
    header_h = 34
    pad = 22 if with_grid else 8
    avail_w = cell_w - 2 * pad
    avail_h = cell_h - header_h - 2 * pad

    scale = min(avail_w / img.width, avail_h / img.height)
    new_w = max(1, round(img.width * scale))
    new_h = max(1, round(img.height * scale))
    thumb = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (cell_w, cell_h), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(16)
    small_font = _load_font(12)

    draw.rectangle([0, 0, cell_w - 1, header_h - 1], fill=(35, 35, 45))
    draw.text((8, 7), f"{label} ({img.width}x{img.height})", fill=(255, 255, 255), font=font)

    ox = pad + (avail_w - new_w) // 2
    oy = header_h + pad + (avail_h - new_h) // 2
    canvas.paste(thumb, (ox, oy))
    draw.rectangle([ox, oy, ox + new_w - 1, oy + new_h - 1], outline=(0, 0, 0), width=1)

    if with_grid:
        for tick in range(100, 1000, 100):
            gx = ox + round(new_w * tick / 1000)
            gy = oy + round(new_h * tick / 1000)
            color = (220, 40, 40) if tick in (500,) else (0, 140, 220)
            draw.line([(gx, oy), (gx, oy + new_h)], fill=color, width=1)
            draw.line([(ox, gy), (ox + new_w, gy)], fill=color, width=1)
            draw.text((gx - 10, oy - 14), str(tick), fill=(180, 0, 0), font=small_font)
            draw.text((ox - 22, gy - 6), str(tick), fill=(180, 0, 0), font=small_font)
    return canvas


def build_contact_sheets(
    items: list[tuple[str, Path]],
    out_dir: Path,
    prefix: str,
    cols: int = 2,
    rows: int = 3,
    cell_w: int = 700,
    cell_h: int = 580,
    with_grid: bool = True,
) -> list[Path]:
    """Собрать контактные листы из списка (label, path)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    per_sheet = cols * rows
    sheets: list[Path] = []

    def _load_one(item: tuple[str, Path]) -> tuple[str, Image.Image]:
        label, path = item
        img, _ = load_source_image(path)
        return label, img

    for sheet_idx in range(0, len(items), per_sheet):
        chunk = items[sheet_idx : sheet_idx + per_sheet]
        with ThreadPoolExecutor(max_workers=6) as pool:
            loaded = list(pool.map(_load_one, chunk))
        sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (230, 230, 230))
        for i, (label, img) in enumerate(loaded):
            r, c = divmod(i, cols)
            tile = draw_grid_tile(img, label, cell_w, cell_h, with_grid=with_grid)
            sheet.paste(tile, (c * cell_w, r * cell_h))
        out_path = out_dir / f"{prefix}_{sheet_idx // per_sheet + 1:02d}.jpg"
        sheet.save(out_path, format="JPEG", quality=88)
        sheets.append(out_path)
    return sheets


def collect_mts_extra_candidates() -> list[tuple[str, Path]]:
    """Собрать ~36 разнообразных кандидатов МТС из пака-6 (таблицы, графики, фото, реклама, чистый текст)."""
    specs: list[tuple[str, list[int]]] = [
        ("1990/01", [0, 8, 18, 28, 40, 52]),
        ("1990/05", [2, 14, 26, 38, 50]),
        ("1990/10 есть фотографии по страницам", [10, 22, 35, 50, 68, 82]),
        ("1990/11 есть фотографии по страницам", [5, 20, 42, 65, 88]),
        ("1991/01 есть фотографии по страницам", [4, 16, 30, 46, 62]),
        ("1991/04 есть фотографии по страницам", [6, 24, 48, 70]),
        ("1991/07 есть фотографии по страницам", [8, 25, 45, 65]),
    ]
    existing = {rel for _, rel in USER_MTS_EXAMPLES}
    result: list[tuple[str, Path]] = []
    idx = 1
    for rel_dir, indices in specs:
        folder = MTS_PACK6 / rel_dir
        if not folder.is_dir():
            continue
        files = sorted(folder.glob("*.jpg"))
        for pos in indices:
            if pos < len(files):
                p = files[pos]
                rel = p.relative_to(MTS_PACK6).as_posix()
                if rel in existing:
                    continue
                existing.add(rel)
                short_issue = rel_dir.split()[0].replace("/", "_")
                result.append((f"mc{idx:02d}_{short_issue}_{p.stem}", p))
                idx += 1
    return result


def collect_eg_candidates() -> list[tuple[str, Path]]:
    """Собрать ~36 кандидатов ЭГ (одиночные полосы + развороты из разных годов)."""
    specs: list[tuple[str, list[int]]] = [
        ("1990/01-03 по возможности перефотать некоторые полосы", [0, 7, 15, 28, 45, 70, 95, 130, 170, 210, 250, 290]),
        ("1990/04-06 1 - нужны доработки", [5, 25, 55, 90]),
        ("1987/01-03 (Химки) н9с11-14 дофотать в Историчке н12с12 просто дофотать", [10, 50, 110, 180, 250]),  # noqa: RUF001
        ("1985/01-03 (Химки)", [5, 25, 55, 85, 115, 145]),
        ("1982/01-03 (Химки) сборный", [5, 35, 75, 120]),
        ("1975/01-06 готово", [5, 30, 70, 110]),
    ]
    result: list[tuple[str, Path]] = []
    idx = 1
    for rel_dir, indices in specs:
        folder = EG_ROOT / rel_dir
        if not folder.is_dir():
            continue
        files = sorted(folder.glob("*.RAF"))
        # Явно гарантируем DSCF0008.RAF в 1990/01-03
        short_yr = rel_dir.split("/")[0]
        seen: set[Path] = set()
        if rel_dir.startswith("1990/01-03"):
            p8 = folder / "DSCF0008.RAF"
            if p8.is_file():
                seen.add(p8)
                result.append((f"eg{idx:02d}_{short_yr}_{p8.stem}", p8))
                idx += 1
        for pos in indices:
            if pos < len(files) and files[pos] not in seen:
                p = files[pos]
                seen.add(p)
                result.append((f"eg{idx:02d}_{short_yr}_{p.stem}", p))
                idx += 1
    return result


def apply_crops(crops_path: Path = CROPS_FILE, verify_dir: Path | None = None) -> None:
    """Применить crops.json -> dataset/images/*.jpg и dataset/manifest.json."""
    entries: list[dict[str, Any]] = json.loads(crops_path.read_text(encoding="utf-8"))
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    out_items: list[tuple[str, Path]] = []

    for entry in entries:
        item_id = str(entry["id"])
        src_path = Path(entry["source"])
        crop_norm = entry["crop_norm"]  # [x0, y0, x1, y1] in 0..1000
        img, dpi = load_source_image(src_path)
        w, h = img.size
        x0 = max(0, min(w - 1, round(w * crop_norm[0] / 1000)))
        y0 = max(0, min(h - 1, round(h * crop_norm[1] / 1000)))
        x1 = max(x0 + 1, min(w, round(w * crop_norm[2] / 1000)))
        y1 = max(y0 + 1, min(h, round(h * crop_norm[3] / 1000)))
        cropped = img.crop((x0, y0, x1, y1))

        out_path = IMAGES_DIR / f"{item_id}.jpg"
        save_kwargs: dict[str, Any] = {"format": "JPEG", "quality": 92, "optimize": True}
        if dpi is not None:
            save_kwargs["dpi"] = (dpi, dpi)
        cropped.save(out_path, **save_kwargs)

        manifest.append(
            {
                "id": item_id,
                "image": f"images/{item_id}.jpg",
                "source": str(src_path),
                "publication": entry["publication"],
                "layout_kind": entry["layout_kind"],
                "tags": entry.get("tags", []),
                "pilot": bool(entry.get("pilot", False)),
                "user_example": bool(entry.get("user_example", False)),
                "src_size": [w, h],
                "crop_norm": crop_norm,
                "crop_px": [x0, y0, x1, y1],
                "width": cropped.width,
                "height": cropped.height,
                "dpi": dpi,
                "notes": entry.get("notes", ""),
            }
        )
        out_items.append((f"{item_id} [{entry['layout_kind']}]", out_path))

    MANIFEST_FILE.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Сохранено {len(manifest)} кадрированных изображений в {IMAGES_DIR} и {MANIFEST_FILE}")

    if verify_dir is not None:
        sheets = build_contact_sheets(
            out_items,
            verify_dir,
            prefix="cropped_verify",
            cols=3,
            rows=3,
            cell_w=640,
            cell_h=560,
            with_grid=True,
        )
        print("Контрольные листы:", [str(s) for s in sheets])


def main() -> None:
    parser = argparse.ArgumentParser(description="Сборка и кадрирование датасета research/deepseek_layout")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cand = sub.add_parser("candidates", help="Сгенерировать контактные листы кандидатов (сетка 0..1000)")
    p_cand.add_argument("--out-dir", type=Path, required=True)
    p_cand.add_argument("--group", choices=("user", "mts", "eg", "all"), default="all")

    p_crop = sub.add_parser("crop", help="Применить dataset/crops.json и собрать manifest.json")
    p_crop.add_argument("--crops", type=Path, default=CROPS_FILE)
    p_crop.add_argument("--verify-dir", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "candidates":
        manifest_out: dict[str, list[dict[str, str]]] = {}
        if args.group in ("user", "all"):
            items = [(label, MTS_PACK6 / rel) for label, rel in USER_MTS_EXAMPLES]
            sheets = build_contact_sheets(items, args.out_dir, "user_mts", cols=2, rows=2, cell_w=820, cell_h=680)
            manifest_out["user_mts"] = [{"id": label, "path": str(p)} for label, p in items]
            print("user_mts:", [str(s) for s in sheets])
        if args.group in ("mts", "all"):
            items = collect_mts_extra_candidates()
            sheets = build_contact_sheets(items, args.out_dir, "cand_mts", cols=3, rows=3, cell_w=680, cell_h=560)
            manifest_out["cand_mts"] = [{"id": label, "path": str(p)} for label, p in items]
            print("cand_mts:", [str(s) for s in sheets])
        if args.group in ("eg", "all"):
            items = collect_eg_candidates()
            sheets = build_contact_sheets(items, args.out_dir, "cand_eg", cols=3, rows=3, cell_w=680, cell_h=560)
            manifest_out["cand_eg"] = [{"id": label, "path": str(p)} for label, p in items]
            print("cand_eg:", [str(s) for s in sheets])
        (args.out_dir / "candidates_index.json").write_text(
            json.dumps(manifest_out, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    elif args.cmd == "crop":
        apply_crops(args.crops, args.verify_dir)


if __name__ == "__main__":
    main()
