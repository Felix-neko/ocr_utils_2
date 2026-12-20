"""Юнит-тесты чистой логики исследовательского стенда research/deepseek_layout."""

from __future__ import annotations

from PIL import Image
import pytest
from research.deepseek_layout.bbox_precision_exp import eval_wordart_precision
from research.deepseek_layout.cache import request_key, strip_images
from research.deepseek_layout.evaluate import evaluate_predictions, ocr_text_agreement
from research.deepseek_layout.overlay_frame import LegendEntry, SampleStyle, framed, on_paper, side_by_side
from research.deepseek_layout.prompts import (
    combined_prompts,
    layout_pixel_grid_prompts,
    layout_prompts,
    ocr_only_prompts,
)
from research.deepseek_layout.runner import RunConfig, grid_for_image
from research.deepseek_layout.schema import ParseError, RegionType, parse_layout_response
from research.deepseek_layout.tiling import (
    PAPER_SIZES_MM,
    DpiTilingPolicy,
    TileBox,
    auto_grid_shape,
    box_iou,
    draw_pixel_grid,
    make_grid,
    merge_tile_regions,
    plan_dpi_grid,
    prepare_tiles,
    prepare_tiles_by_dpi,
    project_box_to_page,
    resolve_src_dpi,
    tag_cut_sides,
)


def test_project_box_to_page_2x2() -> None:
    boxes = make_grid(2000, 3000, ncols=2, nrows=2, overlap=0.0)
    # boxes[3] = col 1, row 1 -> [1000, 1500, 2000, 3000]
    t = boxes[3]
    assert (t.left, t.top, t.right, t.bottom) == (1000, 1500, 2000, 3000)
    proj = project_box_to_page((0, 0, 500, 500), t, page_w=2000, page_h=3000)
    assert proj == (500, 500, 750, 750)


def test_merge_tile_regions_strips_cut_edges() -> None:
    # Фото разрезано горизонтальным стыком между верхним и нижним тайлом.
    top_tile = TileBox(index=0, col=0, row=0, left=0, top=0, right=1000, bottom=540)
    bot_tile = TileBox(index=1, col=0, row=1, left=0, top=460, right=1000, bottom=1000)

    r1 = tag_cut_sides(
        {
            "type": "photo",
            "bbox": [100, 300, 900, 540],
            "usable_as_support": True,
            "crisp_edges": ["top", "right", "bottom", "left"],
        },
        local_bbox=(100, 555, 900, 1000),  # касается bottom-разреза top_tile
        tile_box=top_tile,
        page_w=1000,
        page_h=1000,
    )
    r2 = tag_cut_sides(
        {
            "type": "photo",
            "bbox": [100, 460, 900, 750],
            "usable_as_support": True,
            "crisp_edges": ["top", "right", "bottom", "left"],
        },
        local_bbox=(100, 0, 900, 537),  # касается top-разреза bot_tile
        tile_box=bot_tile,
        page_w=1000,
        page_h=1000,
    )
    merged = merge_tile_regions([r1, r2], iou_threshold=0.1)
    assert len(merged) == 1
    assert merged[0]["bbox"] == [100, 300, 900, 750]
    assert merged[0]["crisp_edges"] == ["top", "right", "bottom", "left"]


def test_parse_layout_response_repairs_escapes_and_enforces_invariants() -> None:
    raw = (
        '```json\n{\n  "page_orientation_ok": true,\n  "regions": [\n'
        '    {"type": "word_art", "bbox": [100, 200, 400, 300], "subtype": "slanted", '
        '"usable_as_support": true, "crisp_edges": ["top"], "text_snippet": "Тест \\(1\\)"},\n'
        '    {"type": "photo", "bbox": [0.1, 0.5, 0.9, 0.9], "crisp_edges": ["top", "left", "invalid"]},\n'
        '    {"type": "unknown_cls", "bbox": [10, 10, 50, 50]}\n'
        "  ]\n}\n```"
    )
    parsed = parse_layout_response(raw)
    assert parsed.repaired_escapes == 2
    assert parsed.dropped_regions == 1
    assert len(parsed.regions) == 2

    wa = parsed.regions[0]
    assert wa.type is RegionType.WORD_ART
    assert wa.usable_as_support is False
    assert wa.crisp_edges == []

    ph = parsed.regions[1]
    assert ph.type is RegionType.PHOTO
    assert ph.bbox == [100, 500, 900, 900]
    assert ph.crisp_edges == ["top", "left"]
    assert ph.usable_as_support is True


def test_parse_layout_response_missing_regions_raises() -> None:
    with pytest.raises(ParseError):
        parse_layout_response('{"ok": true}')


def test_cache_request_key_stable_and_strips_images() -> None:
    p1 = {
        "model": "deepseek-flash",
        "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}]}
        ],
    }
    p2 = {
        "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}]}
        ],
        "model": "deepseek-flash",
    }
    assert request_key(p1) == request_key(p2)
    stripped, digests = strip_images(p1)
    assert len(digests) == 1
    assert digests[0].startswith("sha256:")
    assert "base64" not in str(stripped)


def test_prompts_render_cleanly() -> None:
    for mode in ("single", "multi_tile_global", "multi_tile_indexed"):
        s, u = layout_prompts(
            publication="MTS", layout_kind="mts_page", ntiles=2, ncols=1, nrows=2, multi_tile_coord_mode=mode
        )
        assert "word_art" in s
        assert len(u) > 20
    s2, u2 = combined_prompts(
        publication="EG", layout_kind="eg_spread", ntiles=4, ncols=2, nrows=2, regions_first=False
    )
    assert "content_markdown" in s2
    assert "regions" in u2
    s3, u3 = ocr_only_prompts(publication="MTS", ntiles=2, ncols=1, nrows=2)
    assert "content_markdown" in s3
    assert "Transcribe" in u3


def test_evaluate_predictions_and_ocr_agreement() -> None:
    gt = {
        "p1": {
            "regions": [
                {"type": "word_art", "bbox": [100, 100, 300, 200], "label": "slanted"},
                {"type": "photo", "bbox": [100, 500, 500, 900], "crisp_edges": ["top", "right", "bottom", "left"]},
                {"type": "text_block", "bbox": [550, 100, 950, 900]},
            ]
        }
    }
    preds = {
        "p1": [
            {"type": "word_art", "bbox": [95, 95, 310, 210]},
            {"type": "photo", "bbox": [105, 505, 495, 895], "crisp_edges": ["top", "right", "bottom", "left"]},
        ]
    }
    ev = evaluate_predictions(preds, gt)
    assert ev["hazard_recall"] == 1.0
    assert ev["text_fp_block_rate"] == 0.0
    assert ev["objects_recall_iou50"] == 1.0
    assert ev["crisp_binary_acc"] == 1.0
    assert ev["crisp_edge_f1"] == 1.0
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0

    ag = ocr_text_agreement("Привет мир экономика план", "Привет мир экономика план")
    assert ag["drift"] == 0.0
    assert ag["trigram_jaccard"] == 1.0


def test_overlay_frame_on_paper_and_padding() -> None:
    assert on_paper((0, 0, 255), 0.0) == (255, 255, 255)
    assert on_paper((0, 0, 255), 1.0) == (0, 0, 255)
    assert on_paper((0, 0, 255), 0.5) == (128, 128, 255)

    canvas = Image.new("RGB", (600, 400), (10, 20, 30))
    legend = [
        LegendEntry("текстовый блок", (40, 170, 40), alpha=0.15, style=SampleStyle.BOX),
        LegendEntry("чёткая грань", (0, 150, 0), alpha=0.88, style=SampleStyle.THICK_LINE),
    ]
    out = framed(canvas, header=["Тестовая полоса"], legend=legend, legend_title="Легенда:")
    assert out.width == 600
    assert out.height > 400
    # Верхняя и нижняя полосы (шапка и легенда) белые — холст не перекрыт.
    assert out.getpixel((599, 0)) == (255, 255, 255)
    assert out.getpixel((599, out.height - 1)) == (255, 255, 255)

    tall = Image.new("RGB", (200, 300), (50, 50, 50))
    short = Image.new("RGB", (200, 150), (80, 80, 80))
    pair = side_by_side([tall, short], gap=10, header=["Было | Стало"], legend=legend)
    assert pair.width == 410
    assert pair.height > 300


@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [
        (1200, 1600, (1, 1)),  # малый кадр — 1 тайл
        (2000, 2800, (1, 1)),  # книжная страница <= 3200 px
        (2278, 3415, (1, 2)),  # полоса МТС (портрет)
        (2700, 4100, (1, 2)),  # полоса ЭГ (портрет)
        (3600, 2400, (2, 1)),  # полоса, повёрнутая на 90° (альбом)
        (4050, 2800, (2, 1)),  # превью разворота ЭГ (2 полосы рядом)
        (4600, 3700, (2, 2)),  # разворот МТС
        (6240, 4160, (2, 2)),  # полный кадр RAF 26 МП
        (6444, 5336, (3, 2)),  # склеенный разворот 600 DPI
    ],
)
def test_auto_grid_shape_by_image_size(width: int, height: int, expected: tuple[int, int]) -> None:
    assert auto_grid_shape(width, height) == expected
    cfg = RunConfig(name="auto", mode="layout", tiling_strategy="per_tile")
    assert grid_for_image(width, height, cfg) == expected


def test_auto_grid_shape_overrides_and_prepare_tiles() -> None:
    # Явный max_src_tile_px (например, вычисленный из мм × DPI) перекрывает max_downscale.
    assert auto_grid_shape(4050, 2800, max_src_tile_px=2500) == (2, 2)
    # Масштабирование с max_downscale и max_model_tile.
    assert auto_grid_shape(3000, 3000, max_model_tile=1600, max_downscale=1.5) == (2, 2)
    # 1x1 и grid_override в RunConfig работают как явные переопределения.
    assert grid_for_image(6000, 6000, RunConfig(name="single", mode="layout", tiling_strategy="1x1")) == (1, 1)
    assert grid_for_image(
        2000, 2000, RunConfig(name="ovr", mode="layout", tiling_strategy="per_tile", grid_override=(2, 3))
    ) == (2, 3)

    # prepare_tiles без явных ncols/nrows сам подбирает сетку по размеру входного изображения.
    img = Image.new("RGB", (2400, 3600), (240, 240, 240))
    tiles = prepare_tiles(img, max_model_tile=1600)
    assert len(tiles) == 2
    assert [(t.box.col, t.box.row) for t in tiles] == [(0, 0), (0, 1)]
    assert max(tiles[0].width, tiles[0].height) == 1600

    with pytest.raises(ValueError, match="Размеры изображения"):
        auto_grid_shape(0, 1000)
    with pytest.raises(ValueError, match="max_src_tile_px"):
        auto_grid_shape(1000, 1000, max_src_tile_px=0)


def test_eval_wordart_precision_polygon_quad() -> None:
    quad = [[100, 300], [300, 200], [340, 260], [140, 360]]
    gt = {
        "mts_01_img0970_R": {
            "word_art": [{"quad": quad, "bbox": [100, 200, 340, 360], "label": "slanted"}],
            "honest_text": [{"bbox": [500, 100, 900, 900], "label": "col"}],
        }
    }
    exact_pred = {"mts_01_img0970_R": [{"type": "word_art", "quad": quad, "bbox": [100, 200, 340, 360]}]}
    ev_exact = eval_wordart_precision(exact_pred, gt)
    assert ev_exact["mean_iou"] == 1.0
    assert ev_exact["mean_cov"] == 1.0
    assert ev_exact["mean_fp_area"] == 0.0

    # Осевой bbox вокруг наклонного полигона покрывает 100% площади, но имеет заметно меньший полигональный IoU.
    box_only_pred = {"mts_01_img0970_R": [{"type": "word_art", "bbox": [100, 200, 340, 360]}]}
    ev_box = eval_wordart_precision(box_only_pred, gt)
    assert ev_box["mean_cov"] == 1.0
    assert 0.35 < ev_box["mean_iou"] < 0.70


def test_resolve_src_dpi_and_dpi_tiling_preserves_aspect() -> None:
    # 1. Расчёт DPI по формату A3 (297x420 мм) без EXIF.
    eg_img = Image.new("RGB", (2720, 4080), (245, 245, 245))
    dpi_a3 = resolve_src_dpi(eg_img, page_size_mm=PAPER_SIZES_MM["a3"])
    assert 230.0 <= dpi_a3 <= 250.0

    # 2. EXIF DPI работает автоматически.
    mts_img = Image.new("RGB", (2350, 3550), (245, 245, 245))
    mts_img.info["dpi"] = (434, 434)
    assert resolve_src_dpi(mts_img) == 434.0

    # 3. Без EXIF и без явных параметров — ошибка, никаких молчаливых догадок.
    with pytest.raises(ValueError, match="исходный DPI"):
        resolve_src_dpi(eg_img)

    # 4. Проверка переменного размера хвоста, строгого сохранения пропорций и отсутствия апскейла.
    pol = DpiTilingPolicy(target_dpi=150.0)
    tiles, plan = prepare_tiles_by_dpi(eg_img, page_size_mm=PAPER_SIZES_MM["a3"], policy=pol, with_pixel_grid=True)
    assert len(tiles) >= 2
    assert plan.effective_dpi == pytest.approx(150.0, abs=0.5)
    for t in tiles:
        src_ar = t.box.width / t.box.height
        sent_ar = t.width / t.height
        assert abs(sent_ar - src_ar) / src_ar < 0.01, "соотношение сторон тайла искажено"
    # Последний тайл может быть меньше первого по X или Y.
    widths = {t.width for t in tiles}
    heights = {t.height for t in tiles}
    assert len(widths) > 1 or len(heights) > 1

    # 5. При низком исходном DPI (меньше target_dpi) нет апскейла (scale == 1.0).
    low_plan = plan_dpi_grid(4060, 2795, src_dpi=172.0, policy=DpiTilingPolicy(target_dpi=200.0))
    assert low_plan.scale == 1.0
    assert low_plan.effective_dpi == 172.0

    # 6. Пиксельная сетка 100 px не меняет размер тайла, а парсер пиксельных координат нормализует к 0..1000.
    grid_img = draw_pixel_grid(Image.new("RGB", (1032, 1588), (250, 250, 250)), step_px=100)
    assert grid_img.size == (1032, 1588)
    raw = (
        '{"page_orientation_ok": true, "regions": ['
        '{"type": "word_art", "bbox": [103, 794, 516, 1588], '
        '"quad": [[103, 794], [516, 794], [516, 1588], [103, 1588]]}]}'
    )
    parsed = parse_layout_response(raw, coord_width=1032, coord_height=1588)
    assert parsed.regions[0].bbox == [100, 500, 500, 1000]
    assert parsed.regions[0].quad == [[100, 500], [500, 500], [500, 1000], [100, 1000]]

    # 7. Двуязычный рендер промптов (EN и RU).
    s_en, u_en = layout_pixel_grid_prompts(tile_width=1032, tile_height=1588, lang="en")
    s_ru, u_ru = layout_pixel_grid_prompts(tile_width=1032, tile_height=1588, lang="ru")
    assert "1032" in s_en
    assert "1588" in u_en
    assert "1032" in s_ru
    assert "1588" in u_ru
    assert "ПИКСЕЛЬНАЯ" in s_ru
