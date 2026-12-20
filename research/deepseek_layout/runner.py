"""Движок прогонов экспериментов поверх DeepSeekClient, RequestCache, tiling и промптов."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any

from research.deepseek_layout.cache import CacheVerdict, RequestCache, request_key
from research.deepseek_layout.client import DEFAULT_MODEL, ChatResponse, DeepSeekClient, DeepSeekError
from research.deepseek_layout.prompts import (
    combined_prompts,
    layout_pixel_grid_prompts,
    layout_prompts,
    ocr_only_prompts,
)
from research.deepseek_layout.schema import LayoutResult, ParseError, evaluate_verdict, parse_layout_response
from research.deepseek_layout.tiling import (
    DEFAULT_GRID_STEP_PX,
    DEFAULT_LAYOUT_TARGET_DPI,
    DEFAULT_MAX_DOWNSCALE,
    DEFAULT_MAX_MODEL_PIXELS,
    DEFAULT_MAX_MODEL_TILE,
    DEFAULT_MIN_TAIL_PX,
    DEFAULT_OVERLAP_MM,
    PAPER_SIZES_MM,
    TILE_OVERLAP,
    DpiTilingPolicy,
    PreparedTile,
    auto_grid_shape,
    load_image,
    merge_tile_regions,
    prepare_tiles,
    prepare_tiles_by_dpi,
    project_box_to_page,
    project_quad_to_page,
    tag_cut_sides,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunConfig:
    """Конфигурация одного экспериментального прогона."""

    name: str
    mode: str  # "layout" | "combined" | "ocr_only"
    tiling_strategy: str  # "1x1" | "per_tile" | "dpi_auto" | "adaptive_pertile" | "multi_tile_*"
    max_model_tile: int = DEFAULT_MAX_MODEL_TILE
    max_downscale: float = DEFAULT_MAX_DOWNSCALE
    max_src_tile_px: int | None = None
    overlap: float = TILE_OVERLAP
    target_dpi: float = DEFAULT_LAYOUT_TARGET_DPI
    max_model_pixels: int = DEFAULT_MAX_MODEL_PIXELS
    overlap_mm: float = DEFAULT_OVERLAP_MM
    min_tail_px: int = DEFAULT_MIN_TAIL_PX
    default_dpi: float | None = None
    with_pixel_grid: bool = False
    grid_step_px: int = DEFAULT_GRID_STEP_PX
    with_quad: bool = False
    quality: int = 85
    grayscale: bool = False
    thinking: bool = False
    model: str = DEFAULT_MODEL
    max_tokens: int = 4096
    regions_first: bool = True
    grid_override: tuple[int, int] | None = None  # если None — динамический подбор по размеру/DPI


def grid_for_image(width: int, height: int, cfg: RunConfig) -> tuple[int, int]:
    """Выбрать сетку ``(ncols, nrows)`` динамически по размеру входного изображения."""
    if cfg.tiling_strategy == "1x1":
        return (1, 1)
    if cfg.grid_override is not None:
        return cfg.grid_override
    return auto_grid_shape(
        width,
        height,
        max_src_tile_px=cfg.max_src_tile_px,
        max_model_tile=cfg.max_model_tile,
        max_downscale=cfg.max_downscale,
    )


def build_payload(
    *,
    model: str,
    system: str,
    user: str,
    tiles: list[PreparedTile],
    thinking: bool,
    max_tokens: int,
    use_json_object: bool,
) -> dict[str, Any]:
    """Собрать тело запроса ``/chat/completions`` для прямого DeepSeek API."""
    content: list[dict[str, Any]] = [{"type": "text", "text": user}]
    for tile in tiles:
        content.append({"type": "image_url", "image_url": {"url": tile.data_url()}})

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ],
        "max_tokens": max_tokens,
        "thinking": {"type": "enabled" if thinking else "disabled"},
    }
    if not thinking:
        # В режиме thinking=disabled фиксируем temperature=0 для воспроизводимости.
        payload["temperature"] = 0
    if use_json_object:
        payload["response_format"] = {"type": "json_object"}
    return payload


def _call_with_cache_and_fallback(
    client: DeepSeekClient,
    cache: RequestCache,
    *,
    item_id: str,
    tag: str,
    model: str,
    system: str,
    user: str,
    tiles: list[PreparedTile],
    thinking: bool,
    max_tokens: int,
    expect_regions: bool,
    expect_ocr: bool,
    coord_width: int = 1000,
    coord_height: int = 1000,
) -> tuple[ChatResponse, LayoutResult | None, str, bool]:
    """Выполнить запрос с кэшем и откатом ``json_object -> none`` при эхе/пустом ответе/сбое разбора."""
    last_resp: ChatResponse | None = None
    last_err = ""
    any_cache_hit = False

    for use_json in (True, False):
        mode_tag = f"{tag}.{'json' if use_json else 'none'}"
        payload = build_payload(
            model=model,
            system=system,
            user=user,
            tiles=tiles,
            thinking=thinking,
            max_tokens=max_tokens,
            use_json_object=use_json,
        )
        key = request_key(payload)
        entry = cache.entry_dir(item_id, mode_tag, key)
        cached = cache.lookup(entry)
        if cached is not None:
            resp = cached.response
            verdict = evaluate_verdict(resp, use_json)
            any_cache_hit = True
        else:
            try:
                resp = client.chat(payload, budget_tag=f"{item_id}:{mode_tag}")
            except DeepSeekError as error:
                cache.record_error(entry, str(error), error.body)
                raise
            verdict = evaluate_verdict(resp, use_json)
            cache.store(
                entry,
                {
                    "item_id": item_id,
                    "tag": mode_tag,
                    "tiles_px": [[t.width, t.height] for t in tiles],
                    "tiles_bytes": [len(t.data) for t in tiles],
                },
                payload,
                resp,
                verdict,
            )

        last_resp = resp
        if verdict is not CacheVerdict.OK:
            last_err = f"verdict={verdict.value}"
            continue
        try:
            parsed = parse_layout_response(
                resp.text,
                expect_regions=expect_regions,
                expect_ocr=expect_ocr,
                coord_width=coord_width,
                coord_height=coord_height,
            )
            return resp, parsed, "", any_cache_hit
        except ParseError as error:
            last_err = str(error)
            continue

    assert last_resp is not None
    return last_resp, None, last_err, any_cache_hit


def run_item(
    item: dict[str, Any],
    dataset_dir: Path,
    cfg: RunConfig,
    client: DeepSeekClient,
    cache: RequestCache,
) -> dict[str, Any]:
    """Прогнать один кадр по конфигурации ``cfg`` и вернуть структурированную запись результата."""
    item_id = str(item["id"])
    img_path = dataset_dir / item["image"]
    image = load_image(img_path)
    pub = str(item.get("publication") or "")
    kind = str(item.get("layout_kind") or "")

    effective_dpi: float | None = None
    src_dpi_resolved: float | None = None
    if cfg.tiling_strategy == "dpi_auto":
        policy = DpiTilingPolicy(
            target_dpi=cfg.target_dpi,
            max_model_pixels=cfg.max_model_pixels,
            max_model_side=cfg.max_model_tile,
            overlap_mm=cfg.overlap_mm,
            min_tail_px=cfg.min_tail_px,
        )
        raw_dpi = item.get("dpi")
        src_dpi_arg = float(raw_dpi) if isinstance(raw_dpi, (int, float)) and raw_dpi >= 72 else None
        page_mm = PAPER_SIZES_MM.get(kind) if src_dpi_arg is None else None
        tiles, plan = prepare_tiles_by_dpi(
            image,
            src_dpi=src_dpi_arg,
            page_size_mm=page_mm,
            default_dpi=cfg.default_dpi,
            policy=policy,
            quality=cfg.quality,
            grayscale=cfg.grayscale,
            with_pixel_grid=cfg.with_pixel_grid,
            grid_step_px=cfg.grid_step_px,
        )
        ncols, nrows = plan.ncols, plan.nrows
        src_dpi_resolved = round(plan.src_dpi, 1)
        effective_dpi = round(plan.effective_dpi, 1)
    else:
        ncols, nrows = grid_for_image(image.width, image.height, cfg)
        tiles = prepare_tiles(
            image,
            ncols=ncols,
            nrows=nrows,
            max_model_tile=cfg.max_model_tile,
            quality=cfg.quality,
            grayscale=cfg.grayscale,
            overlap=cfg.overlap,
        )
    total_jpeg_bytes = sum(len(t.data) for t in tiles)

    expect_regions = cfg.mode in ("layout", "combined")
    expect_ocr = cfg.mode in ("combined", "ocr_only")

    total_prompt_tokens = 0
    total_cache_hit_tokens = 0
    total_completion_tokens = 0
    total_reasoning_tokens = 0
    total_cost_peak = 0.0
    total_latency = 0.0
    n_calls = 0
    cache_hits = 0
    errors: list[str] = []
    finish_reasons: list[str] = []

    if (
        cfg.tiling_strategy in ("per_tile", "adaptive_pertile", "dpi_auto")
        and (len(tiles) > 1 or cfg.with_pixel_grid)
        and cfg.mode == "layout"
    ):
        projected_regions: list[dict[str, Any]] = []
        for tile in tiles:
            if cfg.with_pixel_grid:
                system, user = layout_pixel_grid_prompts(
                    tile_width=tile.width,
                    tile_height=tile.height,
                    grid_step_px=cfg.grid_step_px,
                    with_quad=cfg.with_quad,
                    publication=pub,
                )
                cw, ch = tile.width, tile.height
            else:
                system, user = layout_prompts(
                    publication=pub,
                    layout_kind=kind,
                    ntiles=1,
                    ncols=1,
                    nrows=1,
                    multi_tile_coord_mode="single",
                )
                cw, ch = 1000, 1000
            resp, parsed, err, hit = _call_with_cache_and_fallback(
                client,
                cache,
                item_id=item_id,
                tag=f"{cfg.name}.t{tile.box.index}",
                model=cfg.model,
                system=system,
                user=user,
                tiles=[tile],
                thinking=cfg.thinking,
                max_tokens=cfg.max_tokens,
                expect_regions=True,
                expect_ocr=False,
                coord_width=cw,
                coord_height=ch,
            )
            n_calls += 1
            if hit:
                cache_hits += 1
            total_prompt_tokens += resp.prompt_tokens
            total_cache_hit_tokens += resp.prompt_cache_hit_tokens
            total_completion_tokens += resp.completion_tokens
            total_reasoning_tokens += resp.reasoning_tokens
            total_cost_peak += resp.cost_usd_peak
            total_latency += resp.latency_s
            finish_reasons.append(str(resp.finish_reason))
            if err or parsed is None:
                errors.append(f"t{tile.box.index}:{err}")
                continue
            for reg in parsed.regions:
                local_box = (reg.bbox[0], reg.bbox[1], reg.bbox[2], reg.bbox[3])
                global_box = project_box_to_page(local_box, tile.box, image.width, image.height)
                reg_dict = reg.to_dict()
                reg_dict["bbox"] = list(global_box)
                if reg.quad is not None:
                    reg_dict["quad"] = project_quad_to_page(reg.quad, tile.box, image.width, image.height)
                projected_regions.append(tag_cut_sides(reg_dict, local_box, tile.box, image.width, image.height))

        merged_regions = merge_tile_regions(projected_regions)
        rec_out: dict[str, Any] = {
            "id": item_id,
            "config": cfg.name,
            "ok": not errors,
            "error": "; ".join(errors),
            "grid": [ncols, nrows],
            "ntiles": len(tiles),
            "sent_px": [[t.width, t.height] for t in tiles],
            "tile_src_boxes": [[t.box.left, t.box.top, t.box.right, t.box.bottom] for t in tiles],
            "jpeg_bytes": total_jpeg_bytes,
            "n_calls": n_calls,
            "cache_hits": cache_hits,
            "prompt_tokens": total_prompt_tokens,
            "prompt_cache_hit_tokens": total_cache_hit_tokens,
            "completion_tokens": total_completion_tokens,
            "reasoning_tokens": total_reasoning_tokens,
            "cost_usd_peak": round(total_cost_peak, 6),
            "latency_s": round(total_latency, 3),
            "finish_reasons": finish_reasons,
            "regions": merged_regions,
            "content_markdown": None,
        }
        if src_dpi_resolved is not None:
            rec_out["src_dpi"] = src_dpi_resolved
            rec_out["effective_dpi"] = effective_dpi
        return rec_out

    # Один запрос на весь кадр (1x1 или multi-tile в одном сообщении).
    coord_mode = "single"
    if len(tiles) > 1:
        coord_mode = "multi_tile_indexed" if cfg.tiling_strategy == "multi_tile_indexed" else "multi_tile_global"

    if cfg.mode == "layout":
        system, user = layout_prompts(
            publication=pub,
            layout_kind=kind,
            ntiles=len(tiles),
            ncols=ncols,
            nrows=nrows,
            multi_tile_coord_mode=coord_mode,
        )
    elif cfg.mode == "combined":
        system, user = combined_prompts(
            publication=pub,
            layout_kind=kind,
            ntiles=len(tiles),
            ncols=ncols,
            nrows=nrows,
            regions_first=cfg.regions_first,
            multi_tile_coord_mode=coord_mode,
        )
    else:
        system, user = ocr_only_prompts(
            publication=pub,
            ntiles=len(tiles),
            ncols=ncols,
            nrows=nrows,
        )

    resp, parsed, err, hit = _call_with_cache_and_fallback(
        client,
        cache,
        item_id=item_id,
        tag=cfg.name,
        model=cfg.model,
        system=system,
        user=user,
        tiles=tiles,
        thinking=cfg.thinking,
        max_tokens=cfg.max_tokens,
        expect_regions=expect_regions,
        expect_ocr=expect_ocr,
    )

    regions_out: list[dict[str, Any]] = []
    if parsed is not None:
        if coord_mode == "multi_tile_indexed" and len(tiles) > 1:
            projected: list[dict[str, Any]] = []
            for reg in parsed.regions:
                t_idx = reg.tile_index if reg.tile_index is not None and 0 <= reg.tile_index < len(tiles) else 0
                tbox = tiles[t_idx].box
                local_box = (reg.bbox[0], reg.bbox[1], reg.bbox[2], reg.bbox[3])
                global_box = project_box_to_page(local_box, tbox, image.width, image.height)
                reg_dict = reg.to_dict()
                reg_dict["bbox"] = list(global_box)
                projected.append(tag_cut_sides(reg_dict, local_box, tbox, image.width, image.height))
            regions_out = merge_tile_regions(projected)
        else:
            regions_out = [r.to_dict() for r in parsed.regions]

    return {
        "id": item_id,
        "config": cfg.name,
        "ok": parsed is not None and not err,
        "error": err,
        "grid": [ncols, nrows],
        "ntiles": len(tiles),
        "sent_px": [[t.width, t.height] for t in tiles],
        "jpeg_bytes": total_jpeg_bytes,
        "n_calls": 1,
        "cache_hits": 1 if hit else 0,
        "prompt_tokens": resp.prompt_tokens,
        "prompt_cache_hit_tokens": resp.prompt_cache_hit_tokens,
        "completion_tokens": resp.completion_tokens,
        "reasoning_tokens": resp.reasoning_tokens,
        "cost_usd_peak": round(resp.cost_usd_peak, 6),
        "latency_s": round(resp.latency_s, 3),
        "finish_reasons": [str(resp.finish_reason)],
        "regions": regions_out,
        "content_markdown": parsed.content_markdown if parsed is not None else None,
    }


def run_batch(
    items: list[dict[str, Any]],
    dataset_dir: Path,
    cfg: RunConfig,
    client: DeepSeekClient,
    cache: RequestCache,
    jobs: int = 4,
) -> list[dict[str, Any]]:
    """Выполнить прогон конфигурации ``cfg`` на списке кадров в пуле потоков."""

    def _one(item: dict[str, Any]) -> dict[str, Any]:
        return run_item(item, dataset_dir, cfg, client, cache)

    if jobs <= 1:
        return [_one(it) for it in items]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(_one, items))
