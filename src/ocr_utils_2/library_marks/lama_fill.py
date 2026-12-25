"""Закрас маски сетью LaMa. Запускается отдельным процессом в окружении, где есть torch.

``python lama_fill.py JOBS.json`` — список ``{"image": a.npy, "mask": m.npy, "out": b.npy}`` (BGR uint8 и bool).
Файл самодостаточный: torch не входит в зависимости проекта, поэтому скрипт работает и в чужом окружении.

Правила заливки (замеры — ``research/library_marks`` и стенд ``lama_params`` прежнего проекта):

- кусок закрашивается тесным окном вокруг него, а не по всему кадру;
- окно уменьшается по **толщине** дыры, а не по рамке: тонкие куски идут в полном разрешении;
- шов уходит внутрь маски, пиксели вне неё не меняются совсем.
"""

from __future__ import annotations

from importlib import import_module
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

# Куски ближе этого, px, закрашиваются одним окном: иначе сеть продолжает соседнюю букву штампа внутрь дыры.
GROUP_GAP = 30
# Поле контекста вокруг группы, px, и предел стороны окна (память видеокарты).
CONTEXT = 96
MAX_WINDOW = 2048
# Предел толщины дыры в масштабе сети, px: толще — серое облако в середине.
MAX_HOLE = 300
# Растушёвка шва внутрь маски, px; меньше припуска маски вокруг краски.
FEATHER = 3


def _net(model: Any, torch: Any, window: Any, hole: Any) -> Any:
    height, width = window.shape[:2]
    pad = ((0, -height % 8), (0, -width % 8))
    picture = np.pad(window, (*pad, (0, 0)), "symmetric")[..., ::-1].copy()
    mask = np.pad(hole, pad, "symmetric").astype(np.float32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.inference_mode():
        x = torch.from_numpy(picture).permute(2, 0, 1)[None].float().to(device) / 255
        out = model(x, torch.from_numpy(mask)[None, None].to(device))
    rgb = (out[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
    return rgb[:height, :width, ::-1]


def fill(model: Any, torch: Any, image: Any, mask: Any) -> Any:
    """Закрашивает маску группами кусков; пиксели вне маски остаются исходными."""
    out = image.copy()
    height, width = mask.shape
    size = 2 * GROUP_GAP + 1
    count, labels = cv2.connectedComponents(cv2.dilate(mask.astype(np.uint8), np.ones((size, size), np.uint8)))
    for label in range(1, count):
        ys, xs = np.where(mask & (labels == label))
        if not len(ys):
            continue
        y0, y1 = max(0, int(ys.min()) - CONTEXT), min(height, int(ys.max()) + CONTEXT + 1)
        x0, x1 = max(0, int(xs.min()) - CONTEXT), min(width, int(xs.max()) + CONTEXT + 1)
        window = out[y0:y1, x0:x1]
        hole = (mask & (labels == label))[y0:y1, x0:x1].astype(np.uint8)
        framed = cv2.copyMakeBorder(hole, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        thickness = 2 * float(cv2.distanceTransform(framed, cv2.DIST_L2, 5).max())
        scale = min(1.0, MAX_HOLE / max(thickness, 1.0), MAX_WINDOW / max(window.shape[:2]))
        if scale < 1:
            small = cv2.resize(window, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            dims = (small.shape[1], small.shape[0])
            small_hole = cv2.resize(hole.astype(np.float32), dims, interpolation=cv2.INTER_AREA) > 0
            painted = _net(model, torch, small, small_hole)
            painted = cv2.resize(painted, (window.shape[1], window.shape[0]), interpolation=cv2.INTER_CUBIC)
        else:
            painted = _net(model, torch, window, hole)
        alpha = np.clip(cv2.distanceTransform(hole, cv2.DIST_L2, 5) / FEATHER, 0, 1)[..., None]
        out[y0:y1, x0:x1] = np.round(alpha * painted + (1 - alpha) * window).astype(np.uint8)
    return out


def main(jobs_json: Path, weights: Path) -> None:
    """Закрашивает все задания списка."""
    torch: Any = import_module("torch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.jit.load(str(weights), map_location=device).eval()
    for job in json.loads(jobs_json.read_text(encoding="utf-8")):
        np.save(job["out"], fill(model, torch, np.load(job["image"]), np.load(job["mask"])))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
