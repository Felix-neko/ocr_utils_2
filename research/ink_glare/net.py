"""Небольшая сеть «краска с бликом → чистая краска», обученная на синтетическом блике.

Запуск в окружении с torch (зависимостью проекта он не является):
    uv run python net.py prepare        # окружение проекта
    python net.py train МИНУТЫ
    python net.py apply КАДР.png ВЫХОД.png
Вход и выход — глубина краски ``1 − I/бумага``; итог используется только внутри зоны блика и только темнит.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ink_glare.detect import TILE, glare_tiles, ink_depth, picture_mask, sheet_mask

ROOT = Path("/mnt/hotstore/scan_processing/ink_glare")
CROP = 192


def clean_blocks(path: Path) -> list[Any]:
    """Куски 384×384 чистого текста и линий: ни одной плитки с бликом."""
    cv2.setNumThreads(1)
    image = cv2.imread(str(path))
    depth, paper = ink_depth(image)
    sheet = sheet_mask(image, paper) & ~picture_mask(image, depth)
    pale = glare_tiles(depth, sheet).pale
    out = []
    for r in range(0, pale.shape[0] - 3, 3):
        for c in range(0, pale.shape[1] - 3, 3):
            part = pale[r : r + 3, c : c + 3]
            box = np.s_[r * TILE : (r + 3) * TILE, c * TILE : (c + 3) * TILE]
            if np.isfinite(part).all() and part.max() < 0.06 and sheet[box].all():
                out.append((depth[box] * 255).round().astype(np.uint8))
    return out


def prepare() -> None:
    """Собирает чистые куски; IMG_0554 и отложенные ХиП 10–11 не берутся."""
    paths = [p for p in sorted((ROOT / "src/ЭКО/1972/05").glob("*.jpg")) if p.stem != "IMG_0554"]
    paths += sorted((ROOT / "pairs").glob("09_*_clean.png"))
    from ocr_utils_2._review import init_worker  # В окружении с torch пакета нет.

    context = mp.get_context("forkserver")
    with ProcessPoolExecutor(10, mp_context=context, initializer=init_worker) as pool:
        blocks = [b for part in pool.map(clean_blocks, paths) for b in part]
    np.save(ROOT / "net_blocks.npy", np.stack(blocks))
    print(len(blocks), "кусков из", len(paths), "страниц")


def _field(rng: Any, sigma: float, size: int = CROP) -> Any:
    noise = cv2.GaussianBlur(rng.standard_normal((size, size)).astype(np.float32), (0, 0), sigma)
    return (noise - noise.min()) / max(float(np.ptp(noise)), 1e-6)


def add_glare(depth: Any, rng: Any) -> Any:
    """Блик: свет ложится на краску, сильнее в середине штриха, пятнами; бумага не меняется."""
    ink = (depth > 0.45).astype(np.uint8)
    inner = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    core = np.clip((inner - rng.uniform(0, 1.2)) / rng.uniform(1.0, 3.0), 0, 1)
    core = cv2.GaussianBlur(core, (0, 0), 0.7)
    power = np.clip(_field(rng, 40) * rng.uniform(0.6, 1.5) + rng.uniform(-0.4, 0.4), 0, 1)
    mottle = 1 - rng.uniform(0.1, 0.8) * _field(rng, rng.uniform(1.5, 5))
    # Кромка тоже слабеет, но меньше середины: так выглядят худшие штрихи IMG_0554.
    loss = power * mottle * (core + rng.uniform(0, 0.75) * (1 - core))
    out = depth * (1 - np.clip(loss, 0, 0.93))
    if rng.random() < 0.5:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.4, 1.1))
    out = out + rng.normal(0, rng.uniform(0.003, 0.02), depth.shape)
    picture = np.clip((1 - out) * 250, 0, 255).astype(np.uint8)
    coded = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(75, 97))])[1]
    return 1 - cv2.imdecode(coded, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 250


def model(torch: Any) -> Any:
    """U-Net на ~0.5 млн параметров с остаточным выходом."""
    nn = torch.nn

    def block(a: int, b: int) -> Any:
        return nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(4, b), nn.SiLU(), nn.Conv2d(b, b, 3, padding=1), nn.SiLU()
        )

    class Net(nn.Module):  # type: ignore[misc,name-defined]
        def __init__(self) -> None:
            super().__init__()
            w = (24, 48, 80, 112)
            self.down = nn.ModuleList([block(1, w[0]), block(w[0], w[1]), block(w[1], w[2]), block(w[2], w[3])])
            self.up = nn.ModuleList([block(w[3] + w[2], w[2]), block(w[2] + w[1], w[1]), block(w[1] + w[0], w[0])])
            self.head = nn.Conv2d(w[0], 1, 1)

        def forward(self, x: Any) -> Any:
            f = nn.functional
            keep, y = [], x
            for k, layer in enumerate(self.down):
                y = layer(y if k == 0 else f.max_pool2d(y, 2))
                keep.append(y)
            for layer, skip in zip(self.up, keep[-2::-1], strict=True):
                y = layer(torch.cat([f.interpolate(y, scale_factor=2, mode="nearest"), skip], 1))
            return x + self.head(y)

    return Net()


def _batches(seed: int, queue: Any) -> None:
    cv2.setNumThreads(1)
    blocks = np.load(ROOT / "net_blocks.npy", mmap_mode="r")
    rng = np.random.default_rng(seed)
    while True:
        xs, ys = [], []
        for _ in range(32):
            b = blocks[rng.integers(len(blocks))]
            r, c = rng.integers(0, b.shape[0] - CROP, 2)
            y = np.asarray(b[r : r + CROP, c : c + CROP], np.float32) / 255
            xs.append(y if rng.random() < 0.1 else add_glare(y, rng))
            ys.append(y)
        queue.put((np.stack(xs)[:, None].astype(np.float32), np.stack(ys)[:, None]))


def train(minutes: float) -> None:
    """Учит сеть заданное время и сохраняет веса."""
    import torch

    context = mp.get_context("spawn")
    queue: Any = context.Queue(48)
    workers = [context.Process(target=_batches, args=(k, queue), daemon=True) for k in range(8)]
    for w in workers:
        w.start()
    torch.manual_seed(0)
    net = model(torch).cuda()
    steps_guess = int(minutes * 60 * 14)
    optim = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    start, step, seen = time.time(), 0, 0.0
    while (spent := time.time() - start) < minutes * 60:
        for group in optim.param_groups:
            group["lr"] = 2e-3 * (0.5 + 0.5 * np.cos(np.pi * spent / (minutes * 60)))
        x, y = (torch.from_numpy(v).cuda(non_blocking=True) for v in queue.get(timeout=30))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(x)
        error = (out.float() - y).abs()
        # Залитый просвет (темнее истины на бумаге) хуже недолеченного штриха.
        loss = (error * torch.where((out > y) & (y < 0.3), 3.0, 1.0)).mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
        step += 1
        seen = 0.98 * seen + 0.02 * float(loss) if step > 1 else float(loss)
        if step % 200 == 0:
            print(
                f"шаг {step} из ~{steps_guess}, ошибка {seen:.4f}, без сети {float((x - y).abs().mean()):.4f}",
                flush=True,
            )
    torch.save(net.state_dict(), ROOT / "net.pt")
    for w in workers:
        w.terminate()


def apply(jobs: list[tuple[Path, Path]]) -> None:
    """Пишет предсказанную глубину краски (8 бит) для страниц."""
    import torch

    net = model(torch).cuda().eval()
    net.load_state_dict(torch.load(ROOT / "net.pt", weights_only=True))
    for source, target in jobs:
        depth, _ = ink_depth(cv2.imread(str(source)))
        h, w = depth.shape
        x = np.pad(depth, ((0, -h % 8), (0, -w % 8)), "edge")[None, None]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            rows = []
            for top in range(0, x.shape[2], 1024):  # Полосы с запасом: вся страница не влезает в память.
                a, b = max(top - 64, 0), min(top + 1024 + 64, x.shape[2])
                part = net(torch.from_numpy(x[:, :, a:b].copy()).cuda())[0, 0].float().cpu().numpy()
                rows.append(part[top - a : top - a + min(1024, x.shape[2] - top)])
        picture = (np.clip(np.concatenate(rows)[:h, :w], 0, 1) * 255).round().astype(np.uint8)
        if not cv2.imwrite(str(target), picture):
            raise OSError(f"не удалось записать {target}")


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "train":
        train(float(sys.argv[2]))
    else:
        files = [Path(a) for a in sys.argv[2:]]
        apply(list(zip(files[::2], files[1::2], strict=True)))
