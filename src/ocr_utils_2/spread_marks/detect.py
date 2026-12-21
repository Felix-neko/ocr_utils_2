"""Кандидаты на отметку: граничные кадры выпусков, повторы разворота, развороты с таблицей через сгиб.

Детектор только сужает отсмотр и подсказывает. Решает агент или человек, глядя на листы.

- Граница выпуска: первые и последние ``BOUNDARY_K`` кадров папки. Здесь бывают обложки и форзацы подшивки,
  чужие обложки и кадры с библиотечной карточкой. Признаки по половинам кадра — доля тёмного фона, краска,
  насыщенность — помогают отличить закрытую подшивку и цветную обложку от страниц.
- Стык выпусков: граничные кадры соседних папок сравниваются AKAZE. Один и тот же разворот «задняя обложка
  выпуска N | передняя N+1» часто снят в обе папки.
- Пары внутри выпуска: соседние кадры (через 1 и 2) одного разворота — карточка, поднятая страница или повтор.
  Пару выдаёт покрытие страниц инлаерами своей гомографии (``spread_marks.page_match``): оно находит и пары
  тугого переплёта, где доля общих точек мала.
- «Не резать»: длинные линейки, которые с обеих сторон сгиба стоят на одной высоте, и повёрнутый текст на
  обеих половинах.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass, fields
import multiprocessing as mp
from pathlib import Path

import cv2
import numpy as np

from ocr_utils_2._review import Array, init_worker
from ocr_utils_2.frame_flags.neighbors import Features, PairScore, frame_features, pair_score
from ocr_utils_2.spread_defects.frames import FRAME_SUFFIXES, Frame, iter_issue, read_rgb
from ocr_utils_2.spread_defects.gutter import WORK_WIDTH, build_masks, find_fold
from ocr_utils_2.spread_marks.marks import file_sha256
from ocr_utils_2.spread_marks.page_match import PageMatch, match_strength, page_match, paper_mask, same_spread

# Сколько кадров с каждого края выпуска смотреть как граничные.
BOUNDARY_K = 3
# Тёмный фон (сукно под подшивкой): яркость HSV ниже этого, уровни 0..255.
DARK_V = 70
# Тело кадра по высоте для меры повёрнутости, доли высоты кадра.
RULES_TOP, RULES_BOTTOM = 0.15, 0.95
# Тело страницы для линеек «через сгиб», доли высоты бумаги: без колонтитула с его линейкой (0.06–0.10) и без
# верхнего и нижнего обреза, которые на всех разворотах дают «линейку» через сгиб.
PAGE_RULES_TOP, PAGE_RULES_BOTTOM = 0.12, 0.96
# Строка — бумага, если в средней части кадра по ширине (PAPER_COLUMNS) светлых пикселей больше этой доли.
PAPER_ROW_SHARE = 0.6
PAPER_COLUMNS = (0.2, 0.8)
# Линейка «доходит до сгиба», если её конец не дальше этой доли ширины кадра от сгиба.
RULE_NEAR_FOLD = 0.06
# Линейка годится, если её длина не меньше этой доли ширины кадра.
RULE_MIN_LEN = 0.06
# Линейки слева и справа — одна, если их высоты у сгиба различаются не больше этой доли высоты кадра.
RULE_DY = 0.012
# Сглаживание профилей краски для меры направления строк, px рабочего масштаба; фон профиля — шире.
PROFILE_FINE, PROFILE_COARSE = 3, 41
# Пороги кандидатов «не резать»; калибруются в research/spread_marks. Пример пользователя с таблицей через сгиб
# даёт в теле страницы всего 1 линейку (пак-3 1927/04 IMG_0172), а обычные текстовые развороты — ни одной.
CROSS_RULES_MIN = 1
# Линейка через сгиб бывает и у двух отдельных таблиц на одной высоте. Одну таблицу на развороте выдаёт одно из:
# много линеек через сгиб; линейки столбцов у самого сгиба с обеих сторон (FOLD_COLS_*); повёрнутая таблица
# с множеством длинных горизонталей (PAGE_RULES_ROTATED). Пак-3: 76 → 60 кандидатов, ни одной общей таблицы
# не потеряно (research/spread_marks/README.md).
CROSS_RULES_STRONG = 3
FOLD_COLS_SUM, FOLD_COLS_MAX = 1.0, 0.7
PAGE_RULES_ROTATED = 20
# Окно у сгиба для линеек столбцов, доли ширины кадра: от сгиба (без тени) до ширины узкого столбца.
FOLD_COLS_NEAR, FOLD_COLS_FAR = 0.005, 0.04
# Мера повёрнутости шумит на пустых страницах и не отличает повёрнутые таблицы на каждой странице от одной общей:
# на листах показывается, в отбор не входит.
# Порог доли общих точек одной гомографии для пар стыка соседних выпусков. Пары внутри выпуска отбирает
# page_match.same_spread: доля общих точек теряла пары тугого переплёта (ЭКО) и давала ложные на соседних
# разворотах (research/pair_matching).
PAIR_SHARE_MIN = 0.06


@dataclass(frozen=True)
class FrameFeatures:
    """Признаки кадра для отбора и подписей на листах.

    Attributes:
        key: ``<выпуск>/<имя файла>``.
        path: Абсолютный путь кадра.
        sha256: SHA-256 файла.
        issue: Ключ выпуска.
        position: Номер кадра в выпуске с нуля.
        count: Кадров в выпуске.
        fold_x: Сгиб у середины высоты, доля ширины.
        dark_l, dark_r: Доля тёмного фона в левой и правой половине.
        ink_l, ink_r: Доля краски в половине (без фона).
        sat_l, sat_r: Средняя насыщенность бумаги или обложки в половине, 0..1.
        rot_l, rot_r: Направление строк: столбцовая контрастность профиля краски к строчной (>1 — текст повёрнут).
        cross_rules: Линеек, продолженных через сгиб на одной высоте.
        page_rules: Длинных горизонталей в теле страниц всего (повёрнутая таблица даёт десятки).
        fold_cols_l, fold_cols_r: Доля высоты тела страницы, где у сгиба слева (справа) идёт вертикальная линейка.
    """

    key: str
    path: str
    sha256: str
    issue: str
    position: int
    count: int
    fold_x: float
    dark_l: float
    dark_r: float
    ink_l: float
    ink_r: float
    sat_l: float
    sat_r: float
    rot_l: float
    rot_r: float
    cross_rules: int
    page_rules: int = 0
    fold_cols_l: float = 0.0
    fold_cols_r: float = 0.0


def _profile_contrast(profile: Array) -> float:
    """Контрастность профиля краски: перепады строк и промежутков над плавным фоном."""
    p = profile.astype(np.float32).reshape(1, -1)
    fine = cv2.blur(p, (PROFILE_FINE, 1)).ravel()
    coarse = cv2.blur(p, (PROFILE_COARSE, 1)).ravel()
    return float(np.std(fine - coarse) / (np.mean(coarse) + 1e-6))


def rotation_score(ink: Array) -> float:
    """Повёрнут ли текст в области: отношение контрастности профиля по столбцам к профилю по строкам.

    Строки горизонтального текста дают частые перепады в профиле по высоте и ровный профиль по ширине.
    У повёрнутого на 90° — наоборот.

    Args:
        ink: Маска краски области (0/1).

    Returns:
        Больше 1 — строки скорее вертикальны; 0 — краски нет.
    """
    if ink.size == 0 or ink.mean() < 1e-4:
        return 0.0
    rows = _profile_contrast(ink.mean(axis=1))
    cols = _profile_contrast(ink.mean(axis=0))
    return cols / (rows + 1e-6)


def paper_rows(dark: Array) -> tuple[int, int]:
    """Верхняя и нижняя строка бумаги: строки, где в средней части кадра почти нет тёмного фона.

    Args:
        dark: Маска тёмного фона рабочего масштаба (bool).

    Returns:
        ``(top, bottom)`` включительно; без бумаги — весь кадр.
    """
    height, width = dark.shape
    x0, x1 = int(width * PAPER_COLUMNS[0]), int(width * PAPER_COLUMNS[1])
    paper_share = (~dark[:, x0:x1]).mean(axis=1)
    rows = np.flatnonzero(paper_share > PAPER_ROW_SHARE)
    if rows.size == 0:
        return 0, height - 1
    return int(rows[0]), int(rows[-1])


def cross_gutter_rules(horizontal: Array, fold_at: Array, page: tuple[int, int] | None = None) -> int:
    """Сколько длинных линеек слева и справа от сгиба продолжают друг друга на одной высоте.

    Считаются только линейки в теле страницы (``PAGE_RULES_TOP``…``PAGE_RULES_BOTTOM`` высоты бумаги): обрез
    бумаги и линейка колонтитула идут через сгиб на любом развороте.

    Args:
        horizontal: Маска длинных горизонталей рабочего масштаба (0/1).
        fold_at: Абсцисса сгиба для каждой строки кадра, px рабочего масштаба.
        page: Верхняя и нижняя строка бумаги (``paper_rows``); ``None`` — весь кадр.

    Returns:
        Число пар линеек «слева доходит до сгиба — справа начинается у сгиба» с близкой высотой.
    """
    height, width = horizontal.shape
    y0, y1 = page_band(height, page)
    band = np.zeros_like(horizontal, dtype=np.uint8)
    band[y0:y1] = horizontal[y0:y1]
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(band, connectivity=8)
    near = RULE_NEAR_FOLD * width
    min_len = RULE_MIN_LEN * width
    left_ys: list[float] = []
    right_ys: list[float] = []
    for i in range(1, count):
        x, y, w, h, _area = (int(v) for v in stats[i])
        if w < min_len:
            continue
        cy = y + h / 2
        fold = float(fold_at[min(height - 1, int(cy))])
        if x + w <= fold + near and fold - (x + w) <= near:
            left_ys.append(cy)
        elif x >= fold - near and x - fold <= near:
            right_ys.append(cy)
        elif x < fold - near and x + w > fold + near:
            left_ys.append(cy)  # линейка проходит сгиб целиком — считаем парой с собой
            right_ys.append(cy)
    tolerance = RULE_DY * height
    right = sorted(right_ys)
    used = [False] * len(right)
    matched = 0
    for ly in sorted(left_ys):
        for j, ry in enumerate(right):
            if not used[j] and abs(ry - ly) <= tolerance:
                used[j] = True
                matched += 1
                break
    return matched


def page_band(height: int, page: tuple[int, int] | None) -> tuple[int, int]:
    """Строки тела страницы (без колонтитула и обрезов) — ``PAGE_RULES_TOP``…``PAGE_RULES_BOTTOM`` высоты бумаги."""
    top, bottom = page if page is not None else (0, height - 1)
    paper_h = bottom - top
    return int(top + paper_h * PAGE_RULES_TOP), int(top + paper_h * PAGE_RULES_BOTTOM)


def page_rules(horizontal: Array, page: tuple[int, int] | None = None) -> int:
    """Сколько длинных горизонталей (не короче ``RULE_MIN_LEN`` ширины кадра) в теле страниц."""
    height, width = horizontal.shape
    y0, y1 = page_band(height, page)
    band = np.ascontiguousarray(horizontal[y0:y1], dtype=np.uint8)
    _count, _labels, stats, _ = cv2.connectedComponentsWithStats(band, connectivity=8)
    return int((stats[1:, cv2.CC_STAT_WIDTH] >= RULE_MIN_LEN * width).sum())


def fold_columns(vertical: Array, fold_at: Array, page: tuple[int, int] | None = None) -> tuple[float, float]:
    """Доля строк тела страницы, где у сгиба слева и справа есть вертикальная линейка.

    У одной таблицы на развороте линейки столбцов подходят к сгибу с обеих сторон; у двух отдельных таблиц у сгиба
    обычно поля страниц.

    Args:
        vertical: Маска вертикальных линеек рабочего масштаба (0/1).
        fold_at: Абсцисса сгиба для каждой строки кадра, px.
        page: Верхняя и нижняя строка бумаги; ``None`` — весь кадр.

    Returns:
        ``(слева, справа)``, доли 0..1.
    """
    height, width = vertical.shape
    y0, y1 = page_band(height, page)
    rows = np.arange(y0, y1, 2)
    if rows.size == 0:
        return 0.0, 0.0
    near, far = int(FOLD_COLS_NEAR * width), int(FOLD_COLS_FAR * width)
    left = right = 0
    for y in rows:
        fold = int(fold_at[y])
        left += bool(vertical[y, max(0, fold - far) : max(0, fold - near)].any())
        right += bool(vertical[y, min(width, fold + near) : min(width, fold + far)].any())
    return left / rows.size, right / rows.size


def frame_measures(frame: Frame, position: int, count: int) -> FrameFeatures:
    """Признаки одного кадра.

    Args:
        frame: Кадр выпуска.
        position: Номер кадра в выпуске с нуля.
        count: Кадров в выпуске.

    Returns:
        ``FrameFeatures``.
    """
    rgb = read_rgb(frame.path, reduce=2)
    h, w = rgb.shape[:2]
    work_h = max(1, int(h * WORK_WIDTH / w))
    small = cv2.resize(rgb, (WORK_WIDTH, work_h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    line, _cut = find_fold(gray)
    rows = np.arange(work_h)
    fold_at = np.clip(np.polyval(line, rows), 1, WORK_WIDTH - 1)
    fold_mid = int(fold_at[work_h // 2])
    ink, vertical, horizontal = build_masks(gray)
    dark = hsv[..., 2] < DARK_V
    sat = hsv[..., 1].astype(np.float32) / 255.0
    page = paper_rows(dark)
    cols_l, cols_r = fold_columns(vertical, fold_at, page)
    halves = {"l": (slice(None), slice(0, fold_mid)), "r": (slice(None), slice(fold_mid, WORK_WIDTH))}
    measures: dict[str, float] = {}
    for side, region in halves.items():
        d = dark[region]
        paper = ~d
        measures[f"dark_{side}"] = float(d.mean())
        measures[f"ink_{side}"] = float(ink[region][paper].mean()) if paper.any() else 0.0
        measures[f"sat_{side}"] = float(sat[region][paper].mean()) if paper.any() else 0.0
        body = ink[region] * paper
        measures[f"rot_{side}"] = rotation_score(body[int(work_h * RULES_TOP) : int(work_h * RULES_BOTTOM)])
    return FrameFeatures(
        key=frame.key,
        path=str(frame.path),
        sha256=file_sha256(frame.path),
        issue=frame.issue,
        position=position,
        count=count,
        fold_x=fold_mid / WORK_WIDTH,
        dark_l=measures["dark_l"],
        dark_r=measures["dark_r"],
        ink_l=measures["ink_l"],
        ink_r=measures["ink_r"],
        sat_l=measures["sat_l"],
        sat_r=measures["sat_r"],
        rot_l=measures["rot_l"],
        rot_r=measures["rot_r"],
        cross_rules=cross_gutter_rules(horizontal, fold_at, page),
        page_rules=page_rules(horizontal, page),
        fold_cols_l=cols_l,
        fold_cols_r=cols_r,
    )


def issue_folders(root: Path) -> list[Path]:
    """Папки выпусков под корнем: каталоги с кадрами, без скрытых (``.removed`` и т. п.).

    Args:
        root: Корень пака, папка года или выпуска.

    Returns:
        Отсортированные папки выпусков.
    """
    found: set[Path] = set()
    for path in root.rglob("*"):
        rel = path.relative_to(root).parts
        if any(part.startswith(".") for part in rel):
            continue
        if path.is_file() and path.suffix.lower() in FRAME_SUFFIXES:
            found.add(path.parent)
    return sorted(found)


def issue_frames(folder: Path, root: Path) -> list[Frame]:
    """Кадры выпуска по порядку съёмки; ключ — относительно ``root`` (или имени самой папки)."""
    base = root if folder != root else root.parent
    return iter_issue(folder, base)


def _measure_task(args: tuple[Frame, int, int]) -> FrameFeatures:
    return frame_measures(*args)


def _features_task(args: tuple[Path, bool]) -> tuple[Features, Array | None]:
    path, with_paper = args
    return frame_features(path), paper_mask(path) if with_paper else None


def _pair_task(
    args: tuple[str, Features, str, Features, float | None, Array | None],
) -> tuple[PairScore, PageMatch]:
    key_a, feat_a, key_b, feat_b, fold_a, paper_a = args
    score = pair_score(key_a, feat_a, key_b, feat_b)
    if fold_a is None or paper_a is None:
        return score, PageMatch()
    return score, page_match(feat_a, fold_a, paper_a, feat_b)


@dataclass(frozen=True)
class PairRow:
    """Пара кадров, похожих на один разворот.

    Attributes:
        kind: ``within`` — внутри выпуска, ``across`` — стык соседних выпусков.
        key_a, key_b: Ключи кадров (``a`` раньше по порядку).
        path_a, path_b: Пути кадров (кадр соседнего выпуска может не попасть в ``frames.csv``).
        share, share_left, share_right, shift_px: Оценки ``frame_flags.neighbors``.
        cov_l, cov_r, covp_l, covp_r: Покрытие страниц кадра A (``page_match.PageMatch``); только у ``within``,
            у ``across`` нули.
    """

    kind: str
    key_a: str
    key_b: str
    path_a: str
    path_b: str
    share: float
    share_left: float
    share_right: float
    shift_px: float
    cov_l: float = 0.0
    cov_r: float = 0.0
    covp_l: float = 0.0
    covp_r: float = 0.0

    @property
    def page_match(self) -> PageMatch:
        """Покрытие страниц пары."""
        return PageMatch(self.cov_l, self.cov_r, self.covp_l, self.covp_r)


def detect(
    root: Path,
    jobs: int = 4,
    boundary_k: int = BOUNDARY_K,
    only: tuple[str, ...] = (),
    context_root: Path | None = None,
) -> tuple[list[FrameFeatures], list[PairRow]]:
    """Признаки всех кадров и похожие пары.

    Args:
        root: Корень пака, папка года или выпуска.
        jobs: Процессов пула.
        boundary_k: Граничных кадров с каждого края выпуска.
        only: Если не пусто — только выпуски, ключ которых начинается с одной из этих строк. Граничные кадры
            соседних выпусков всё равно берутся для сравнения стыков.
        context_root: Корень, в котором искать соседние выпуски (по умолчанию ``root``). Нужен, если ``root`` —
            одна папка выпуска, а обложки соседей лежат рядом.

    Returns:
        Пара (признаки кадров выбранных выпусков, пары похожих кадров).
    """
    base = context_root or root
    folders = issue_folders(base)
    issues = [issue_frames(f, base) for f in folders]
    issues = [frames for frames in issues if frames]
    selected_root = root.resolve()

    def chosen(frames: list[Frame]) -> bool:
        path = frames[0].path.parent.resolve()
        inside = path == selected_root or selected_root in path.parents
        return inside and (not only or any(frames[0].issue.startswith(p) for p in only))

    picked = [i for i, frames in enumerate(issues) if chosen(frames)]
    tasks = [(frame, pos, len(issues[i])) for i in picked for pos, frame in enumerate(issues[i])]
    ctx = mp.get_context("forkserver")
    with ProcessPoolExecutor(jobs, mp_context=ctx, initializer=init_worker) as pool:
        measures = list(pool.map(_measure_task, tasks, chunksize=2))
        # Пары: внутри выбранных выпусков (через 1 и 2) и стыки с соседями (последние K × первые K).
        pair_jobs: list[tuple[str, Frame, Frame]] = []
        for i in picked:
            frames = issues[i]
            for a in range(len(frames)):
                for gap in (1, 2):
                    if a + gap < len(frames):
                        pair_jobs.append(("within", frames[a], frames[a + gap]))
        seams = {(i, i + 1) for i in picked if i + 1 < len(issues)} | {(i - 1, i) for i in picked if i > 0}
        for prev, nxt in sorted(seams):
            for fa in issues[prev][-boundary_k:]:
                for fb in issues[nxt][:boundary_k]:
                    pair_jobs.append(("across", fa, fb))
        unique = sorted({f.path for _, fa, fb in pair_jobs for f in (fa, fb)})
        # Маска бумаги нужна только первому кадру пары внутри выпуска: по его страницам считается покрытие.
        need_paper = {fa.path for kind, fa, _ in pair_jobs if kind == "within"}
        feature_jobs = [(path, path in need_paper) for path in unique]
        feats = dict(zip(unique, pool.map(_features_task, feature_jobs, chunksize=2), strict=True))
        fold = {m.key: m.fold_x for m in measures}
        pair_inputs = [
            (
                fa.key,
                feats[fa.path][0],
                fb.key,
                feats[fb.path][0],
                fold.get(fa.key) if kind == "within" else None,
                feats[fa.path][1] if kind == "within" else None,
            )
            for kind, fa, fb in pair_jobs
        ]
        scores = list(pool.map(_pair_task, pair_inputs, chunksize=4))
    pairs = [
        PairRow(
            kind,
            s.frame_a,
            s.frame_b,
            str(fa.path),
            str(fb.path),
            s.share,
            s.share_left,
            s.share_right,
            s.shift_px,
            pm.cov_l,
            pm.cov_r,
            pm.covp_l,
            pm.covp_r,
        )
        for (kind, fa, fb), (s, pm) in zip(pair_jobs, scores, strict=True)
    ]
    return measures, pairs


@dataclass(frozen=True)
class Candidate:
    """Кадр на отсмотр.

    Attributes:
        key: Ключ кадра.
        path: Путь кадра.
        sha256: SHA-256 кадра.
        kinds: Причины отбора через ``;``: ``boundary_first``, ``boundary_last``, ``seam_pair``, ``pair``,
            ``no_split``.
        pair: Ключ похожего кадра (лучшая пара).
        hint: Подсказка детектора для отсмотра.
    """

    key: str
    path: str
    sha256: str
    kinds: str
    pair: str = ""
    hint: str = ""


def _pair_hint(row: PairRow) -> str:
    """Подсказка по паре: какая половина сдвинулась (поднята или закрыта)."""
    if row.kind == "across":
        return "один разворот в двух выпусках: в раннем — правая чужая, в позднем — левая"
    diff = row.share_left - row.share_right
    if abs(diff) < 0.1:
        return "половины совпадают целиком: повтор или карточка лишь на одном кадре"
    side = "правая" if diff > 0 else "левая"
    return f"{side} половина отличается: поднята или закрыта карточкой на одном из кадров"


def one_table_across(m: FrameFeatures) -> bool:
    """Похоже ли, что линейки через сгиб — от одной таблицы на развороте, а не от двух отдельных.

    Args:
        m: Признаки кадра.

    Returns:
        ``True``, если линеек через сгиб много, у сгиба с обеих сторон идут линейки столбцов или на страницах
        десятки длинных горизонталей (повёрнутая таблица).
    """
    cols_sum = m.fold_cols_l + m.fold_cols_r
    cols_max = max(m.fold_cols_l, m.fold_cols_r)
    return (
        m.cross_rules >= CROSS_RULES_STRONG
        or m.page_rules >= PAGE_RULES_ROTATED
        or cols_sum >= FOLD_COLS_SUM
        or cols_max >= FOLD_COLS_MAX
    )


def pair_selected(row: PairRow, pair_share_min: float = PAIR_SHARE_MIN) -> bool:
    """Похожа ли пара на один разворот: внутри выпуска — по покрытию страниц, на стыке — по доле общих точек."""
    if row.kind == "within":
        return same_spread(row.page_match)
    return row.share >= pair_share_min


def pair_strength(row: PairRow, pair_share_min: float = PAIR_SHARE_MIN) -> float:
    """Сила пары в долях её порога (не меньше 1 — пара): сравнимые числа для пар внутри выпуска и на стыке."""
    if row.kind == "within":
        return match_strength(row.page_match)
    return row.share / pair_share_min


def candidates(
    measures: list[FrameFeatures],
    pairs: list[PairRow],
    boundary_k: int = BOUNDARY_K,
    cross_rules_min: int = CROSS_RULES_MIN,
    pair_share_min: float = PAIR_SHARE_MIN,
) -> list[Candidate]:
    """Отбор кадров на отсмотр по признакам и парам.

    Args:
        measures: Признаки кадров.
        pairs: Похожие пары.
        boundary_k: Граничных кадров с каждого края.
        cross_rules_min: Линеек через сгиб для «не резать» (дальше — проверка ``one_table_across``).
        pair_share_min: Порог доли общих точек для пары стыка (пары внутри выпуска — ``pair_selected``).

    Returns:
        Кандидаты в порядке кадров.
    """
    kinds: dict[str, list[str]] = {m.key: [] for m in measures}
    best_pair: dict[str, PairRow] = {}
    for m in measures:
        if m.position < boundary_k:
            kinds[m.key].append("boundary_first")
        if m.position >= m.count - boundary_k:
            kinds[m.key].append("boundary_last")
        if m.cross_rules >= cross_rules_min and one_table_across(m):
            kinds[m.key].append("no_split")
    for row in pairs:
        if not pair_selected(row, pair_share_min):
            continue
        label = "seam_pair" if row.kind == "across" else "pair"
        for key in (row.key_a, row.key_b):
            if key in kinds:
                if label not in kinds[key]:
                    kinds[key].append(label)
                if key not in best_pair or pair_strength(row, pair_share_min) > pair_strength(
                    best_pair[key], pair_share_min
                ):
                    best_pair[key] = row
    result = []
    for m in measures:
        if not kinds[m.key]:
            continue
        best = best_pair.get(m.key)
        other = "" if best is None else (best.key_b if best.key_a == m.key else best.key_a)
        hint = _pair_hint(best) if best else ""
        result.append(Candidate(m.key, m.path, m.sha256, ";".join(kinds[m.key]), other, hint))
    return result


def _write(rows: list[object], cls: type, out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([f.name for f in fields(cls)])
        for row in rows:
            values = asdict(row)  # type: ignore[call-overload]
            writer.writerow([round(v, 4) if isinstance(v, float) else v for v in values.values()])


def write_outputs(
    measures: list[FrameFeatures], pairs: list[PairRow], found: list[Candidate], out_dir: Path
) -> dict[str, Path]:
    """Пишет ``frames.csv``, ``pairs.csv`` и ``candidates.csv``.

    Args:
        measures: Признаки кадров.
        pairs: Пары.
        found: Кандидаты.
        out_dir: Каталог результатов (вне исходников).

    Returns:
        Пути записанных файлов по именам.
    """
    paths = {name: out_dir / f"{name}.csv" for name in ("frames", "pairs", "candidates")}
    _write(list(measures), FrameFeatures, paths["frames"])
    _write(list(pairs), PairRow, paths["pairs"])
    _write(list(found), Candidate, paths["candidates"])
    return paths


def read_frames_csv(path: Path) -> list[FrameFeatures]:
    """Читает ``frames.csv`` обратно в ``FrameFeatures``."""
    types = {f.name: f.type for f in fields(FrameFeatures)}
    out = []
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            values: dict[str, object] = {}
            for name, text in row.items():
                kind = types[name]
                values[name] = int(text) if kind == "int" else float(text) if kind == "float" else text
            out.append(FrameFeatures(**values))  # type: ignore[arg-type]
    return out


def read_pairs_csv(path: Path) -> list[PairRow]:
    """Читает ``pairs.csv`` обратно в ``PairRow``.

    Raises:
        ValueError: Файл записан прежней версией ``detect`` (без покрытия страниц): её отбор пар другой.
    """
    names = [f.name for f in fields(PairRow)]
    out = []
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [name for name in names if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: нет столбцов {', '.join(missing)} — перезапустите detect")
        for row in reader:
            out.append(
                PairRow(
                    row["kind"],
                    row["key_a"],
                    row["key_b"],
                    row["path_a"],
                    row["path_b"],
                    float(row["share"]),
                    float(row["share_left"]),
                    float(row["share_right"]),
                    float(row["shift_px"]),
                    float(row["cov_l"]),
                    float(row["cov_r"]),
                    float(row["covp_l"]),
                    float(row["covp_r"]),
                )
            )
    return out
