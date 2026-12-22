---
name: baseline-exclusions
description: >-
  Разметка запретных зон для опорных линий распрямления страниц по контенту силами самой ИИ-сессии: нарочно
  наклонные и волнистые заголовки (word art), скошенные полосы, кривые линии и границы заливок, скошенные и
  скруглённые углы рамок, круги. Триаж по контактным листам, полигоны с комментариями от субагентов, сайдкары
  IMG_0001.baseline_exclusions.xmp рядом с кадрами, отладочные оверлеи. Использовать при словах «запретные зоны»,
  «исключения для опорных линий», «разметь word art», «наклонные заголовки», «baseline exclusions», «оверлеи
  запретных зон».
---

# Запретные зоны для опорных линий

Вход — одна или несколько папок с кадрами разворотов (выпуск, год, журнал). Выход — сайдкары
`IMG_0001.baseline_exclusions.xmp` рядом с кадрами, где нашлись зоны, и оверлеи по ним. Что размечать, а что нет, —
[references/cases.md](references/cases.md). Инструкция субагентов — [references/subagent.md](references/subagent.md).
Формат — модели `src/ocr_utils_2/baseline_exclusions/model.py`, машиночитаемо — команда `schema`.

Координаты везде — доли отображаемого кадра **0.000…1.000** (`x` вправо, `y` вниз, EXIF Orientation учтён).

## Настройка: мелкие логотипы

По умолчанию **выключено**: кадры `logo_only` в разметку не идут, `check` и `apply` считают зоны `logo` ошибкой. Включать,
только если пользователь попросил («с логотипами»). Тогда:
- раздать `bx-marker` и кадры `logo_only` тоже, в задании написать «режим логотипов: с логотипами»;
- добавить `--logos` к `check` и `apply`.

Цена: примерно вдвое дороже (см. `research/baseline_exclusions/README.md`).

## 0. Рабочий каталог

```bash
cd "$(git rev-parse --show-toplevel)"
BX=(uv run --extra review python -m ocr_utils_2.baseline_exclusions)
findmnt /mnt/hotstore
OUT=/mnt/hotstore/scan_processing/baseline_exclusions/<партия>_<дата>   # вне Я.Диска и репозитория
```

Пишет в папки кадров только `apply` и `undo`.

## 1. Опись и контактные листы

```bash
"${BX[@]}" status --root "<папка>" --out "$OUT/status_before.csv"   # что уже размечено; stale — разобрать заново
"${BX[@]}" sheets --root "<папка>" [--root "<ещё папка>"] --out "$OUT" --jobs 8
```

`sheets` пишет `OUT/frames.csv` (выпуск, номер, путь, SHA-256, размер) и листы `OUT/sheets/<выпуск>__NN.jpg` по 6
кадров. Скрытые папки (`.removed` и т. п.) пропускаются.

## 2. Триаж — субагенты `bx-triage`

Один субагент на выпуск, параллельно. Модель — дешёвая (Sonnet в Claude Code): решение «да/нет» по миниатюрам.
Субагент пишет `OUT/parts/<выпуск>.suspects.csv` (`path,sha256,reason,note`):
- `reason=hazard` — есть что размечать или есть сомнение (перебдеть);
- `reason=logo_only` — только мелкий логотип.

Без субагентов (среда их не умеет) — та же инструкция по очереди в основной сессии.

Проверка всех таблиц: `S=(); for f in "$OUT"/parts/*.suspects.csv; do S+=(--suspects "$f"); done; "${BX[@]}" check "${S[@]}"`.

## 3. Полигоны — субагенты `bx-marker`

Кадры `hazard` раздать частями по 3–5 штук. Кадры `logo_only` — только при включённых логотипах.
Субагент ставит точки по картинкам с сеткой (`grid`, `grid --box`), пишет `OUT/parts/<часть>.regions.csv` и сам
проверяет свои полигоны оверлеем, не больше двух кругов правки. Кадр без подтверждённых зон — строка `kind=none`.

```bash
R=(); for f in "$OUT"/parts/*.regions.csv; do R+=(--regions "$f"); done   # ключ нужен перед каждым файлом
"${BX[@]}" check "${R[@]}"                                                 # схема, точки, хеши кадров
"${BX[@]}" overlay "${R[@]}" --out "$OUT/overlays"
```

Сличить две разметки одних кадров (две модели, до и после правки) — одна картинка на кадр, свой цвет у каждой, и
`compare.csv` с совпадением площадей, пропусками и лишними зонами:

```bash
"${BX[@]}" compare --first A.regions.csv --second B.regions.csv --names Opus Sonnet --out "$OUT/compare"
```

Основная сессия выборочно смотрит оверлеи: все спорные из докладов и ещё 3–5 случайных. Пользователю — пути к
оверлеям и список спорных мест с вопросами.

## 4. Запись в папки кадров

1. Демон: остановить и проверить остановку **по шагам 4.1–4.2 навыка `raf-orientation`**. Запомнить, был ли демон
   запущен.
2. `"${BX[@]}" apply "${R[@]}" --log "$OUT/apply_log.jsonl" --dry-run` — план
   (`apply_log.plan.csv`).
3. То же без `--dry-run`. Команда откажется писать при работающем демоне и пропустит кадры, чей хеш изменился после
   разметки. Разметка кадра заменяется целиком; строка `kind=none` удаляет прежний сайдкар.
4. `"${BX[@]}" status --root "<папка>" --out "$OUT/status_after.csv"`: все `ok`, нет `orphan`.
5. Демон включить и дождаться `idle` дважды подряд **по шагам 4.6–4.7 `raf-orientation`**.

Откат при остановленном демоне: `"${BX[@]}" undo --log "$OUT/apply_log.jsonl"`.

## 5. Оверлеи по уже размеченным папкам

```bash
"${BX[@]}" overlay --root "<папка>" --out "$OUT/overlays_saved" [--no-grid] [--no-crops]
```

Рисует все кадры, у которых есть сайдкар зон (`stale` и `invalid` — только в выводе). На каждый кадр — картинка целиком
с полигонами, номерами и легендой и `…__zones.jpg` с увеличенными вырезами зон.

## 6. Доклад

- Таблица по выпускам: кадров, `hazard`, `logo_only`, размечено зон по видам.
- Спорные места поимённо с путём к оверлею и вопросом.
- Расход субагентов: токены и число картинок на триаж и на разметку.
- Пути к `suspects.csv`, `regions.csv`, журналу и оверлеям.

## Чтение в коде

```python
from ocr_utils_2.baseline_exclusions import exclusion_polygons, read_exclusions

read_exclusions(path).state  # ok | missing | stale | invalid
exclusion_polygons(path, (width, height))  # полигоны в пикселях картинки такого размера
```

Сайдкар: пространство имён `ocrbx` = `urn:ocr-utils-2:baseline-exclusions:1/`. Поля `SchemaVersion`, `SourceFile`,
`SourceSHA256`, `SourceSize`, `ImageWidth`, `ImageHeight`, `Decider`, `DecidedAt` и `Regions` (`rdf:Bag` структур
`Kind`, `Points`, `Comment`; точки — доли кадра с 5 знаками). Виды: `slanted_text`, `curved_text`, `slanted_line`,
`curved_line`, `fill_edge`, `logo`, `other`. Ключевые слова: `baseline:exclusion`, `baseline:kind:<вид через дефис>`.
Если кадр заменили, хеш не совпадёт и разметка станет `stale`.

`spread-marks` при переносе кадра в `.removed` переносит и его сайдкар зон, `undo` возвращает. В описи
`spread_marks status` такие сайдкары сиротами не считаются.
