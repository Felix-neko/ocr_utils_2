# Проверка разворотов на стенде

Запускай из корня `ocr_utils_2` в Bash. Команды используют локальные модули с зависимостями
`uv run --extra review`. Для колонтитулов нужен системный Tesseract с языком `rus`
(`tesseract --list-langs`), для подписей — шрифт DejaVu Sans. В OpenCV 5 детектор AKAZE находится
в `cv2.xfeatures2d` из `opencv-contrib-python-headless`.

## Вход и выход

Задай абсолютные пути `ROOT` и `OUT`. В `ROOT` должны быть только проверяемые кадры в дереве
`год/выпуск/фото`. Стенд рекурсивно берёт JPEG и TIFF, включая скрытые подпапки. Поэтому `.removed`
(обложки и форзацы подшивок, перенесённые навыком `spread-marks`, и заменённые пересъёмки) и `.replaced`
в `ROOT` попадать не должны. Если они есть в выпусках, собери `ROOT` из ссылок без скрытых папок.
Для выборки собери в рабочей папке дерево из **ссылок на отдельные файлы** или копий. Ссылки на каталоги
при обходе могут быть пропущены. Сохрани соответствие ключа исходному пути. Прочие форматы проверь отдельно.

`OUT` — новый каталог результатов вне исходников и репозитория. Прежние расчёты по совпавшим именам могут
принадлежать другим снимкам. Перед записью на SSD проверь `findmnt /mnt/hotstore`.

## Проходы по партии

```bash
set -euo pipefail
: "${ROOT:?Укажи абсолютный путь к дереву кадров}" "${OUT:?Укажи новый каталог результатов}"
JOBS="${JOBS:-4}"
PY=(uv run --extra review python -m)
SD=("${PY[@]}" ocr_utils_2.spread_defects)
FF=("${PY[@]}" ocr_utils_2.frame_flags)
test -d "$ROOT"
mkdir -p "$OUT"
"${SD[@]}" features --root "$ROOT" --out-root "$OUT" --jobs "$JOBS"
"${SD[@]}" pass2 --root "$ROOT" --out-root "$OUT" --jobs "$JOBS"
"${SD[@]}" sequence --run-dir "$OUT/pages"
"${SD[@]}" gutter-rank --out-root "$OUT"
"${SD[@]}" pages --root "$ROOT" --out-dir "$OUT/pages_footer" --place footer --jobs "$JOBS"
"${SD[@]}" sequence --run-dir "$OUT/pages_footer"
"${SD[@]}" motion-rank --run-dir "$OUT/motion"
"${SD[@]}" motion-zones --out-root "$OUT" --jobs "$JOBS"
"${SD[@]}" motion-zone-sheets --out-root "$OUT" --jobs "$JOBS"
"${SD[@]}" pass3 --root "$ROOT" --out-root "$OUT" --jobs "$JOBS"
"${SD[@]}" pass3-rank --out-root "$OUT"
"${SD[@]}" pass4 --root "$ROOT" --out-root "$OUT" --jobs "$JOBS"
"${SD[@]}" copies --root "$ROOT" --out-root "$OUT" --jobs "$JOBS"
"${PY[@]}" ocr_utils_2.defocus_detection "$ROOT" --recursive --tag-preset dom-si \
    --worst-percent 30 --zonal-percent 30 --zonal-axis all --workers 2 \
    --csv "$OUT/defocus.csv" --txt-report "$OUT/defocus.txt" --retake-list "$OUT/retake.txt"
```

- `pass2` сохраняет верхние колонтитулы в `pages/frames.csv` и оценки у сгиба в `glyphs.csv`.
  Для номеров внизу используй `pages_footer/frames.csv`. В каждом каталоге `sequence` создаёт
  `events.csv` и `issues.csv`. Даже пустой список событий требует сверки по изображениям.
- В `gutter/scores.csv` проверь большие значения `blur` и малые `squeeze` у сгиба.
  Столбцы с префиксами `L_` и `R_` относятся к левой и правой страницам.
- В `copies.csv` собраны признаки бумаги и печати. В `copies_pages.csv` столбцы `*_iz` показывают
  отклонение от обычного для этой стороны в выпуске, `*_pair` — разницу с соседней страницей разворота.
  Подозрение на ксерокопию проверь по цвету и фактуре бумаги на исходных кадрах.
- Проверь охват и ошибки чтения по ключам. Сопоставь опись с `motion/scores.csv` и `motion/zone_frames.csv`.
  Отсутствие оценок может незаметно выключить один из двух способов отбора. При обычном запуске
  `motion-zone-sheets` создаёт `motion/zone_sheets/candidates.csv` и по листу на каждый отобранный кадр.
  По умолчанию крупно показаны максимум четыре зоны. Для остальных увеличь `--max-zones` или открой
  их по координатам из `motion/zones.csv`.
- Сверь подозрительные места в `pass3_scores.csv`, `exposure.csv`, `defocus.csv` с оригиналами.
  На больших кадрах для расфокуса нужны примерно 1,8 ГБ памяти на процесс. `retake.txt` — машинный отбор.

## Соседние кадры и итоговые оверлеи

В той же оболочке запускай `neighbors` отдельно для каждого выпуска. Задай `ISSUE` относительно `ROOT`
(например, `1990/04`), а `FRAME_A` и `FRAME_B` — абсолютные пути к двум сравниваемым кадрам.

```bash
mkdir -p "$OUT/pairs/$ISSUE"
"${FF[@]}" neighbors --input-dir "$ROOT/$ISSUE" --out "$OUT/pairs/$ISSUE/neighbors.csv" --jobs "$JOBS"
PAIR="$(basename "${FRAME_A%.*}")-$(basename "${FRAME_B%.*}")"
"${FF[@]}" pair-sheet "$FRAME_A" "$FRAME_B" --out "$OUT/pairs/$ISSUE/$PAIR.jpg"
```

Для отдельной группы после отсмотра подготовь `KEYS` — абсолютный путь к CSV с заголовком `key,label`.
Значение `key` бери из исходной таблицы без сокращения имени папки, `label` — вердикт для шапки.
Задай `GROUP` по имени соответствующей папки симлинков. `--keys` заменяет автоматический отбор,
поэтому сохраняй результат в отдельный каталог.

```bash
"${SD[@]}" motion-zone-sheets --out-root "$OUT" --keys "$KEYS" --plain-names \
    --out-dir "$OUT/overlays/$GROUP" --jobs "$JOBS"
```
