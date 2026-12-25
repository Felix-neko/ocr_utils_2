# Формат отметок

Источник правды — pydantic-модели `src/ocr_utils_2/spread_marks/marks.py`: `SpreadMark` (решение),
`SpreadSidecar` (поля сайдкара; `serialization_alias` — имена свойств XMP), `MarkKeywords` и
`keyword_vocabulary()` (теги), `DecisionRow` (строка `decisions.csv`). Машиночитаемо:
`python -m ocr_utils_2.spread_marks schema`. Эта страница — пересказ; `tests/test_spread_marks_schema.py`
следит, чтобы в ней были все поля, причины и теги моделей.

## Сайдкар

Рядом с кадром `IMG_0001.jpg` — `IMG_0001.xmp` (соглашение Adobe, его читает XnView). При `--sidecar-style
fullname` и при соседе с тем же именем (`IMG_0001.tif`) — `IMG_0001.jpg.xmp`. Читатель ищет оба. Нет
сайдкара или отметки в нём — обе страницы, резать.

Рядом может лежать и `IMG_0001.baseline_exclusions.xmp` — запретные зоны для опорных линий (навык
`baseline-exclusions`). Это не сайдкар отметок: `status` его не считает сиротой, `apply` при переносе кадра в `.removed`
переносит его вместе с кадром, `undo` возвращает.

Пространство имён `ocrspread` = `urn:ocr-utils-2:spread:1/`, атрибуты `rdf:Description` (exiftool при
перезаписи делает из них элементы — читается и так):

| Поле | Значение |
|---|---|
| `SchemaVersion` | `1` |
| `SourceFile` | имя кадра (`IMG_0001.jpg`) |
| `SourceSHA256`, `SourceSize` | хеш и размер всего файла кадра на момент отметки |
| `Layout` | `split` / `whole` |
| `Ignore` | `none` / `left` / `right` (в отображаемой ориентации, с учётом EXIF Orientation) |
| `Reason` | код причины (`marks.Reason`) |
| `PairFrame`, `Note` | парный кадр; пояснение |
| `JoinPair` | `True` на обоих снимках, если их выбранные страницы нужно соединить перед OCR. По умолчанию поле отсутствует |
| `Decider`, `DecidedAt` | кто и когда решил |
| `Removed`, `RemovedFrom` | кадр перенесён в `.removed`; откуда |

Для просмотрщиков дублируется ключевыми словами (`SpreadMark.tags()`): тег действия и тег причины.

| Отметка | `dc:subject` | `lr:hierarchicalSubject` |
|---|---|---|
| игнор страницы | `spread:ignore-left`, `spread:ignore-right` | `spread|ignore|left`, `spread|ignore|right` |
| не резать | `spread:no-split` | `spread|no-split` |
| соединить страницы двух кадров | `spread:join-pair` | `spread|join-pair` |
| в `.removed` | `spread:removed:<причина через дефис>` | `spread|removed|<причина>` |
| причина | `spread:reason:<причина через дефис>` | `spread|reason|<причина>` |

Причины (`Reason`): `binding_cover`, `binding_endpaper`, `redundant_card_shot`, `other_issue_cover`,
`other_issue_page`, `covered_by_card`, `lifted_page`, `duplicate`, `cross_spread_table`, `cross_spread_figure`.
Пример: `spread:removed:binding-cover` + `spread:reason:binding-cover`.
Чужие поля и ключевые слова при записи сохраняются; `clear` убирает только свои и удаляет опустевший файл.
В XnView новые сайдкары иногда видны только после «Обновить базу из файлов».

## Хеш и устаревание

Если кадр заменили (пересъёмка под тем же именем, перезапись EXIF), SHA-256 не совпадёт: отметка `stale`,
она не применяется, `status` её показывает. `apply` перед записью сверяет хеш с тем, что видел отсмотр.

## Чтение в коде

```python
from ocr_utils_2.spread_marks import frames_to_join, pages_to_process, read_mark

pages_to_process(path)  # ["left", "right"] | ["left"] | ["right"] | ["whole"] | []
frames_to_join(path)  # (источник левой страницы, источник правой страницы) или None
read_mark(path).state  # ok | missing | stale | foreign | invalid
```

Для `JoinPair=True` оба снимка лежат в одной папке, указывают друг на друга именами в `PairFrame`
и имеют противоположные `Ignore` при `Layout=split`. На первом источнике игнорируется правая сторона,
на втором — левая. Вызов `frames_to_join` для любого участника проверяет обе отметки и хеши и возвращает
одинаковую упорядоченную пару. При обходе обрабатывай её один раз. Если задан только `PairFrame`,
применяется обычный выбор страниц. Сама функция изображения не склеивает.

`pages_to_process` при `stale`/`invalid` выбрасывает исключение (`strict=False` — вести себя как без отметки).
Модули `marks` и `xmp` требуют только `pydantic` (runtime-зависимость пакета), без opencv.
