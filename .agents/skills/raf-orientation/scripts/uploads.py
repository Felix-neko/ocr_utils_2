"""Сводка PUT для файлов из манифеста verify.sh за доступный интервал журналов Я.Диска."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterator
import gzip
import json
from pathlib import Path
import re

EVENT = re.compile(r'^([0-9]{5}-[0-9]{6})\.\d+ PUT "(.+)" (.+)$')
VERSION = re.compile(r"looking for a delta from (\w+) to (\w+)")


def upload_events(logs: Path, since: str, targets: set[str]) -> Iterator[tuple[str, str]]:
    """Читает PUT в хронологическом порядке, включая ротацию посреди запроса."""
    archives = [p for p in logs.glob("core-*.log.gz") if re.fullmatch(r"core-\d+\.log\.gz", p.name)]
    archives.sort(key=lambda p: int(p.name.removeprefix("core-").removesuffix(".log.gz")), reverse=True)
    for path in [*archives, logs / "core.log"]:
        with gzip.open(path, "rt", errors="replace") if path.suffix == ".gz" else path.open(errors="replace") as stream:
            for line in stream:
                if line[:12] < since or " PUT " not in line:
                    continue
                match = EVENT.match(line)
                if match and match[2] in targets:
                    yield match[2], match[3]


def summarize(root: Path, manifest: Path, since: str) -> dict[str, int]:
    """Считает попытки отдельно от уникальных файлов с подтверждением сервера."""
    if not re.fullmatch(r"[0-9]{5}-[0-9]{6}", since):
        raise ValueError("Нужна метка времени из core.log, например 61222-185848")
    targets = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        _, path = line.split("\t", 1)
        targets.add(str(Path(path).relative_to(root)))
    if not targets:
        raise ValueError("Пустой манифест")

    counts: Counter[str] = Counter()
    versions: dict[str, str] = {}
    sending: dict[str, str] = {}
    failed: dict[str, Counter[str]] = defaultdict(Counter)
    transfer_errors: set[str] = set()
    accepted: set[str] = set()
    for path, action in upload_events(root / ".sync", since, targets):
        if VERSION.fullmatch(action):
            versions[path] = action
            sending.pop(path, None)
        elif action in {"delta", "gzip"}:
            counts[action] += 1
            sending[path] = action
        elif action == "500":
            counts["http_500"] += 1
            if sending.pop(path, None) == "delta" and path in versions:
                failed[path][versions.pop(path)] += 1
        elif action == "OK" or action.startswith(("request error", "response error", "request cancelled")):
            if action == "OK":
                accepted.add(path)
                failed.pop(path, None)
                transfer_errors.discard(path)
            else:
                transfer_errors.add(path)
            sending.pop(path, None)
            versions.pop(path, None)
    repeated = sum(max(attempts.values()) >= 2 for attempts in failed.values())
    return {
        "files": len(targets),
        "delta": counts["delta"],
        "gzip": counts["gzip"],
        "http_500": counts["http_500"],
        "repeated_delta_500_files": repeated,
        "transfer_error_files": len(transfer_errors),
        "ok_files": len(accepted),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Корень синхронизации, содержащий .sync")
    parser.add_argument("manifest", type=Path, help="Манифест после поворота, пути окончательные")
    parser.add_argument("since", help="Начало интервала в формате core.log, например 61222-185848")
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.manifest, args.since)))
