"""Проверки восстановления загрузки RAF на временном дереве с подменой клиента."""

import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / ".agents/skills/raf-orientation/scripts"


def test_uploads_follow_paths_retries_and_log_rotation(tmp_path: Path) -> None:
    root = tmp_path / "Диск"
    logs = root / ".sync"
    logs.mkdir(parents=True)
    first = "ЛГ/один/DSCF0001.RAF"
    second = "ЛГ/два/DSCF0001.RAF"
    manifest = tmp_path / "after.tsv"
    manifest.write_text("".join(f"{'a' * 32}\t{root / path}\n" for path in (first, second)))
    attempt = (
        f'61222-183001.001 PUT "{first}" looking for a delta from 1111 to 2222\n'
        f'61222-183001.002 PUT "{first}" delta\n'
        f'61222-183001.003 PUT "{first}" 500\n'
    )
    with gzip.open(logs / "core-1.log.gz", "wt") as archive:
        archive.write(attempt.replace("183001", "175959") + attempt)
        archive.write(attempt.replace("183001", "183002").replace("2222", "3333"))
    (logs / "core.log").write_text(
        attempt.replace("183001", "183003")
        + f'61222-183004.000 PUT "{second}" gzip\n'
        + f'61222-183004.100 DIGEST "{first}" OK\n'
        + '61222-183004.200 PUT "другое/DSCF0001.RAF" 500\n'
        + f'61222-183005.000 PUT "{second}" OK\n'
        + f'61222-183006.000 PUT "{second}" OK\n'
    )
    script = SCRIPTS / "uploads.py"
    result = subprocess.run(
        [sys.executable, script, root, manifest, "61222-180000"], check=True, capture_output=True, text=True
    )
    stats = json.loads(result.stdout)
    assert stats["files"] == 2
    assert stats["delta"] == stats["http_500"] == 3
    assert stats["repeated_delta_500_files"] == 1
    assert stats["gzip"] == 1
    assert stats["ok_files"] == 1


def test_uploads_resolve_errors_only_on_matching_put_ok(tmp_path: Path) -> None:
    logs = tmp_path / ".sync"
    logs.mkdir()
    manifest = tmp_path / "after.tsv"
    manifest.write_text("".join(f"{'a' * 32}\t{tmp_path / name}\n" for name in ("a.RAF", "b.RAF")))
    actions = [
        'PUT "a.RAF" looking for a delta from aa to bb',
        'PUT "a.RAF" delta',
        'PUT "a.RAF" 500',
    ] * 2
    actions += [
        'PUT "a.RAF" response error ("2, End of file")',
        'PUT "b.RAF" request error ("125, Operation canceled")',
        'PUT "a.RAF" gzip',
        'PUT "a.RAF" 50020352 / 86583296',
        'PUT "a.RAF" OK',
        'DIGEST "b.RAF" OK',
    ]
    (logs / "core.log").write_text("".join(f"61222-183001.{i:03d} {action}\n" for i, action in enumerate(actions)))
    args = (sys.executable, SCRIPTS / "uploads.py", tmp_path, manifest, "61222-183000")
    stats = json.loads(subprocess.check_output(args, text=True))
    assert stats["http_500"] == 2
    assert stats["repeated_delta_500_files"] == 0
    assert stats["transfer_error_files"] == 1
    assert stats["ok_files"] == 1


@pytest.fixture
def disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "Яндекс Диск"
    (root / ".sync").mkdir(parents=True)
    (root / ".sync/~digest-035").write_bytes(b"cache")
    (root / ".sync/~digest-034").write_bytes(b"other")
    shutil.copyfile(SCRIPTS / "backup-digest.sh", tmp_path / "backup-digest.sh")
    for name, body in {
        "yandex-disk": 'test "$1" = status || exit 2\necho "${STATE:-Error: daemon not started}"\nexit 1',
        "pgrep": 'exit "${PGREP_STATUS:-1}"',
    }.items():
        stub = tmp_path / name
        stub.write_text(f"#!/bin/sh\n{body}\n")
        stub.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.delenv("STATE", raising=False)
    monkeypatch.delenv("PGREP_STATUS", raising=False)
    return root


def run_backup(root: Path, name: str = "~digest-035", *, changed: bool = False) -> subprocess.CompletedProcess[str]:
    script = root.parent / "backup-digest.sh"
    stat = (root / ".sync" / name).lstat()
    fingerprint = f"{stat.st_dev}:{stat.st_ino}:{stat.st_size}"
    if changed:
        (root / ".sync" / name).write_bytes(b"changed")
    return subprocess.run(["bash", script, root, name, fingerprint], capture_output=True, text=True, check=False)


def test_backup_preserves_previous_copy_and_other_digests(disk: Path) -> None:
    source = disk / ".sync/~digest-035"
    inode = source.stat().st_ino
    result = run_backup(disk)
    assert result.returncode == 0, result.stderr
    saved = Path(result.stdout.strip())
    assert saved.parent.parent == disk.parent
    assert saved.stat().st_ino == inode
    assert not source.exists()
    source.write_bytes(b"replacement")
    again = run_backup(disk)
    assert again.returncode == 0, again.stderr
    assert Path(again.stdout.strip()).read_bytes() == b"replacement"
    assert saved.read_bytes() == b"cache"
    assert (disk / ".sync/~digest-034").read_bytes() == b"other"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("STATE", "Synchronization core status: error"),
        ("STATE", "Error: daemon not started\nSynchronization core status: busy"),
        ("STATE", "Error: unknown"),
        ("PGREP_STATUS", "0"),
        ("PGREP_STATUS", "2"),
    ],
)
def test_backup_requires_confirmed_stop(disk: Path, monkeypatch: pytest.MonkeyPatch, key: str, value: str) -> None:
    monkeypatch.setenv(key, value)
    assert run_backup(disk).returncode != 0
    assert (disk / ".sync/~digest-035").read_bytes() == b"cache"


def test_backup_rejects_changed_cache_symlinks_and_database(disk: Path) -> None:
    source = disk / ".sync/~digest-035"
    assert run_backup(disk, changed=True).returncode != 0
    assert source.read_bytes() == b"changed"
    database = disk / ".sync/~db_common"
    database.write_bytes(b"db")
    assert run_backup(disk, database.name).returncode != 0
    link = disk / ".sync/~digest-036"
    link.symlink_to(database)
    assert run_backup(disk, link.name).returncode != 0
    assert link.is_symlink()
    assert database.read_bytes() == b"db"
