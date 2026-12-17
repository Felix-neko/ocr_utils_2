---
name: write-tests
description: Write or extend pytest tests following this project's conventions (fixtures, parametrize, tmp_path, tests/data). Use when adding a feature, fixing a bug (regression test first), or when asked to improve test coverage.
---

# Write tests

- Location: `tests/test_<module>.py` mirroring `src/ocr_utils_2/<module>.py`. No `__init__.py` in `tests/`.
- Style: plain functions, plain `assert`, full type hints (`def test_x(tmp_path: Path) -> None:`).
- Tables of cases → `@pytest.mark.parametrize("value, expected", [...])`, add `ids=` when cases are not obvious.
- Errors → `with pytest.raises(ValueError, match="..."):`.
- Files → `tmp_path`; static fixtures (sample images, expected text) → `tests/data/`, accessed via the
  `data_dir` fixture from `tests/conftest.py`. Keep binary fixtures small (< 200 KB).
- Shared setup → fixtures in `tests/conftest.py`, not module-level globals.
- Things that need an external engine/binary → skip cleanly:
  `pytest.importorskip("pytesseract")` or `@pytest.mark.skipif(shutil.which("tesseract") is None, reason=...)`.
  Register any new marker in `[tool.pytest.ini_options] markers` (`--strict-markers` is on).
- Bug fix workflow: write the failing test first, see it fail (`uv run pytest path::test -x`), then fix.
- Tests must be independent and runnable one by one from PyCharm (the user debugs individual tests).

Finish with the `run-checks` skill.
