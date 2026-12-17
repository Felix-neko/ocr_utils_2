---
name: new-module
description: Add a new module or subpackage to the ocr_utils_2 library with its public API, docstrings and tests. Use when implementing a new utility/feature area in src/ocr_utils_2.
---

# Add a new module

1. Create `src/ocr_utils_2/<name>.py` (or a subpackage `src/ocr_utils_2/<name>/__init__.py`).
   - Module docstring: one line on what it is for.
   - Fully typed public functions with Google-style docstrings; private helpers start with `_`.
   - Absolute imports: `from ocr_utils_2.<other> import ...`.
2. If it is part of the public API, re-export it from `src/ocr_utils_2/__init__.py` and add it to `__all__`.
3. Add `tests/test_<name>.py` (see the `write-tests` skill) covering normal cases, edge cases and errors.
4. If a third-party package is needed, use the `add-dependency` skill.
5. Run the `run-checks` skill; everything must be green.
