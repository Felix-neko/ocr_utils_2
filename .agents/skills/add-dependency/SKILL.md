---
name: add-dependency
description: Add, upgrade or remove a Python dependency with uv (runtime, dev or optional extra). Use whenever code needs a new third-party package or a package must be removed/upgraded.
---

# Add a dependency

1. Decide the kind of dependency:
   - needed by library code at runtime → `uv add <pkg>`
   - only for tests/tooling → `uv add --dev <pkg>`
   - heavy/optional backend (e.g. an OCR engine) → `uv add --optional <extra> <pkg>`
2. Prefer a lower bound only (`uv add "numpy>=2"`); uv writes it to `pyproject.toml` and updates `uv.lock`.
3. If the package has no inline types, add stubs (`uv add --dev types-<pkg>`) or a mypy override:
   ```toml
   [[tool.mypy.overrides]]
   module = ["somelib.*"]
   ignore_missing_imports = true
   ```
4. Run the full gate (see the `run-checks` skill).
5. Mention the new dependency and why it is needed in your summary to the user.

Remove: `uv remove <pkg>` (add `--dev` / `--optional <extra>` as appropriate).
Upgrade one package: `uv lock --upgrade-package <pkg> && uv sync`.

Never use `pip install`, `uv pip install`, or edit `uv.lock` manually — hooks will block it.
