# Log

Assumptions and decisions. Newest last.

- Scaffold: the brief references `CLAUDE.md`, but only the pasted brief was available, so the
  layout was taken from it. Module files under `src/aspects/` are docstring-only placeholders.
- Scaffold: first commit is on `main` as requested; later work goes on `feat/<module>` branches.
- Scaffold: runtime dependency versions use compatible ranges in `pyproject.toml`; exact pins
  (lock file) are not generated yet because nothing is installed beyond the dev tools.
- Scaffold: the pre-commit ruff hook rev is pinned to v0.5.7; it has not been run here
  because `pre-commit` is not installed in this environment.
