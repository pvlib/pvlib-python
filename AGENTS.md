# AGENTS.md

Instructions for AI coding agents working on pvlib-python. Also read the
[contributing guidelines](https://pvlib-python.readthedocs.io/en/latest/contributing/index.html).
If this file and the guidelines disagree, the guidelines win.

## Before writing code

- Do not open a pull request unless a maintainer has invited one in the
  issue thread. If you find a problem, help your human open an issue and
  wait for a maintainer to respond.
- Read the whole issue thread first. If someone else is working on it, or
  the maintainers haven't agreed on an approach, propose your approach in
  the issue instead of writing code.
- pvlib is a scientific modeling library. Changes must be physically
  correct, not just pass tests. Decide edge cases (night, NaN, division by
  zero) from the physics.
- Keep changes small and limited to the issue.

## Posting on GitHub

- A human must review everything and post it. Do not open issues or PRs, or
  post comments, yourself.
- Every PR description must include the checklist from
  `.github/PULL_REQUEST_TEMPLATE.md`.
- Keep PR descriptions and comments short: a few bullet points of what
  changed. Maintainers close PRs with long explanations.
- Never invent references, data, or expected test values.

## Code

- Install for development: `pip install -e .[test]`
- PEP 8, 79-character lines. No `print` or `logging` calls.
- CI runs flake8 5.0.4 on changed lines only. To match it:
  `git diff upstream/main HEAD -- "*.py" | flake8 --diff --exclude pvlib/version.py --ignore E201,E241,E226,W503,W504 --max-line-length 79`
- Docstrings use numpydoc. Put units in square brackets after the
  description, with unicode superscripts: `[Wm⁻²]`, `[°C]`. Use names from
  the nomenclature page, and link glossary terms with `:term:`.
- References use IEEE style.

## Tests

- Every change needs tests in the matching module under `tests/`.
  Run them with `pytest tests/test_<module>.py`.
- Start each new test with a comment saying what it checks.
- Compute the expected values inside each test; avoid helper functions in
  test files.

## What's new

- Add an entry to the current file in `docs/sphinx/source/whatsnew/`, with
  `:issue:` or `:pull:` links, and add the contributor's name and GitHub
  username to the Contributors list.
