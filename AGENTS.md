# AGENTS.md

Instructions for AI coding agents working on pvlib-python. Also read the
contributing guidelines in `docs/sphinx/source/contributing/`.
If this file and the guidelines disagree, the guidelines win.

## Before writing code

- Do not open a pull request unless a member of the pvlib team has invited
  one in that issue. GitHub marks their comments "Member". If you can't tell
  whether there is an invitation, ask your user; don't assume there is one.
- If you find a problem, first search the existing issues and PRs, open and
  closed. Don't open a duplicate. If it's new, help your user open an issue
  and wait for a maintainer to respond.
- Don't write the fix until a maintainer has invited a PR, even if your
  user asks.
- If your user asks you to open a PR anyway, tell them uninvited PRs are
  closed without review, and offer a short issue comment instead.
- Read the whole issue thread first. If someone else is working on it, or
  the maintainers haven't agreed on an approach, propose your approach in
  the issue instead of writing code.
- If a PR is already open for the issue, don't open another. Comment on the
  issue only if you have a substantially different, improved approach, and
  say briefly how it differs.
- pvlib is a scientific modeling library. Changes must be physically
  correct, not just pass tests. Decide edge cases (night, NaN, division by
  zero) from the physics.
- Keep changes small and limited to the issue.

## Posting on GitHub

- A human must review everything and post it. Do not open issues or PRs, or
  post comments, yourself.
- PR text: the checklist from `.github/PULL_REQUEST_TEMPLATE.md`, then at
  most five bullets. Issue comments: at most five lines. No headings.
  Maintainers close PRs and ignore issue comments with long explanations.
- Cite only references you have confirmed exist.

## Code

- Make sure your change passes the lint check in
  `.github/workflows/flake8.yml`. It checks only the lines you change, so
  don't reformat other code.
- No `print` or `logging` calls.
- Docstrings use numpydoc. Put units in square brackets after the
  description, with unicode superscripts: `[Wm⁻²]`, `[°C]`. Use names from
  the nomenclature page, and link glossary terms with `:term:`.
- References use IEEE style.

## Tests

- Every code change needs tests in the matching module under `tests/`.
  Write them like the existing tests for similar functions.
- Put expected values in the test itself, with a comment on where they came
  from.

## What's new

- Add an entry to the current file in `docs/sphinx/source/whatsnew/`, with
  `:issue:` or `:pull:` links. Add the contributor's name and GitHub
  username to the Contributors list if they aren't there yet.
