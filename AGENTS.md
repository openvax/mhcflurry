# AGENTS.md — mhcflurry

Guide for coding agents working in this repo. Read this before touching code.

---

## Golden Rules

1. **Never commit to `master` or `main`.** Always `git checkout -b <feature-branch>` before editing. Land via PR.
2. **Every PR bumps the version.** Even doc-only PRs — at minimum a patch bump in the package's `__init__.py` / `_version.py`.
3. **For an authorized release, "done" means merged AND released.** Follow the package release procedure in `CONTRIBUTING.md` and the model release procedure in `scripts/release/README.md`. Publishing a GitHub release triggers PyPI; pushing a tag alone does not. A review or release-preparation request does not authorize publication.
4. **File problems as issues, don't silently work around them.** If you hit a bug here or in a sibling openvax/pirl-unc repo, open a GitHub issue on the correct repo and link it from the PR.
5. **After a PR ships, look for the next block of work.** Read open issues across the relevant openvax repos, group by dependency + urgency. Prefer *foundational* changes that unblock multiple downstream improvements; otherwise chain the smallest independent improvements.

---

## Repo Shape (read before scripting)

- `develop.sh` — **source** this (`source develop.sh`) to create/activate `.venv` and editable-install. Do not `./develop.sh` (its venv activation won't persist).
- `lint.sh` — `ruff check mhcflurry/ test/` + `ty check --error-on-warning` on `mhcflurry/` (note: tests live in `test/`, singular).
- `test.sh` — runs `python -m pytest test/` (or forwards arguments to `python -m pytest "$@"`) so PyTorch can see MPS accelerators on macOS.
- `pyproject.toml` — packaging, Ruff, ty, and pytest configuration.
- `release-notes/<version>.md` — per-version release notes.

mhcflurry does not currently have `deploy.sh` or `format.sh`.

## Before Completing Any Task

Before telling the user a change is "complete":

1. **`./lint.sh`** — must pass (`ruff check` + `ty check --error-on-warning`)
2. **Run tests**: `./test.sh` (runs `python -m pytest test/`; extra args are forwarded to pytest). On macOS this matters: the generated `pytest` console script can hide PyTorch MPS accelerators. For the slow ML suite you may need downloaded models — see `docker/` or `.github/workflows/ci.yml`.
3. For a PR: **CI must be green on GitHub**, then merge, then release (see Golden Rule 3).

## Code Style

- Python 3.11+
- Lint: ruff (concise output) + `ty check --error-on-warning`
- Docstrings: numpy style
- Bugfixes include a regression test where feasible
- mhcflurry is a trained ML model system — be extremely cautious about changes that could alter predictions without a clear reason. Prediction-affecting changes need empirical validation, not just green tests.

---

## Workflow Orchestration

### 1. Upfront Planning
- For any non-trivial task (3+ steps or architectural): write a short spec first. If something goes sideways, STOP and re-plan — don't keep pushing.

### 2. Verification Before Done
- Never claim complete without proof: tests green, CI green, release tagged.
- For model or training changes: include before/after metrics on a held-out set.

### 3. Autonomous Bug Fixing
- Given a bug report: just fix it. Point at logs/errors/failing tests and resolve them without hand-holding.

### 4. Demand Elegance (Balanced)
- For non-trivial changes pause and ask "is there a more elegant way?" — skip for trivial fixes.
- Treat workarounds as bugs, not new abstractions. Rip out legacy paths decisively rather than accumulating special cases.

### 5. Issue Triage After Each Ship
- Close superseded/outdated issues as you notice them.
- New problems mid-task → file as issues (on the right repo, even if it's not this one), don't bury.

---

## Core Principles

- **Simplicity first.** Minimal diffs, minimal abstractions.
- **No laziness.** Find root causes; no temporary fixes, no empty-category fudges.
- **Minimal blast radius.** Touch only what the task requires.

## Scientific Domain Knowledge

- If a change touches immunology/genomics semantics, check primary sources (papers, UniProt, GenBank) before edits.
- If the code expresses a scientific model at odds with your understanding, flag it — don't silently "fix" it into something wrong.
- Use `mhcgnomes` for MHC allele parsing. Never `startswith("HLA-")` or other string hacks — alleles aren't always human.
