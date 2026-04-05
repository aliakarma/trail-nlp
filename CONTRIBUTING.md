# Contributing to TRAIL

Thank you for your interest in contributing. This document explains the
development workflow, coding standards, and processes for adding new components.

---

## Table of Contents

1. [Development Setup](#1-development-setup)
2. [Branch and Commit Conventions](#2-branch-and-commit-conventions)
3. [Running the Test Suite](#3-running-the-test-suite)
4. [Pull Request Process](#4-pull-request-process)
5. [Adding a New Language](#5-adding-a-new-language)
6. [Adding a New Baseline](#6-adding-a-new-baseline)
7. [Adding a New Loss Term](#7-adding-a-new-loss-term)
8. [Code Standards](#8-code-standards)

---

## 1. Development Setup

```bash
# Fork and clone
git clone https://github.com/<your-username>/trail-nlp.git
cd trail-nlp

# Create a virtual environment
python -m venv .venv && source .venv/bin/activate   # or: conda env create -f environment.yml

# Install in editable mode with dev dependencies
make install-dev
```

Verify the setup with:

```bash
make check        # lint + typecheck
make test-unit    # unit tests (CPU only, ~30 seconds)
```

---

## 2. Branch and Commit Conventions

**Branch names:**

| Type | Pattern | Example |
|---|---|---|
| New feature | `feature/<short-description>` | `feature/add-mmd-kernel` |
| Bug fix | `fix/<issue-number>-<description>` | `fix/42-mmce-gradient-nan` |
| Experiment | `experiment/<description>` | `experiment/urdu-generalisation` |
| Documentation | `docs/<description>` | `docs/add-quickstart-notebook` |

**Commit messages** follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add RBF kernel option to MMCELoss
fix: correct ECE bin boundary off-by-one error
docs: add Sindhi generalisation notebook
test: add MMCE gradient flow test
chore: pin bert-score to 0.3.13
```

Never commit directly to `main`. All changes go through a pull request.

---

## 3. Running the Test Suite

```bash
make test-unit          # fast CPU tests — run before every commit
make test-integration   # requires model download — run before PR
make test-regression    # checks paper numbers — run before tagging a release
make test               # all non-GPU tests with coverage report
```

A GPU is not required for unit tests. Integration tests will download small
model checkpoints (~300 MB) on first run. Mark GPU-only tests with
`@pytest.mark.gpu`.

To run a single test:

```bash
pytest tests/unit/test_mmce.py::test_mmce_zero_on_perfect_calibration -v
```

---

## 4. Pull Request Process

1. Open an issue describing the change before starting work on non-trivial features.
2. Create a branch from the latest `main`.
3. Implement the change with tests and docstrings.
4. Run `make check && make test-unit` locally and confirm both pass.
5. Update `CHANGELOG.md` under `[Unreleased]`.
6. Open a pull request using the PR template (`.github/pull_request_template.md`).
7. At least one review approval is required before merge.
8. CI must be green (lint + typecheck + unit tests) before merge is allowed.

---

## 5. Adding a New Language

To add Urdu (for example):

1. **Create parallel data** in `data/raw/urdu/` following the JSONL schema in
   `data/saraiki_trust_bench/README.md`.
2. **Add a download function** in `scripts/download_data.py`:
   ```python
   def download_urdu(output_dir: Path) -> None:
       ds = load_dataset("your-hf-org/urdu-parallel-corpus")
       ...
   ```
3. **Add experiment configs** in `configs/experiments/`:
   ```
   trail_xlmr_urdu.yaml
   noalign_xlmr_urdu.yaml
   ```
   extending `base/xlmr_base.yaml` and setting `data.language: urdu`.
4. **Add a generalisation test** in `tests/regression/test_paper_numbers.py`
   for the new language.
5. **Update `docs/datasets.md`** with the language description.

No changes to core `trail/` code are needed.

---

## 6. Adding a New Baseline

1. Add the baseline config in `configs/experiments/` with the appropriate
   `loss.lambda_*` values set to 0.
2. Add an entry to `PAPER_RESULTS` in `tests/regression/test_paper_numbers.py`
   once results are obtained.
3. Update Table 1 in the README and `docs/experiments.md`.

---

## 7. Adding a New Loss Term

1. Create `trail/losses/my_loss.py` implementing `nn.Module` with a `forward`
   method that returns a scalar tensor. Follow the interface of `mmce.py`.
2. Register it in `trail/losses/registry.py`.
3. Add the weight `lambda_my_loss: 0.0` to `configs/base/xlmr_base.yaml`.
4. Add the term to `TrailLoss.forward()` in `trail/losses/trail_loss.py`.
5. Add `loss.my_loss` to the `TrailLossOutput` dataclass.
6. Write unit tests in `tests/unit/test_my_loss.py` covering: zero on trivial
   input, positive on non-trivial input, gradient flow.

---

## 8. Code Standards

- All public functions and classes require Google-style docstrings.
- All function signatures must be fully type-annotated (`from __future__ import annotations`).
- No `print()` in `trail/` — use `trail.utils.logging.get_logger(__name__)`.
- Tensor shapes documented in every docstring as `(batch_size, seq_len, hidden_dim)`.
- No magic numbers — define constants at module level with `UPPER_SNAKE_CASE` names.
- No mutable default arguments — use `None` and assign inside the function body.
- GPU tensors must be moved to CPU before calling `.numpy()`.
