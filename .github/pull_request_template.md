## Description

Brief description of what this PR does and why.

Closes: #(issue number)

## Type of Change

- [ ] Bug fix (non-breaking change that fixes an issue)
- [ ] New feature (non-breaking change that adds functionality)
- [ ] New language / dataset
- [ ] Experiment / ablation results
- [ ] Documentation update
- [ ] CI / tooling change
- [ ] Breaking change (fix or feature that would cause existing functionality to change)

## Key Changes

- Changed `trail/losses/...` to ...
- Added `tests/unit/test_...` covering ...
- Updated `CHANGELOG.md`

## Testing

Describe the tests you ran to verify your changes:

```bash
make test-unit        # All unit tests pass
make test-integration # Integration tests pass
```

Test output (paste relevant section):
```
PASSED tests/unit/test_mmce.py::TestMMCELoss::test_mmce_zero_on_perfect_calibration
...
```

## Checklist

- [ ] `make lint` passes with zero warnings
- [ ] `make typecheck` passes with zero errors
- [ ] `make test-unit` passes with ≥90% coverage on modified modules
- [ ] `CHANGELOG.md` updated under `[Unreleased]`
- [ ] Docstrings added/updated for all new public functions
- [ ] No hardcoded paths, API keys, or secrets
- [ ] If adding a new config key: `configs/base/xlmr_base.yaml` updated

## Numerical Results (if applicable)

If this PR changes any reported metric values, fill in:

| Metric | Before | After | Expected change |
|---|---|---|---|
| ECE (XLM-R TRAIL) | 0.06 | ... | ... |
| Trust Index | 0.907 | ... | ... |
