---
name: Bug Report
about: Report a bug in the TRAIL codebase
title: "[BUG] "
labels: bug
assignees: ""
---

## Bug Description

A clear and concise description of the bug.

## Environment

```
Python version: (python --version)
PyTorch version: (python -c "import torch; print(torch.__version__)")
Transformers version: (python -c "import transformers; print(transformers.__version__)")
TRAIL version: (python -c "import trail; print(trail.__version__)")
CUDA available: (python -c "import torch; print(torch.cuda.is_available())")
OS: (uname -a)
```

## Minimal Reproduction

```python
# Paste minimal code that reproduces the bug here
from trail import TrailLoss
...
```

## Expected Behaviour

What you expected to happen.

## Actual Behaviour

What actually happened. Include the full traceback:

```
Traceback (most recent call last):
  ...
```

## Metric Values (if applicable)

If this is a numerical bug, paste the relevant metric values:

| Metric | Expected | Actual |
|---|---|---|
| ECE | 0.06 | ... |
| Trust Index | 0.907 | ... |

## Additional Context

Any other context, dataset, or config details.
