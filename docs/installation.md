# Installation

## Requirements

- Python 3.10 or 3.11
- PyTorch 2.1+ (CUDA 12.1 recommended for GPU training)
- 8 GB RAM minimum; 40 GB GPU VRAM for LLaMA experiments

## Option A — pip (recommended)

```bash
git clone https://github.com/trail-nlp/trail-nlp.git
cd trail-nlp
pip install -e .
```

## Option B — conda

```bash
git clone https://github.com/trail-nlp/trail-nlp.git
cd trail-nlp
conda env create -f environment.yml
conda activate trail
pip install -e .
```

## Option C — Docker

```bash
docker pull ghcr.io/trail-nlp/trail-nlp:latest
docker run --gpus all -it ghcr.io/trail-nlp/trail-nlp:latest bash
```

## Development Install

```bash
pip install -e ".[dev]"
pre-commit install   # enables ruff, mypy, nbstripout hooks
```

## Verify Installation

```bash
python -c "from trail import TrailLoss, TrustIndex, TrustGatedPredictor; print('OK')"
make test-unit       # runs all CPU unit tests (~30 seconds)
```

Expected output:

```
PASSED tests/unit/test_mmce.py::TestMMCELoss::test_mmce_zero_on_perfect_calibration
PASSED tests/unit/test_trail_loss.py::TestTrailLoss::test_components_sum_to_total
...
85 passed in 28.4s
```
