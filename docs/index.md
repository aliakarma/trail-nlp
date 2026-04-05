# TRAIL: Trust-Aware Cross-Lingual Alignment

**TRAIL** is a principled multi-objective training framework that jointly optimises cross-lingual representation alignment and probabilistic calibration for large language models in low-resource language settings.

## The Problem

LLMs deployed on low-resource languages like Saraiki, Sindhi, and Pashto suffer from two compounding failures:

1. **Miscalibration** — confidence scores do not reflect actual accuracy. A model that outputs 90% confidence is only correct 70% of the time.
2. **Cross-lingual brittleness** — representations learned for English do not transfer faithfully to low-resource language inputs.

## The Solution

TRAIL trains a model to simultaneously:

- Align source-language and English encoder representations (cosine alignment loss)
- Calibrate confidence scores against empirical accuracy (MMCE loss)
- Prevent overconfident probability collapse (entropy regulariser)

The result: a model whose confidence is a reliable signal for abstention, enabling **trust-gated inference** that achieves 88.2% selective accuracy at 80% coverage (vs. 81.0% for an uncalibrated baseline).

## Key Results

| Model | ECE ↓ | Consistency ↑ | Trust Index ↑ |
|---|---|---|---|
| XLM-R No align | 0.18 | 0.74 | 0.773 |
| XLM-R TRAIL | **0.06** | **0.90** | **0.907** |
| LLaMA-7B No align | 0.15 | 0.76 | 0.803 |
| LLaMA-7B TRAIL | **0.05** | **0.91** | **0.917** |

> **66.7% relative ECE reduction** with negligible accuracy degradation.

## In Three Lines

```python
from trail import TrailLoss, TrustIndex, TrustGatedPredictor

loss = TrailLoss(lambda_align=1.0, lambda_calib=1.0, lambda_ent=1.0)
ti = TrustIndex()(ece=0.06, consistency=0.90, robustness=0.88)  # → 0.907
```

## Quick Navigation

- [**Installation**](installation.md) — get started in 2 minutes
- [**Quick Start**](quickstart.md) — train and evaluate in one command
- [**Methodology**](methodology.md) — the math behind TRAIL
- [**Datasets**](datasets.md) — Saraiki-Trust-Bench and evaluation datasets
- [**Experiments**](experiments.md) — reproduce paper results
- [**API Reference**](api/losses.md) — full code documentation
