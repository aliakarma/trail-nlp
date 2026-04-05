# TRAIL: Trust-Aware Cross-Lingual Alignment for Reliable LLMs in Low-Resource Languages

[![CI](https://github.com/trail-nlp/trail-nlp/actions/workflows/ci.yml/badge.svg)](https://github.com/trail-nlp/trail-nlp/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/trail-nlp/trail-nlp/branch/main/graph/badge.svg)](https://codecov.io/gh/trail-nlp/trail-nlp)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![HuggingFace Models](https://img.shields.io/badge/🤗-Models-yellow)](https://huggingface.co/trail-nlp)
[![HuggingFace Dataset](https://img.shields.io/badge/🤗-Dataset-orange)](https://huggingface.co/datasets/trail-nlp/saraiki-trust-bench)

---

## TL;DR

Large language models are both miscalibrated and brittle for low-resource languages like Saraiki, Sindhi, and Pashto. TRAIL jointly optimises cross-lingual alignment, probabilistic calibration, and entropy regularisation in a single fine-tuning objective, reducing Expected Calibration Error by over 66% (0.18 → 0.06 for XLM-R) while improving cross-lingual consistency by 16 percentage points. To use a TRAIL-trained model with trust-gated inference in three lines:

```python
from trail import TrustGatedPredictor
predictor = TrustGatedPredictor.from_pretrained("trail-nlp/trail-xlmr-saraiki")
predictions, confidences, abstain_mask = predictor.predict(input_ids, attention_mask)
```

---

## Abstract

Large language models (LLMs) have achieved impressive performance on high-resource NLP benchmarks, yet their deployment in low-resource language settings remains limited by two compounding deficiencies: poor cross-lingual transfer fidelity and systematic miscalibration. Miscalibrated models produce confidence scores that are systematically inconsistent with empirical accuracy — a critical failure mode in high-stakes applications where expressed uncertainty must be trusted. These problems intensify in low-resource languages such as Saraiki, Sindhi, and Pashto, where data scarcity constrains both the learning signal and the diagnostic evaluation.

We introduce **TRAIL** (Trust-Aware Representation and Alignment for Low-resource LLMs), a principled multi-objective training framework that jointly addresses cross-lingual representation alignment and probabilistic calibration. TRAIL augments the standard task loss with three theoretically motivated auxiliary terms: (i) a *cosine alignment loss*; (ii) a *differentiable calibration surrogate* (MMCE); and (iii) an *entropy regulariser*. We further introduce a *Trust Index* (TI) and a *trust-gated inference* rule. Experiments with XLM-RoBERTa and LLaMA-7B demonstrate >66% ECE reduction with negligible accuracy degradation, generalising to Sindhi and Pashto.

---

## Key Results

### Table 1 — Saraiki Tasks (QA + Sentiment + MT, averaged over 5 seeds)

| Model | Variant | Accuracy | ECE ↓ | Consistency ↑ | Robustness ↑ | Trust Index ↑ |
|---|---|---|---|---|---|---|
| XLM-R | No align | 71.2 ± 0.4 | 0.18 ± 0.01 | 0.74 ± 0.02 | 0.76 ± 0.02 | 0.773 |
| XLM-R | Align only | 72.5 ± 0.3 | 0.16 ± 0.01 | 0.82 ± 0.02 | 0.78 ± 0.02 | 0.813 |
| XLM-R | **TRAIL** | **73.1 ± 0.3** | **0.06 ± 0.01** | **0.90 ± 0.01** | **0.88 ± 0.01** | **0.907** |
| LLaMA-7B | No align | 74.8 ± 0.5 | 0.15 ± 0.01 | 0.76 ± 0.02 | 0.80 ± 0.02 | 0.803 |
| LLaMA-7B | Align only | 75.2 ± 0.4 | 0.12 ± 0.01 | 0.83 ± 0.02 | 0.82 ± 0.02 | 0.843 |
| LLaMA-7B | **TRAIL** | **75.5 ± 0.3** | **0.05 ± 0.00** | **0.91 ± 0.01** | **0.89 ± 0.01** | **0.917** |

### Table 2 — Generalisation (XLM-R, QA + Sentiment)

| Language | Variant | ECE ↓ | Δ Consistency ↑ |
|---|---|---|---|
| Pashto | No align | 0.20 | — |
| Pashto | **TRAIL** | **0.07** | **+15 pp** |
| Sindhi | No align | 0.17 | — |
| Sindhi | **TRAIL** | **0.08** | **+12 pp** |

---

## Installation

### Option A: pip (recommended)

```bash
git clone https://github.com/trail-nlp/trail-nlp.git
cd trail-nlp
pip install -e .
```

### Option B: conda

```bash
git clone https://github.com/trail-nlp/trail-nlp.git
cd trail-nlp
conda env create -f environment.yml
conda activate trail
pip install -e .
```

### Verify installation

```bash
python -c "from trail import TrailLoss, TrustIndex, TrustGatedPredictor; print('OK')"
make test-unit
```

---

## Quick Start

### Training

```bash
# Train TRAIL (XLM-R) on Saraiki-Trust-Bench — 1x A100, ~1.2 hours
python scripts/train.py --config-name trail_xlmr_saraiki seed=42

# Evaluate and print Trust Index
python scripts/evaluate.py --run trail_xlmr_saraiki_seed42 --split test
```

### Using TRAIL in your own code

```python
import torch
from trail import TrailLoss, TrustIndex, TrustGatedPredictor

# ── Loss ──────────────────────────────────────────────────────────────
loss_fn = TrailLoss(
    lambda_align=1.0,
    lambda_calib=1.0,
    lambda_ent=1.0,
    mmce_kernel="laplace",
    mmce_sigma=0.4,
)

# logits: (N, K); labels: (N,); src_repr/tgt_repr: (M, d)
output = loss_fn(logits, labels, src_repr, tgt_repr)
output.total.backward()
print(f"Total: {output.total:.4f} | Task: {output.task:.4f} | "
      f"Align: {output.align:.4f} | Calib: {output.calib:.4f} | "
      f"Ent: {output.ent:.4f}")

# ── Trust Index ───────────────────────────────────────────────────────
ti = TrustIndex(weights=(1/3, 1/3, 1/3))
score = ti(ece=0.06, consistency=0.90, robustness=0.88)
print(f"Trust Index: {score:.3f}")   # → 0.907

# ── Trust-Gated Inference ─────────────────────────────────────────────
predictor = TrustGatedPredictor(model=my_trained_model)
predictor.calibrate_threshold(val_confidences, val_labels, min_coverage=0.80)

predictions, confidences, abstain_mask = predictor.predict(input_ids, attention_mask)
print(f"Coverage: {(~abstain_mask).float().mean():.2%}")
```

---

## Reproducing Paper Results

To reproduce all numbers in Tables 1 and 2 exactly (requires 4×A100 40 GB, ~12 hours):

```bash
# Step 0: download all datasets
make download-data

# Step 1: run all experiments and aggregate
make reproduce

# Results are written to outputs/results/
cat outputs/results/table1.json
cat outputs/results/table2_pashto.json
cat outputs/results/table2_sindhi.json
```

For a quick smoke-test (1 seed, XLM-R only, ~1.5 hours, 1×GPU):

```bash
make reproduce-quick
```

---

## Project Structure

```
trail-nlp/
├── trail/               # Core library
│   ├── losses/          # TrailLoss, MMCELoss, AlignmentLoss, EntropyRegulariser
│   ├── metrics/         # ECE, Consistency, Robustness, TrustIndex
│   ├── inference/       # TrustGatedPredictor
│   ├── models/          # XLMRClassifier, LlamaLoraClassifier
│   ├── data/            # TrailDataset, TrailCollator, CharacterNoisePipeline
│   └── training/        # Trainer, Callbacks
├── scripts/             # train.py, evaluate.py, download_data.py, reproduce_paper.sh
├── configs/             # Hydra YAML configs (base + experiments + sweep)
├── data/
│   └── saraiki_trust_bench/   # QA, Sentiment, MT benchmark (~950 examples)
├── tests/               # unit/, integration/, regression/
├── notebooks/           # 5 analysis notebooks
└── docs/                # MkDocs documentation site
```

---

## Datasets

| Dataset | Task | Languages | Licence | HuggingFace ID |
|---|---|---|---|---|
| Saraiki-Trust-Bench | QA, Sentiment, MT | Saraiki, English | CC-BY 4.0 | `trail-nlp/saraiki-trust-bench` |
| PAWS-X | Paraphrase ID | 7 languages | Apache 2.0 | `google-research-datasets/paws-x` |
| MultiNLI | NLI | English | CC-BY 4.0 | `nyu-mll/multi_nli` |
| XCOPA | Commonsense | 11 languages | CC-BY-SA 4.0 | `cambridgeltl/xcopa` |
| TyDiQA | Extractive QA | 11 languages | Apache 2.0 | `google-research-datasets/tydiqa` |
| Flores-200 | MT | 200 languages | CC-BY-SA 4.0 | `facebook/flores` |
| MASSIVE | Intent classification | 51 languages | CC-BY 4.0 | `AmazonScience/massive` |
| SST-2 | Sentiment | English | Research only | `stanfordnlp/sst2` |

---

## Citation

```bibtex
@inproceedings{trail2025,
  title     = {{TRAIL}: Trust-Aware Cross-Lingual Alignment for Reliable
               Large Language Models in Low-Resource Languages},
  author    = {Anonymous Author(s)},
  booktitle = {Proceedings of the Annual Meeting of the Association for
               Computational Linguistics (ACL)},
  year      = {2025},
  url       = {https://arxiv.org/abs/2501.00001},
}
```

---

## Licence

This codebase is released under the [Apache License 2.0](LICENSE).
Saraiki-Trust-Bench is released under [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/).

---

## Acknowledgements

We thank the bilingual annotators who contributed to Saraiki-Trust-Bench and
the Mozilla Common Voice community for providing the Saraiki-English parallel
corpus. Compute was provided by [Institution Name] HPC cluster.
