# Changelog

All notable changes to TRAIL are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.0.0] — 2025-01-01

### Added
- **TRAIL multi-objective loss** (`trail/losses/trail_loss.py`): joint task,
  alignment, calibration, and entropy objectives.
- **MMCE calibration surrogate** (`trail/losses/mmce.py`): differentiable
  calibration loss via Maximum Mean Calibration Error (Kumar et al., 2018).
- **Cosine alignment loss** (`trail/losses/alignment.py`): cross-lingual
  representation alignment without negative sampling.
- **Entropy regulariser** (`trail/losses/entropy_reg.py`): prevents
  overconfident probability collapse.
- **Trust Index** (`trail/metrics/trust_index.py`): composite reliability
  metric aggregating ECE, cross-lingual consistency, and noise robustness.
- **Trust-Gated Predictor** (`trail/inference/trust_gated.py`): inference-time
  abstention with automatic threshold calibration.
- **XLM-RoBERTa classifier** (`trail/models/xlmr_classifier.py`): encoder with
  task head and alignment-layer extraction.
- **LLaMA-7B LoRA wrapper** (`trail/models/llama_lora.py`): causal LM adapter
  with mean-pool representation extraction.
- **Saraiki-Trust-Bench** (`data/saraiki_trust_bench/`): ~950 examples across
  QA, sentiment, and MT with noise and dialect variants.
- **Training script** (`scripts/train.py`): Hydra-based full training pipeline.
- **Evaluation script** (`scripts/evaluate.py`): metric computation + JSON output.
- **Reproduction script** (`scripts/reproduce_paper.sh`): one-command paper
  reproduction (Table 1 and Table 3).
- **Data download script** (`scripts/download_data.py`): automated download of
  all 7 real-world evaluation datasets.
- **GitHub Actions CI/CD**: lint, typecheck, unit tests on every PR; release
  workflow on version tags; weekly reproduction smoke test.
- **Full documentation site** (`docs/`): MkDocs Material with API reference.
- **5 analysis notebooks** (`notebooks/`): data exploration, training walkthrough,
  calibration analysis, trust-gated inference demo, generalisation analysis.
- Supports Sindhi and Pashto generalisation experiments.

### Technical
- Python 3.10+; PyTorch 2.1.2; Transformers 4.40.1.
- Hydra 1.3.2 for config composition.
- Weights & Biases for experiment tracking.
- ≥90\% test coverage on core modules.

---

## [Unreleased]

_No changes yet._
