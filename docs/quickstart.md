# Quick Start

## Train TRAIL on Saraiki (20 minutes, 1× GPU)

```bash
# 1. Download datasets
make download-data

# 2. Train TRAIL XLM-R, single seed
python scripts/train.py --config-name trail_xlmr_saraiki seed=42

# 3. Evaluate and print Trust Index
python scripts/evaluate.py --run trail_xlmr_saraiki_seed42 --split test
```

Expected final output:
```
Trust Index: 0.907  ECE: 0.06  Consistency: 0.90  Robustness: 0.88
```

## Use TRAIL in your own code

### Training loss

```python
import torch
from trail import TrailLoss

loss_fn = TrailLoss(
    lambda_align=1.0,   # cosine alignment weight
    lambda_calib=1.0,   # MMCE calibration weight
    lambda_ent=1.0,     # entropy regulariser weight
)

# logits: (N, K) model output
# labels: (N,) ground-truth labels
# src_repr: (M, d) Saraiki encoder representations
# tgt_repr: (M, d) parallel English encoder representations
output = loss_fn(logits, labels, src_repr, tgt_repr)
output.total.backward()

# Inspect individual components
print(output.as_dict())
# {'loss/total': 1.23, 'loss/task': 0.95, 'loss/align': 0.08,
#  'loss/calib': 0.12, 'loss/ent': -0.08}
```

### Trust Index

```python
from trail import TrustIndex
import numpy as np

ti = TrustIndex(weights=(1/3, 1/3, 1/3))

# From scalar components
score = ti(ece=0.06, consistency=0.90, robustness=0.88)
print(f"Trust Index: {score:.3f}")   # → 0.907

# From raw prediction arrays
result = ti.from_predictions(
    confidences=np.array([0.9, 0.7, 0.8, ...]),
    correctness=np.array([1.0, 0.0, 1.0, ...]),
    src_preds=[1, 0, 1, ...],
    tgt_preds=[1, 0, 1, ...],
    clean_preds=[1, 0, 1, ...],
    noisy_preds=[1, 1, 1, ...],
)
print(result.as_dict())
```

### Trust-Gated Inference

```python
from trail import TrustGatedPredictor
import numpy as np

# Wrap a trained model
predictor = TrustGatedPredictor(model=trained_model)

# Calibrate threshold from validation set predictions
predictor.calibrate_threshold(
    val_confidences=val_confs,    # (N,) float array
    val_labels=val_labels,        # (N,) int array
    min_coverage=0.80,
)

# Run inference with abstention
predictions, confidences, abstain_mask = predictor.predict(input_ids, attention_mask)

# Report coverage and selective accuracy
coverage = (~abstain_mask).float().mean()
print(f"Coverage: {coverage:.1%}")   # → 80.0%
```

## Reproduce All Paper Results

```bash
# Full reproduction (~12 hours, 4× A100)
make reproduce

# Quick smoke test (~1.5 hours, 1× GPU)
make reproduce-quick
```
