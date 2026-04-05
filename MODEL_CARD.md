# Model Card: TRAIL XLM-RoBERTa (Saraiki)

## Model Description

**TRAIL** (Trust-Aware Representation and Alignment for Low-resource LLMs) is a fine-tuned XLM-RoBERTa-base model optimised for reliable NLP inference on Saraiki (`skr`), an Indo-Aryan language spoken by approximately 30 million people in Punjab and Sindh, Pakistan.

Unlike standard fine-tuning, TRAIL jointly optimises four objectives:

1. **Task loss** — standard cross-entropy on labelled Saraiki examples.
2. **Cosine alignment loss** — pulls Saraiki and English encoder representations into geometric proximity, improving cross-lingual transfer.
3. **MMCE calibration loss** — penalises confidence-accuracy mismatch, producing calibrated probability estimates.
4. **Entropy regulariser** — prevents overconfident probability collapse.

The result is a model whose expressed confidence is meaningfully correlated with its correctness, enabling reliable trust-gated inference.

| Property | Value |
|---|---|
| Base model | `FacebookAI/xlm-roberta-base` (270M parameters) |
| Training objective | TRAIL multi-objective loss |
| Languages | Saraiki (`skr`), English (`en`) |
| Tasks | Sentiment classification, Extractive QA, MT evaluation |
| Licence | Apache 2.0 |

---

## Intended Uses and Limitations

**Intended uses:**
- Reliable NLP inference on Saraiki text (sentiment, QA, MT evaluation).
- Research on calibration and cross-lingual alignment for low-resource languages.
- Trust-gated deployment where abstention on uncertain inputs is preferable to hallucination.

**Limitations and out-of-scope uses:**
- The model was trained on two Saraiki registers (Multani and Derawali). Performance on other regional varieties (Riasati, Thalee, Jafri, etc.) is untested and may be lower.
- All training data derives from English-language NLP benchmarks; cultural topics specific to Saraiki-speaking communities are underrepresented.
- This model should not be used as the sole decision-maker in high-stakes domains (medical, legal). Human oversight is required.
- The model is not designed for offensive content generation or surveillance.

---

## Training Data

- **Saraiki-Trust-Bench** (~665 training examples): question answering, sentiment classification, and machine translation tasks with noise and dialectal variants.
- **Parallel corpus**: 51k-sentence Saraiki-English parallel corpus from Mozilla Common Voice community data collection.

---

## Training Procedure

**Hyperparameters:**

| Parameter | Value |
|---|---|
| Base checkpoint | `FacebookAI/xlm-roberta-base` |
| Epochs | 5 |
| Batch size | 32 (effective, with gradient accumulation) |
| Learning rate | 2×10⁻⁵ (cosine decay, 10% warmup) |
| Weight decay | 0.01 |
| λ₁ (align) | 1.0 |
| λ₂ (calib) | 1.0 |
| λ₃ (ent) | 1.0 |
| MMCE kernel | Laplace (σ=0.4) |
| Hardware | 1× NVIDIA A100 40 GB |
| Training time | ~1.2 hours |
| Seeds | 42, 43, 44, 45, 46 (results averaged) |

---

## Evaluation Results

Results on Saraiki-Trust-Bench test set (averaged over 5 random seeds):

| Variant | Accuracy | ECE ↓ | Consistency ↑ | Robustness ↑ | Trust Index ↑ |
|---|---|---|---|---|---|
| No align (baseline) | 71.2 ± 0.4 | 0.18 ± 0.01 | 0.74 ± 0.02 | 0.76 ± 0.02 | 0.773 |
| Align only | 72.5 ± 0.3 | 0.16 ± 0.01 | 0.82 ± 0.02 | 0.78 ± 0.02 | 0.813 |
| **TRAIL (this model)** | **73.1 ± 0.3** | **0.06 ± 0.01** | **0.90 ± 0.01** | **0.88 ± 0.01** | **0.907** |

**Trust-gated inference at 80% coverage:** 88.2% selective accuracy vs. 81.0% for the uncalibrated baseline.

---

## How to Use

```python
from trail import TrustGatedPredictor
from trail.models import XLMRClassifier
from transformers import AutoTokenizer
import torch

# Load model
tokenizer = AutoTokenizer.from_pretrained("trail-nlp/trail-xlmr-saraiki")
predictor = TrustGatedPredictor.from_pretrained(
    checkpoint_path="trail-nlp/trail-xlmr-saraiki",
    model_class=XLMRClassifier,
)

# Tokenise Saraiki text
texts = ["ایہہ کتاب بہت چنگی اے", "ایہہ چیز بہت خراب اے"]
enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True)

# Trust-gated inference
predictions, confidences, abstain_mask = predictor.predict(
    enc["input_ids"], enc["attention_mask"]
)

for text, pred, conf, abstained in zip(texts, predictions, confidences, abstain_mask):
    if abstained:
        print(f"  [{text}] → ABSTAIN (confidence={conf:.2%})")
    else:
        label = "Positive" if pred == 1 else "Negative"
        print(f"  [{text}] → {label} (confidence={conf:.2%})")
```

---

## Bias, Risks, and Ethical Considerations

**Dialect equity:** The trust-gated inference rule may abstain more frequently on Saraiki dialects not represented in the training data (Riasati, Thalee, etc.), potentially disproportionately silencing speakers of those varieties. We recommend monitoring per-dialect coverage rates at deployment.

**Cultural bias:** Training data derives from English-language NLP benchmarks; cultural content specific to Saraiki-speaking communities is absent. The model should not be used as an authoritative source on Saraiki culture, history, or regional affairs.

**Confidence calibration:** TRAIL improves calibration substantially but does not guarantee it. Confidence scores are probabilistic estimates, not certainty guarantees.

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

Apache License 2.0. See [LICENSE](LICENSE) for full terms.
