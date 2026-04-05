# Datasets

## Saraiki-Trust-Bench (Primary Benchmark)

The primary evaluation benchmark created for this paper. See [DATASET_CARD.md](../DATASET_CARD.md) for full details.

**Download:**
```bash
python scripts/download_data.py --dataset sst2 paws_x  # quick test datasets
make download-data                                       # all datasets
```

**Load directly:**
```python
from datasets import load_dataset
ds = load_dataset("trail-nlp/saraiki-trust-bench", "sentiment")
```

---

## External Evaluation Datasets

| Dataset | Task | Languages | Licence | Used for |
|---|---|---|---|---|
| SST-2 | Sentiment | EN | Research only | ECE regression test (published ECE ≈ 0.04) |
| PAWS-X | Paraphrase ID | 7 langs | Apache 2.0 | Alignment loss unit tests |
| MultiNLI | NLI (3-class) | EN | CC-BY 4.0 | Calibration integration tests |
| XCOPA | Commonsense | 11 langs | CC-BY-SA 4.0 | Low-resource generalisation proxy |
| TyDiQA | Extractive QA | 11 langs | Apache 2.0 | QA pipeline integration tests |
| Flores-200 | MT | 200 langs | CC-BY-SA 4.0 | Sindhi & Pashto generalisation |
| MASSIVE | Intent class. | 51 langs | CC-BY 4.0 | Unicode safety tests (Urdu/Arabic script) |

### Why these datasets?

- **SST-2**: Published ECE values from Guo et al. (2017) provide a numerical ground truth for testing the ECE implementation.
- **PAWS-X**: Parallel English-German pairs test the alignment loss without requiring Saraiki data.
- **Flores-200**: The only public parallel corpus covering Sindhi (`snd_Arab`) and Pashto (`pbt_Arab`) at evaluation scale.
- **MASSIVE**: Urdu (`ur-PK`) uses the same Arabic script as Saraiki; ideal for testing Unicode boundary safety in the noise pipeline.

---

## Data Directory Structure

```
data/
├── raw/                        # Downloaded raw data (gitignored)
│   ├── sst2/
│   ├── paws_x/
│   ├── multinli/
│   ├── xcopa/
│   ├── tydiqa/
│   ├── flores/
│   └── massive/
├── processed/                  # Tokenised cache (gitignored)
└── saraiki_trust_bench/        # Benchmark (version-controlled)
    ├── README.md
    ├── checksums.md5
    ├── ocr_confusion.json
    ├── qa/
    │   ├── train.jsonl  (210 examples)
    │   ├── dev.jsonl    (45 examples)
    │   └── test.jsonl   (45 examples)
    ├── sentiment/
    │   ├── train.jsonl  (140 examples)
    │   ├── dev.jsonl    (30 examples)
    │   └── test.jsonl   (30 examples)
    └── mt/
        ├── train.jsonl  (315 examples)
        ├── dev.jsonl    (68 examples)
        └── test.jsonl   (67 examples)
```
