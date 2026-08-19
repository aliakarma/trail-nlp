# Saraiki-Trust-Bench

A reliability evaluation benchmark for NLP models on Saraiki
(ISO 639-3: `skr`), an Indo-Aryan language spoken by ~30 million
people in the Punjab and Sindh regions of Pakistan.

## Overview

| Task | Train | Dev | Test | Total |
|---|---|---|---|---|
| Extractive QA | 210 | 45 | 45 | 300 |
| Sentiment (binary) | 140 | 30 | 30 | 200 |
| Machine Translation (En→Sr) | 315 | 68 | 67 | 450 |
| **Total** | **665** | **143** | **142** | **950** |

Every example is accompanied by:
- A **noisy variant** (character-level perturbations at 5% per character)
- A **dialectal variant** (Multani ↔ Derawali register differences)

QA examples are 50% unanswerable (following SQuAD 2.0 protocol).

## JSONL Schema

### QA (`qa/{split}.jsonl`)

```json
{
  "id": "qa_train_0001",
  "language": "saraiki",
  "question": "...",
  "context": "...",
  "answers": {"text": ["..."], "answer_start": [42]},
  "is_answerable": true,
  "question_en": "...",
  "context_en": "...",
  "noisy_context": "...",
  "dialect_context": "..."
}
```

### Sentiment (`sentiment/{split}.jsonl`)

```json
{
  "id": "sent_train_0001",
  "language": "saraiki",
  "text": "...",
  "label": 1,
  "text_en": "...",
  "noisy_text": "...",
  "dialect_text": "..."
}
```

Labels: `0` = negative, `1` = positive.

### MT (`mt/{split}.jsonl`)

```json
{
  "id": "mt_train_0001",
  "source_lang": "en",
  "target_lang": "sr",
  "source": "...",
  "target": "...",
  "noisy_source": "..."
}
```

## Annotation

- Human bilingual annotators (Multani and Derawali registers of Saraiki)
- Back-translation quality review on 10% of examples
- Inter-annotator agreement: Cohen's κ = 0.78 (substantial agreement per Landis & Koch, 1977)

## Splits

70 / 15 / 15 train / dev / test split, stratified by task.

## Licence

Creative Commons Attribution 4.0 International (CC-BY 4.0).

## Citation

```bibtex
@inproceedings{trail2025,
  title     = {{TRAIL}: Trust-Aware Cross-Lingual Alignment for Reliable
               Large Language Models in Low-Resource Languages},
  author    = {Anonymous Author(s)},
  booktitle = {Proceedings of the Annual Meeting of the Association for
               Computational Linguistics (ACL)},
  year      = {2025},
}
```
