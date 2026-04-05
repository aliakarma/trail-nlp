# Dataset Card: Saraiki-Trust-Bench

## Dataset Description

**Saraiki-Trust-Bench** is the first publicly available NLP evaluation benchmark for Saraiki (`skr`), an Indo-Aryan language spoken by approximately 30 million people primarily in the Punjab and Sindh provinces of Pakistan.

Unlike existing multilingual benchmarks (XTREME, TyDiQA), Saraiki-Trust-Bench is designed to evaluate both **task accuracy** and **model reliability** (calibration, consistency, robustness). Every example is paired with:

- A **noisy variant** (character-level perturbations at 5% per character probability)
- A **dialectal variant** (Multani ↔ Derawali register conversion)
- A **parallel English input** (for cross-lingual consistency evaluation)

**Languages:** Saraiki (`skr`), English (`en`)
**Licence:** Creative Commons Attribution 4.0 International (CC-BY 4.0)
**Homepage:** https://github.com/trail-nlp/trail-nlp

---

## Dataset Statistics

| Task | Train | Dev | Test | Total |
|---|---|---|---|---|
| Extractive QA | 210 | 45 | 45 | 300 |
| Sentiment (binary) | 140 | 30 | 30 | 200 |
| Machine Translation (En→Sr) | 315 | 68 | 67 | 450 |
| **Total** | **665** | **143** | **142** | **950** |

---

## Dataset Structure

### Supported Configurations

```python
from datasets import load_dataset

# Load a specific task
qa_data = load_dataset("trail-nlp/saraiki-trust-bench", "qa")
sent_data = load_dataset("trail-nlp/saraiki-trust-bench", "sentiment")
mt_data = load_dataset("trail-nlp/saraiki-trust-bench", "mt")
```

### Data Fields

**QA task:**
- `id` (string): Unique example identifier
- `language` (string): `"saraiki"`
- `question` (string): Saraiki question text
- `context` (string): Saraiki context passage
- `answers` (dict): `{"text": [str], "answer_start": [int]}` — empty for unanswerable
- `is_answerable` (bool): False for 50% of QA examples
- `question_en` (string): Parallel English question
- `context_en` (string): Parallel English context
- `noisy_context` (string): Noise-perturbed Saraiki context
- `dialect_context` (string): Dialectal variant of the context

**Sentiment task:**
- `id`, `language`, `text` (Saraiki), `label` (0=negative, 1=positive)
- `text_en` (parallel English), `noisy_text`, `dialect_text`

**MT task:**
- `id`, `source_lang` (`"en"`), `target_lang` (`"sr"`)
- `source` (English text), `target` (Saraiki translation)
- `noisy_source` (noise-perturbed English source)

---

## Data Collection and Annotation

### Source Material

QA contexts and sentiment sentences are adapted from English-language NLP benchmarks and translated into Saraiki by bilingual annotators. MT pairs are sampled from a 51k-sentence Saraiki-English parallel corpus (Mozilla Common Voice community collection).

### Annotation Pipeline

1. **Source selection** — English QA contexts, sentiment sentences, and general-domain MT sentences sampled from public benchmarks.
2. **Human translation** — Bilingual annotators fluent in Multani Saraiki and English produce Saraiki target-side text.
3. **Quality review** — A second annotator independently back-translates 10% of examples; semantic equivalence is verified.
4. **Reliability augmentation** — Noise and dialectal variants are programmatically generated.

**Inter-annotator agreement:** Cohen's κ = 0.78 on QA and sentiment labels (10% review sample) — above the Landis & Koch (1977) threshold of 0.75 for substantial agreement.

### Unanswerable Queries

For QA, 50% of examples are rendered unanswerable by perturbing the context to remove the answer span, following the SQuAD 2.0 protocol (Rajpurkar et al., 2018). This forces models to abstain rather than hallucinate.

### Noise Injection

Character-level perturbations at 5% probability per character, including:
- Transpositions (swapping adjacent characters)
- Substitutions (random nearby Unicode character)
- Insertions (random character insertion)
- OCR-style confusions (using a hand-crafted Saraiki confusion table)

### Dialectal Variants

Multani and Derawali register differences are captured by rule-based transformations of common morphological and orthographic patterns (e.g., `اے` ↔ `ہے`, `وچ` ↔ `میں`).

---

## Known Limitations

1. **Small size:** At ~950 examples, confidence intervals on per-task sub-metrics are wide.
2. **Source bias:** All content derives from English-language NLP benchmarks; Saraiki cultural topics (agriculture, local governance, regional history) are absent.
3. **Dialectal coverage:** Only Multani and Derawali registers are covered; at least five additional varieties (Riasati, Thalee, Jafri, Sindhi Saraiki, Hindko) are not represented.
4. **No personal data:** The dataset contains no personally identifiable information.

---

## Personal and Sensitive Information

This dataset contains no personally identifiable information (PII). All text is either machine-generated, derived from public NLP benchmarks, or produced by annotators who consented to publication.

---

## Social Impact

Saraiki is severely underrepresented in NLP research. By providing the first reliability-focused benchmark for this language, we aim to:
- Enable reproducible evaluation of multilingual model reliability on low-resource South Asian languages.
- Motivate the development of more equitable NLP systems.
- Establish a baseline for future larger-scale benchmarking efforts.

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

Creative Commons Attribution 4.0 International (CC-BY 4.0).
You are free to share and adapt the material for any purpose, provided appropriate credit is given.
