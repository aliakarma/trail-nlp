# 📊 TRAIL Realignment & Scaling Phases Report

This report outlines the step-by-step phased roadmap to bring the `trail-nlp` codebase into absolute alignment with the scientific, architectural, and ethical claims in the TRAIL publication, leveraging the newly added large CSV datasets.

---

## 🗺️ Progression Flowchart
```mermaid
graph TD
    Phase1[Phase 1: Preprocessing & Augmentation]
    --> Gate1{Gate 1: JSONL Schema & Split check}
    --> Phase2[Phase 2: Task-Specific Heads]
    --> Gate2{Gate 2: Logit Output shapes verify}
    --> Phase3[Phase 3: Real Eval Prediction]
    --> Gate3{Gate 3: True consistency & robustness != 1.0}
    --> Phase4[Phase 4: Loss Tuning]
    --> Gate4{Gate 4: Multi-objective gradient flow}
    --> Phase5[Phase 5: Baseline Runs]
    --> Gate5{Gate 5: Baseline checkpoints & ECE > 0.15}
    --> Phase6[Phase 6: XLM-R TRAIL Training]
    --> Gate6{Gate 6: Relative ECE reduction > 60%}
    --> Phase7[Phase 7: LLaMA-7B LoRA Adapter]
    --> Gate7{Gate 7: Adapter checkpoint saved without OOM}
    --> Phase8[Phase 8: Cross-lingual Transfer]
    --> Gate8{Gate 8: Generalization ECE < 0.08}
    --> Phase9[Phase 9: Gating Calibration & Sync]
    --> Gate9{Gate 9: Pytest regression tests pass}
```

---

## 🛠️ Phase-by-Phase Roadmap

### Phase 1: CSV Data Processing, Noise & Dialect Augmentation
Convert the three new CSV datasets (`sentiment_dataset.csv`, `qa_dataset.csv`, `mt_dataset.csv`) to standard JSONL format, splitting them into train/dev/test splits while programmatically injecting character noise and dialectal variations.

#### Step-by-Step Implementation:
1. Run [scripts/preprocess_new_data.py](file:///c:/Users/Ali%20Akarma/Documents/GitHub/trail-nlp/scripts/preprocess_new_data.py). This:
   - Uses `encoding="utf-8-sig"` to strip Byte Order Marks (BOM).
   - Generates character-level noise with `CharacterNoisePipeline` ($p_{\text{char}}=0.05$).
   - Creates Derawali vs. Multani dialectal variants using the spelling rule: `اے` $\leftrightarrow$ `ہے`.
   - Generates 50% answerable and 50% unanswerable QA contexts (where context is perturbed to omit the answer).
   - Shuffles and writes the splits (70% train, 15% dev, 15% test) to `data/saraiki_trust_bench/{sentiment, qa, mt}/`.

#### Success Criteria (Progression Gate):
*   All splits exist: `train.jsonl`, `dev.jsonl`, `test.jsonl` in their respective task directories.
*   Validation check script verifies the row counts:
    - **Sentiment**: 14,000 train, 3,000 dev, 3,000 test.
    - **QA**: 14,000 train, 3,000 dev, 3,000 test.
    - **MT**: 35,000 train, 7,500 dev, 7,500 test.
*   QA split has exactly 50% unanswerable items (`is_answerable: False`, `answers.text` empty list).

#### Estimated Computation Time (on Google Colab):
*   **CPU**: **~15 minutes**
*   **T4 GPU**: **N/A** (runs strictly on CPU)

---

### Phase 2: Task-Specific Head & Model Architectures
Modify model wrappers to support extractive question answering (start/end span token classification) and machine translation token generation, resolving the classification-only limitation.

#### Step-by-Step Implementation:
1. Extend [XLMRClassifier](file:///c:/Users/Ali%20Akarma/Documents/GitHub/trail-nlp/trail/models/xlmr_classifier.py) and [LlamaLoraClassifier](file:///c:/Users/Ali%20Akarma/Documents/GitHub/trail-nlp/trail/models/llama_lora.py) to read the configuration task key:
   - **Sentiment**: Keep `nn.Linear(hidden_size, num_labels)` and CLS/mean pooling.
   - **QA**: Implement `nn.Linear(hidden_size, 2)` mapped to token sequence outputs (producing sequence logits of shape `(batch, seq_len, 2)` representing start/end positions).
   - **MT**: For XLM-R, use `XLMRobertaForCausalLM` or initialize a sequence-to-sequence wrapper (e.g. `marian` or `mt5`). For LLaMA, output vocabulary token logits of shape `(batch, seq_len, vocab_size)`.

#### Success Criteria (Progression Gate):
*   Running a dummy batch for QA returns logits of shape `(batch, seq_len, 2)`.
*   Running a dummy batch for MT outputs token logits of shape `(batch, seq_len, vocab_size)`.
*   All unit tests in `tests/unit/test_models.py` pass.

#### Estimated Computation Time (on Google Colab):
*   **CPU**: **~1 minute** (unit tests execution)
*   **T4 GPU**: **~10 seconds**

---

### Phase 3: Real Validation & Test Prediction Pipeline
Eliminate the placeholder predictions inside [scripts/train.py](file:///c:/Users/Ali%20Akarma/Documents/GitHub/trail-nlp/scripts/train.py#L175-L177) and [scripts/predict.py](file:///c:/Users/Ali%20Akarma/Documents/GitHub/trail-nlp/scripts/predict.py), replacing them with actual inference passes on parallel English and noisy text fields.

#### Step-by-Step Implementation:
1. Modify `trainer.validate` in [trainer.py](file:///c:/Users/Ali%20Akarma/Documents/GitHub/trail-nlp/trail/training/trainer.py):
   - When evaluating, run three forward passes per batch:
     1. Source text (`input_ids`): to get `src_preds` and confidence.
     2. Parallel English text (`parallel_en_input_ids`): to get `tgt_preds` for consistency.
     3. Noisy text (`noisy_input_ids`): to get `noisy_preds` for robustness.
2. Return these prediction arrays inside the validation dictionary.
3. Update `train.py` to forward these true arrays to `from_predictions` of `TrustIndex`.

#### Success Criteria (Progression Gate):
*   During validation, printed values for `Consistency` and `Robustness` are not exactly `1.0`.
*   Verification checks pass: $0.0 < \text{consistency} < 1.0$ and $0.0 < \text{robustness} < 1.0$.

#### Estimated Computation Time (on Google Colab):
*   **CPU**: **~5 minutes** (dry run on validation set)
*   **T4 GPU**: **~30 seconds**

---

### Phase 4: Multi-Objective Loss Integration
Verify that task loss, cosine representation alignment, MMCE calibration, and entropy regularization losses propagate gradients correctly across the new heads.

#### Step-by-Step Implementation:
1. Check task losses:
   - **Sentiment**: Standard Cross-Entropy.
   - **QA**: Sum of start and end span token-level Cross-Entropy.
   - **MT**: Label-smoothed causal language modeling / Seq2Seq Cross-Entropy.
2. Cosine alignment: compute cosine distance between pooled source representations and parallel target representations.

#### Success Criteria (Progression Gate):
*   `pytest tests/unit/test_trail_loss.py` and `pytest tests/integration/test_training_step.py` pass.
*   Gradients are populated for both transformer layer parameters and classification/QA heads.

#### Estimated Computation Time (on Google Colab):
*   **CPU**: **~2 minutes**
*   **T4 GPU**: **~10 seconds**

---

### Phase 5: Baseline Model Training (No-Align Baselines)
Establish the lower-bound metrics by training baseline XLM-R models on the new scaled-up datasets with all auxiliary loss weights set to zero.

#### Step-by-Step Implementation:
1. Set Hydra configuration parameters:
   - `loss.lambda_align = 0.0`
   - `loss.lambda_calib = 0.0`
   - `loss.lambda_ent = 0.0`
2. Train sequence classification (Sentiment), QA, and MT baselines for 5 epochs across 5 seeds using the processed datasets.

#### Success Criteria (Progression Gate):
*   Completed baseline model checkpoints saved under `outputs/checkpoints/noalign_xlmr_saraiki_seed*/`.
*   Expected baseline ECE is computed on test set and confirmed to be $\geq 0.15$ (high miscalibration).

#### Estimated Computation Time (on Google Colab):
*   **CPU**: **~36 hours** (not recommended due to sequential epoch loops)
*   **T4 GPU**: **~2 hours** (30-40 minutes per seed sequence)

---

### Phase 6: Full TRAIL Training (Table 1 Replication - XLM-R)
Train the aligned XLM-R models using the full multi-objective loss function.

#### Step-by-Step Implementation:
1. Run training loops with configuration:
   - `loss.lambda_align = 1.0`
   - `loss.lambda_calib = 1.0`
   - `loss.lambda_ent = 1.0`
2. Train models for 5 epochs across 5 seeds.

#### Success Criteria (Progression Gate):
*   Outputs are saved under `outputs/checkpoints/trail_xlmr_saraiki_seed*/`.
*   TRAIL model achieves a relative ECE reduction of $\geq 60\%$ compared to Phase 5 baselines.
*   Both Cross-Lingual Consistency and Robustness are higher than the baseline by $\geq 10\%$ relative.

#### Estimated Computation Time (on Google Colab):
*   **CPU**: **~45 hours**
*   **T4 GPU**: **~3.5 hours** (approx 45 minutes per run)

---

### Phase 7: LLaMA-7B LoRA Adapter Training
Fine-tune LLaMA-7B using LoRA adapters under the TRAIL multi-objective loss.

#### Step-by-Step Implementation:
1. Initialize training with configuration `llama7b_lora.yaml`.
2. Apply LoRA on `q_proj` and `v_proj` matrices. Enable gradient checkpointing to avoid Out-Of-Memory (OOM) errors on T4.
3. Train for 5 epochs across 5 seeds.

#### Success Criteria (Progression Gate):
*   Checkpoints are successfully generated and saved to disk.
*   System training does not encounter CUDA OOM errors.
*   LLaMA-7B + LoRA achieves $\geq 85\%$ selective accuracy under $80\%$ coverage threshold.

#### Estimated Computation Time (on Google Colab):
*   **CPU**: **Infeasible** (>150 hours)
*   **T4 GPU**: **~12 hours** (approx 2.4 hours per run, leveraging FP16/BF16 precision)

---

### Phase 8: Generalization Tasks (Sindhi & Pashto - Table 2 replication)
Replicate the zero-shot generalization and calibration capabilities on Pashto and Sindhi.

#### Step-by-Step Implementation:
1. Run fine-tuning on the Sindhi and Pashto datasets using configurations `trail_xlmr_sindhi` and `trail_xlmr_pashto`.
2. Compute test set ECE and consistency.

#### Success Criteria (Progression Gate):
*   ECE on Sindhi and Pashto validation/test sets is verified $\leq 0.08$.
*   Macro accuracy drops by less than 5% compared to Saraiki.

#### Estimated Computation Time (on Google Colab):
*   **CPU**: **~24 hours**
*   **T4 GPU**: **~1.5 hours** (approx 45 minutes per run)

---

### Phase 9: Gating Calibration & Regression Test Synchronization
Calibrate selective classification thresholds on validation data and update the regression test files with real, reproducible figures.

#### Step-by-Step Implementation:
1. Run selective classification threshold calibration for $\tau^*$ targeting minimum 80% coverage.
2. Dump the actual test predictions from the best model checkpoints to `tests/fixtures/`.
3. Modify the expected values in [tests/regression/test_paper_numbers.py](file:///c:/Users/Ali%20Akarma/Documents/GitHub/trail-nlp/tests/regression/test_paper_numbers.py) to match the actual outputs.

#### Success Criteria (Progression Gate):
*   All regression tests run and pass: `pytest tests/regression/test_paper_numbers.py`.
*   Full test suite runs clean: `pytest tests/`.

#### Estimated Computation Time (on Google Colab):
*   **CPU**: **~5 minutes**
*   **T4 GPU**: **~1 minute**

---

## 📋 Progression Checklist

Before moving from one phase to the next, check off the corresponding items:

- [ ] **Phase 1 Done**: CSV datasets processed into splits, noise/dialect injected.
- [ ] **Phase 2 Done**: Model output logits support sequence/span outputs for QA and MT.
- [ ] **Phase 3 Done**: Real validation passes run on target and noisy fields (no placeholders).
- [ ] **Phase 4 Done**: composite loss propagates gradients to all heads.
- [ ] **Phase 5 Done**: Baselines checkpoints saved; high ECE baseline verified.
- [ ] **Phase 6 Done**: XLM-R TRAIL training complete; ECE reduction verified.
- [ ] **Phase 7 Done**: LLaMA-7B LoRA fine-tuning complete without memory exhaustion.
- [ ] **Phase 8 Done**: Generalization to Pashto/Sindhi verified.
- [ ] **Phase 9 Done**: Regression tests synchronized; test suite passes cleanly.
