# Experiments

## Mapping Config Files to Paper Table 1

Every row of Table 1 corresponds exactly to one config file. Run `python scripts/train.py --config-name <config>` to reproduce each row.

| Paper Table 1 Row | Config File | Seeds |
|---|---|---|
| XLM-R, No align | `noalign_xlmr_saraiki` | 42–46 |
| XLM-R, Align only | `alignonly_xlmr_saraiki` | 42–46 |
| XLM-R, **TRAIL** | `trail_xlmr_saraiki` | 42–46 |
| LLaMA-7B, No align | `noalign_llama_saraiki` | 42–46 |
| LLaMA-7B, Align only | `alignonly_llama_saraiki` | 42–46 |
| LLaMA-7B, **TRAIL** | `trail_llama_saraiki` | 42–46 |

## Mapping Config Files to Table 2 (Generalisation)

| Paper Table 2 Row | Config File |
|---|---|
| Pashto, TRAIL | `trail_xlmr_pashto` |
| Sindhi, TRAIL | `trail_xlmr_sindhi` |

## Ablation Study (Table in §6.3)

The ablation study uses XLM-R on Saraiki with lambda weights set to 0 or 1 per row:

```bash
# Cal+Ent only (no alignment)
python scripts/train.py --config-name trail_xlmr_saraiki \
    loss.lambda_align=0.0

# Align+Ent only (no calibration)
python scripts/train.py --config-name trail_xlmr_saraiki \
    loss.lambda_calib=0.0

# Align+Cal only (no entropy)
python scripts/train.py --config-name trail_xlmr_saraiki \
    loss.lambda_ent=0.0

# TRAIL (all three)
python scripts/train.py --config-name trail_xlmr_saraiki
```

## Hyperparameter Sweep (λ Grid Search)

```bash
python scripts/train.py --config-name trail_xlmr_saraiki \
    --multirun \
    loss.lambda_align=0.1,0.5,1.0,2.0 \
    loss.lambda_calib=0.1,0.5,1.0,2.0 \
    loss.lambda_ent=0.1,0.5,1.0,2.0
```

Results are written to `outputs/results/` and can be aggregated with `scripts/evaluate.py --aggregate`.

## Full Reproduction

```bash
# Reproduce all results (~12 hours on 4× A100)
bash scripts/reproduce_paper.sh

# Quick mode: XLM-R only, seed 42
bash scripts/reproduce_paper.sh --quick
```

## Verifying Results Against Paper

After running experiments, verify against paper values:

```bash
pytest tests/regression/test_paper_numbers.py -v
```

All assertions use tolerance ±0.005 (±0.5 percentage points).
