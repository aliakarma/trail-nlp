#!/usr/bin/env bash
# =============================================================================
# TRAIL Paper Reproduction Script
# Reproduces Table 1 (Saraiki) and Table 2 (Sindhi, Pashto) from the paper.
#
# Requirements:
#   - 4× NVIDIA A100 40 GB (for LLaMA experiments)
#   - 1× NVIDIA A100 40 GB (for XLM-R experiments)
#   - ~200 GB disk space for checkpoints and cached data
#   - Estimated runtime: ~12 hours (full) | ~1.5 hours (quick, XLM-R only)
#
# Usage:
#   bash scripts/reproduce_paper.sh            # Full reproduction
#   bash scripts/reproduce_paper.sh --quick    # XLM-R only, seed 42 only
#   bash scripts/reproduce_paper.sh --xlmr     # All XLM-R variants, 5 seeds
# =============================================================================

set -euo pipefail

# ── Argument parsing ──────────────────────────────────────────────────────────
QUICK=false
XLMR_ONLY=false
SEEDS=(42 43 44 45 46)
XLMR_CONFIGS=(
    "trail_xlmr_saraiki"
    "noalign_xlmr_saraiki"
    "alignonly_xlmr_saraiki"
)
LLAMA_CONFIGS=(
    "trail_llama_saraiki"
    "noalign_llama_saraiki"
    "alignonly_llama_saraiki"
)
GEN_CONFIGS=(
    "trail_xlmr_sindhi"
    "trail_xlmr_pashto"
)

for arg in "$@"; do
    case $arg in
        --quick)   QUICK=true; SEEDS=(42);;
        --xlmr)    XLMR_ONLY=true;;
        --help|-h)
            echo "Usage: bash reproduce_paper.sh [--quick] [--xlmr] [--help]"
            exit 0;;
    esac
done

# ── Environment checks ────────────────────────────────────────────────────────
echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║           TRAIL Paper Reproduction Script v1.0.0                ║"
echo "╚══════════════════════════════════════════════════════════════════╝"
echo ""

python -c "import trail; print(f'  trail version: {trail.__version__}')"
python -c "import torch; print(f'  torch version: {torch.__version__}')"
python -c "import torch; print(f'  CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'  GPU count: {torch.cuda.device_count()}')"
python -c "import transformers; print(f'  transformers: {transformers.__version__}')"
echo ""

if $QUICK; then
    echo "  [MODE] Quick reproduction: XLM-R only, seed=42"
else
    echo "  [MODE] Full reproduction: all variants, 5 seeds"
fi
echo ""

# ── Step 0: Data download ─────────────────────────────────────────────────────
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Step 0/4: Downloading datasets ..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

python scripts/download_data.py --all

echo ""

# ── Step 1: XLM-R experiments (Table 1, rows 1–3) ────────────────────────────
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Step 1/4: XLM-R experiments (Table 1, rows 1–3) ..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

for config in "${XLMR_CONFIGS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        run_name="${config}_seed${seed}"
        echo ""
        echo "  ▸ Running: config=${config}  seed=${seed}"
        echo "    Run name: ${run_name}"

        python scripts/train.py \
            --config-name "${config}" \
            seed="${seed}" \
            logging.wandb_project=null \
            2>&1 | tail -5

        echo "    ✓ Done → outputs/results/${run_name}.json"
    done
done

# ── Step 2: LLaMA-7B experiments (Table 1, rows 4–6) ─────────────────────────
if ! $QUICK && ! $XLMR_ONLY; then
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "Step 2/4: LLaMA-7B LoRA experiments (Table 1, rows 4–6) ..."
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

    for config in "${LLAMA_CONFIGS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            run_name="${config}_seed${seed}"
            echo ""
            echo "  ▸ Running: config=${config}  seed=${seed}"

            python scripts/train.py \
                --config-name "${config}" \
                seed="${seed}" \
                logging.wandb_project=null \
                2>&1 | tail -5

            echo "    ✓ Done → outputs/results/${run_name}.json"
        done
    done
else
    echo ""
    echo "Step 2/4: Skipping LLaMA experiments (--quick or --xlmr mode)."
fi

# ── Step 3: Generalisation — Sindhi, Pashto (Table 2) ────────────────────────
if ! $QUICK; then
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "Step 3/4: Generalisation experiments (Table 2) ..."
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

    for config in "${GEN_CONFIGS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            echo ""
            echo "  ▸ Running: config=${config}  seed=${seed}"

            python scripts/train.py \
                --config-name "${config}" \
                seed="${seed}" \
                logging.wandb_project=null \
                2>&1 | tail -5

            echo "    ✓ Done → outputs/results/${config}_seed${seed}.json"
        done
    done

    # No-align baselines for Table 2 delta computation
    for lang in sindhi pashto; do
        for seed in "${SEEDS[@]}"; do
            echo ""
            echo "  ▸ Running no-align baseline: language=${lang}  seed=${seed}"

            python scripts/train.py \
                --config-name "noalign_xlmr_saraiki" \
                data.language="${lang}" \
                experiment_name="noalign_xlmr_${lang}" \
                seed="${seed}" \
                logging.wandb_project=null \
                2>&1 | tail -3
        done
    done
else
    echo ""
    echo "Step 3/4: Skipping generalisation experiments (--quick mode)."
fi

# ── Step 4: Aggregate results ─────────────────────────────────────────────────
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Step 4/4: Aggregating results ..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

python scripts/evaluate.py \
    --aggregate \
    --output outputs/results/table1.json

echo ""
if ! $QUICK; then
    for lang in sindhi pashto; do
        python scripts/evaluate.py \
            --aggregate \
            --output "outputs/results/table2_${lang}.json"
    done
fi

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║                  Reproduction Complete ✓                        ║"
echo "╚══════════════════════════════════════════════════════════════════╝"
echo ""
echo "  Results written to outputs/results/"
echo ""
echo "  Key files:"
echo "    Table 1  → outputs/results/table1.json"
if ! $QUICK; then
echo "    Table 2  → outputs/results/table2_sindhi.json"
echo "    Table 2  → outputs/results/table2_pashto.json"
fi
echo ""
echo "  To verify against paper values (±0.005 tolerance):"
echo "    pytest tests/regression/test_paper_numbers.py -v"
echo ""
