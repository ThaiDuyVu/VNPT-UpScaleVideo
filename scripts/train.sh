#!/bin/bash
# scripts/train.sh
# ================
# Automation script cho training pipeline.
# Chạy: bash scripts/train.sh
# Chạy resume: bash scripts/train.sh --resume outputs/checkpoints/last.pth

set -e  # Exit on error

echo "============================================"
echo "  VideoSR Training Pipeline"
echo "============================================"

# Root dir
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Parse args
RESUME=""
EXPERIMENT=""
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --resume) RESUME="$2"; shift ;;
        --exp)    EXPERIMENT="$2"; shift ;;
        *) echo "Unknown param: $1"; exit 1 ;;
    esac
    shift
done

# Step 1: Validate dataset
echo ""
echo "[1/4] Validating dataset..."
python scripts/build_dataset.py

# Step 2: Config check
echo ""
echo "[2/4] Validating configs..."
python configs/config_loader.py configs

# Step 3: Training
echo ""
echo "[3/4] Starting training..."
TRAIN_CMD="python training/trainer.py --config configs/train.yaml"
if [ -n "$RESUME" ]; then
    TRAIN_CMD="$TRAIN_CMD --resume $RESUME"
fi
if [ -n "$EXPERIMENT" ]; then
    TRAIN_CMD="$TRAIN_CMD --exp $EXPERIMENT"
fi
eval "$TRAIN_CMD"

# Step 4: Evaluate best model
echo ""
echo "[4/4] Running evaluation on best checkpoint..."
python evaluation/benchmark.py \
    --checkpoint outputs/checkpoints/best_model.pth \
    --split test

echo ""
echo "============================================"
echo "  Training complete!"
echo "  Results: outputs/metrics/"
echo "============================================"