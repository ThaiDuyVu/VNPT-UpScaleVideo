#!/bin/bash
# scripts/infer.sh
# ================
# Automation script cho inference pipeline.
# Chạy: bash scripts/infer.sh --input path/to/video.mp4
#        bash scripts/infer.sh --input data/raw_videos/clip_9/

set -e

echo "============================================"
echo "  VideoSR Inference Pipeline"
echo "============================================"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Parse args
INPUT=""
CHECKPOINT="outputs/checkpoints/best_model.pth"
OUTPUT="outputs/videos"
SCALE=4

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --input)      INPUT="$2"; shift ;;
        --checkpoint) CHECKPOINT="$2"; shift ;;
        --output)     OUTPUT="$2"; shift ;;
        --scale)      SCALE="$2"; shift ;;
        *) echo "Unknown param: $1"; exit 1 ;;
    esac
    shift
done

if [ -z "$INPUT" ]; then
    echo "Usage: bash scripts/infer.sh --input <video_or_dir>"
    exit 1
fi

echo "Input:      $INPUT"
echo "Checkpoint: $CHECKPOINT"
echo "Output:     $OUTPUT"
echo "Scale:      x$SCALE"
echo ""

python inference/infer_video.py \
    --input "$INPUT" \
    --checkpoint "$CHECKPOINT" \
    --output "$OUTPUT" \
    --scale "$SCALE"

echo ""
echo "============================================"
echo "  Inference complete! Output: $OUTPUT"
echo "============================================"