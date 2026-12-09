#!/bin/bash
# =============================================================================
# run_eval_after_training.sh — 评测调度器 (不占 NPU 时启动)
# 用途: run_training.sh 跑完 1 个配置后, 立刻用评测抢占 NPU
# 被 run_training.sh 内部调用, 或手动调用
# =============================================================================

set -o pipefail
WORKDIR=/workspace/schoolx1-vl
cd "$WORKDIR"
PYTHON="$WORKDIR/venv/bin/python3"
EVAL_SCRIPT="$WORKDIR/eval_benchmarks.py"
EVAL_DIR="$WORKDIR/eval_results"
BENCHMARKS="ifeval,infobench,followbench,cmmmu"

unset LD_PRELOAD

# 用法: bash run_eval_after_training.sh <model_name> [--limit N]
MODEL_NAME=${1:-"base"}
shift || true
LIMIT_ARG="$@"  # e.g. "--limit 50"

echo ""
echo "=============================================="
echo "🧪 eval_after_training  START  $(date '+%Y-%m-%d %H:%M:%S')"
echo "   MODEL=$MODEL_NAME"
echo "   BENCHMARKS=$BENCHMARKS"
echo "   LIMIT=$LIMIT_ARG"
echo "=============================================="

if [ "$MODEL_NAME" = "base" ]; then
    "$PYTHON" -u "$EVAL_SCRIPT" --base --benchmarks "$BENCHMARKS" $LIMIT_ARG \
        --output_dir "$EVAL_DIR" 2>&1 | tee "$EVAL_DIR/eval_base_$(date +%s).log"
    RC=${PIPESTATUS[0]}
else
    # LoRA adapter 评测
    "$PYTHON" -u "$EVAL_SCRIPT" --adapter "$MODEL_NAME" --benchmarks "$BENCHMARKS" $LIMIT_ARG \
        --output_dir "$EVAL_DIR" 2>&1 | tee "$EVAL_DIR/eval_$(basename $MODEL_NAME)_$(date +%s).log"
    RC=${PIPESTATUS[0]}
fi

echo ""
if [ $RC -eq 0 ]; then
    echo "✅ eval_after_training DONE for $MODEL_NAME"
else
    echo "❌ eval_after_training FAILED rc=$RC for $MODEL_NAME"
fi
echo "=============================================="
echo ""
exit $RC
