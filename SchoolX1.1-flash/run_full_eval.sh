#!/bin/bash
# =============================================================================
# run_full_eval.sh — 训练完成后一键执行全套完整评估
# =============================================================================
# Usage:  cd <project_root> && bash scripts/run_full_eval.sh
# =============================================================================
set -e

# 自动定位项目根 (脚本所在目录的上一级)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORKDIR="$(dirname "$SCRIPT_DIR")"
cd "$WORKDIR"

echo "============================================================"
echo " Full Evaluation Pipeline"
echo "   Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"

# --- 前置检查 ---
if [ ! -f "train.log" ]; then echo " train.log 不存在"; exit 1; fi
if [ ! -d "output/qwen3-4b-merged" ]; then echo " merged model 不存在"; exit 1; fi

source venv/bin/activate

echo ""
echo " Check dependencies..."
python3 -c "import transformers, peft, torch, pandas, matplotlib, rouge_chinese" 2>&1 && echo "   全部 OK" || echo "   请先激活 venv: source venv/bin/activate"

# ============================================================
# STEP 1: 训练曲线解析 (从 train.log 提取结构化指标)
# ============================================================
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "STEP 1/3: train_log_parser.py — 训练曲线 & 收敛分析"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
python3 eval/train_log_parser.py \
    --log train.log \
    --outdir eval/results
echo "   Done"

# ============================================================
# STEP 2: 三模型全面对比 (Base vs LoRA vs Merged)
# ============================================================
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "STEP 2/3: comprehensive_eval.py — 三模型对比"
echo "  (CPU 安全跑, 不抢 NPU, ~10-20min)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
python3 eval/comprehensive_eval.py \
    --base  models/Qwen3-4B-Instruct-2507 \
    --lora  output/qwen3-4b-lora \
    --merged output/qwen3-4b-merged \
    --test  output/sft_test_data.json \
    --device cpu \
    --outdir eval/results
echo "   Done"

# ============================================================
# STEP 3: 出版级图表
# ============================================================
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "STEP 3/3: aaai_figures.py — 完整风格图表"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
python3 eval/aaai_figures.py \
    --eval eval/results/comprehensive_eval.json \
    --lora-dir output/qwen3-4b-lora \
    --train-log train.log \
    --outdir eval/results
echo "   Done"

# ============================================================
# 汇总报告
# ============================================================
echo ""
echo "============================================================"
echo " ALL DONE! Evaluation complete at $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"
echo ""
echo " All outputs in: $WORKDIR/eval/results/"
echo ""
ls -lh eval/results/
echo ""
echo " Quick view of comparison table:"
echo "----------------------------------------"
cat eval/results/table_model_comparison.md 2>/dev/null || echo "  (not yet — run comprehensive_eval first)"
echo ""
echo " Quick view of training stats:"
echo "----------------------------------------"
cat eval/results/table_training_stats.md
echo ""
echo "============================================================"
echo " 服务器关闭流程:"
echo "  scp -r server:$WORKDIR/output/qwen3-4b-merged ~/"
echo "  scp -r server:$WORKDIR/eval ~/"
echo "  → 昇腾云控制台 → 停止实例"
echo "============================================================"
